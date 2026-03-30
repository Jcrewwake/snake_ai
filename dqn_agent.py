"""
DQN agent for the Snake environment.

Architecture : Linear(11, 256) -> ReLU -> Linear(256, 256) -> ReLU -> Linear(256, 3)
Replay buffer: capacity 100 000
Epsilon      : 1.0 → 0.01 with exponential decay
Target net   : hard-updated every 100 training steps
Batch size   : 1 000
LR           : 0.001
Gamma        : 0.9
"""

import random
import numpy as np
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Hyper-parameters
# ---------------------------------------------------------------------------
STATE_DIM      = 11
ACTION_DIM     = 3
HIDDEN         = 256
LR             = 1e-3
GAMMA          = 0.9
BATCH_SIZE     = 256
BUFFER_CAPACITY = 50_000
EPSILON_START  = 1.0
EPSILON_MIN    = 0.01
EPSILON_DECAY  = 0.995       # multiplied after every episode
TARGET_UPDATE_FREQ = 100     # training steps between target-net hard updates


# ---------------------------------------------------------------------------
# Neural network
# ---------------------------------------------------------------------------

class QNetwork(nn.Module):
    """Three-layer fully-connected Q-network."""

    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def save(self, path: str = "model.pth"):
        torch.save(self.state_dict(), path)

    def load(self, path: str = "model.pth", device: torch.device = None):
        if device is None:
            device = torch.device("cpu")
        self.load_state_dict(torch.load(path, map_location=device))


# ---------------------------------------------------------------------------
# Replay buffer
# ---------------------------------------------------------------------------

class ReplayBuffer:
    """Uniform experience replay buffer."""

    def __init__(self, capacity: int = BUFFER_CAPACITY):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states,      dtype=np.float32),
            np.array(actions,     dtype=np.int64),
            np.array(rewards,     dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones,       dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ---------------------------------------------------------------------------
# DQN agent
# ---------------------------------------------------------------------------

class DQNAgent:
    """
    Deep Q-Network agent.

    Usage
    -----
    agent = DQNAgent()
    action = agent.get_action(state)
    agent.remember(state, action, reward, next_state, done)
    agent.train_step()        # call once per game step (or episode)
    agent.update_epsilon()    # call once per episode
    """

    def __init__(
        self,
        state_dim: int = STATE_DIM,
        action_dim: int = ACTION_DIM,
        lr: float = LR,
        gamma: float = GAMMA,
        epsilon: float = EPSILON_START,
        epsilon_min: float = EPSILON_MIN,
        epsilon_decay: float = EPSILON_DECAY,
        batch_size: int = BATCH_SIZE,
        buffer_capacity: int = BUFFER_CAPACITY,
        target_update_freq: int = TARGET_UPDATE_FREQ,
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self._train_steps = 0  # counts calls to train_step

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Online and target networks
        self.q_net     = QNetwork(state_dim, action_dim).to(self.device)
        self.target_net = QNetwork(state_dim, action_dim).to(self.device)
        self._sync_target()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_capacity)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def get_action(self, state: np.ndarray, exploit: bool = False) -> int:
        """
        Epsilon-greedy action selection.

        Parameters
        ----------
        state  : raw numpy state vector
        exploit: if True, always pick the greedy action (no exploration)
        """
        if not exploit and random.random() < self.epsilon:
            return random.randrange(self.action_dim)

        state_t = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_net(state_t)
        return int(q_values.argmax(dim=1).item())

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def remember(self, state, action, reward, next_state, done):
        self.buffer.push(state, action, reward, next_state, done)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train_step(self):
        """
        Sample a mini-batch and perform one gradient update.
        Returns the loss value (float), or None if the buffer is too small.
        """
        if len(self.buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states_t      = torch.tensor(states,      device=self.device)
        actions_t     = torch.tensor(actions,     device=self.device)
        rewards_t     = torch.tensor(rewards,     device=self.device)
        next_states_t = torch.tensor(next_states, device=self.device)
        dones_t       = torch.tensor(dones,       device=self.device)

        # Current Q-values for taken actions
        q_current = self.q_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # Target Q-values (Bellman)
        with torch.no_grad():
            q_next_max = self.target_net(next_states_t).max(dim=1).values
            q_target = rewards_t + self.gamma * q_next_max * (1.0 - dones_t)

        loss = F.mse_loss(q_current, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self._train_steps += 1
        if self._train_steps % self.target_update_freq == 0:
            self._sync_target()

        return loss.item()

    def update_epsilon(self):
        """Decay epsilon by one step (call once per episode)."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # Target network
    # ------------------------------------------------------------------

    def _sync_target(self):
        self.target_net.load_state_dict(self.q_net.state_dict())

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str = "model.pth"):
        self.q_net.save(path)
        print(f"[DQNAgent] Model saved to {path}")

    def load(self, path: str = "model.pth"):
        self.q_net.load(path, device=self.device)
        self._sync_target()
        print(f"[DQNAgent] Model loaded from {path}")
