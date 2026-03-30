# Snake AI — Deep Q-Network

A Snake game AI trained with Deep Q-Network (DQN) reinforcement learning.

## Project Structure

```
snake_ai/
├── snake_env.py      # Snake game environment (OpenAI Gym-style interface)
├── dqn_agent.py      # DQN agent, Q-network, and replay buffer
├── train.py          # Training script
├── play.py           # Visualization / inference script
├── model.pth         # Saved model checkpoint (generated after training)
└── training_plot.png # Training curve (generated after training)
```

## How It Works

### Environment (`snake_env.py`)

- **Grid**: 20×20
- **State**: 11 binary features
  - Danger ahead / to the right / to the left (relative to current heading)
  - Current direction (one-hot: left, right, up, down)
  - Food position relative to head (left, right, up, down)
- **Actions**: 3 discrete actions — go straight, turn right, turn left (all relative)
- **Rewards**:
  - `+10` for eating food
  - `-10` for collision or loop timeout
  - `-0.01` per step (encourages efficiency)
  - `+0.1` for moving closer to food

### Agent (`dqn_agent.py`)

| Hyperparameter | Value |
|---|---|
| Network | Linear(11→256)→ReLU→Linear(256→256)→ReLU→Linear(256→3) |
| Optimizer | Adam, lr=0.001 |
| Discount (γ) | 0.9 |
| Batch size | 256 |
| Replay buffer | 50,000 transitions |
| Epsilon | 1.0 → 0.01 (decay ×0.995 per episode) |
| Target net update | Every 100 training steps (hard copy) |

## Installation

```bash
pip install torch numpy matplotlib
pip install pygame  # optional, for graphical rendering
```

## Usage

### Train

```bash
python train.py                      # 1000 episodes (default)
python train.py --episodes 2000      # custom episode count
python train.py --no-plot            # skip saving the training curve
python train.py --model-path best.pth
```

The best checkpoint is saved automatically whenever a new high score is reached.

### Watch the Agent Play

```bash
python play.py                       # pygame window (if available)
python play.py --ascii               # terminal ASCII rendering
python play.py --episodes 5          # play 5 games then exit
python play.py --speed 30            # set FPS (pygame mode)
python play.py --model best.pth      # load a specific checkpoint
```

## Training Curve

After training, `training_plot.png` shows the per-episode score and the 100-episode rolling mean.

![Training curve](training_plot.png)
