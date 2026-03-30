"""
Training script for the Snake DQN agent.

Usage
-----
python train.py                    # 1 000 episodes
python train.py --episodes 2000    # custom episode count
python train.py --no-plot          # skip the final plot
"""

import argparse
import os
import sys
from collections import deque

# Use a non-interactive matplotlib backend so plots work in headless environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import numpy as np

from snake_env import SnakeEnv
from dqn_agent import DQNAgent


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train Snake DQN agent")
    parser.add_argument("--episodes", type=int, default=1_000,
                        help="Number of training episodes (default: 1000)")
    parser.add_argument("--no-plot", action="store_true",
                        help="Skip saving the training curve plot")
    parser.add_argument("--model-path", type=str, default="model.pth",
                        help="Path to save the best model checkpoint")
    parser.add_argument("--plot-path", type=str, default="training_plot.png",
                        help="Path to save the training curve image")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(episodes: int, model_path: str, plot_path: str, save_plot: bool):
    env   = SnakeEnv(render_mode=None)
    agent = DQNAgent()

    scores        = []
    mean_scores   = []
    score_window  = deque(maxlen=100)   # rolling window for mean score
    record        = 0                   # highest score seen so far

    print(f"Training for {episodes} episodes on device: {agent.device}")
    print("-" * 60)

    for episode in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        done = False

        while not done:
            # Choose action
            action = agent.get_action(state)

            # Step environment
            next_state, reward, done, info = env.step(action)
            total_reward += reward

            # Store transition
            agent.remember(state, action, reward, next_state, done)

            # Learn
            agent.train_step()

            state = next_state

        # End of episode
        score = info["score"]
        agent.update_epsilon()

        scores.append(score)
        score_window.append(score)
        mean_score = float(np.mean(score_window))
        mean_scores.append(mean_score)

        # Save checkpoint if new record
        if score > record:
            record = score
            agent.save(model_path)

        # Progress report every 50 episodes
        if episode % 50 == 0 or episode == 1:
            print(
                f"Episode {episode:>5} | "
                f"Score: {score:>4} | "
                f"Mean(100): {mean_score:>6.2f} | "
                f"Record: {record:>4} | "
                f"Epsilon: {agent.epsilon:.3f}"
            )

    print("-" * 60)
    print(f"Training complete. Record score: {record}")

    if save_plot:
        _save_plot(scores, mean_scores, plot_path)

    env.close()
    return scores, mean_scores


# ---------------------------------------------------------------------------
# Plot helper
# ---------------------------------------------------------------------------

def _save_plot(scores, mean_scores, path: str):
    fig, ax = plt.subplots(figsize=(10, 5))
    episodes = range(1, len(scores) + 1)
    ax.plot(episodes, scores,      color="lightblue", alpha=0.6, label="Score per episode")
    ax.plot(episodes, mean_scores, color="navy",      linewidth=2, label="Mean score (last 100)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Score")
    ax.set_title("Snake DQN Training Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Training curve saved to {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    train(
        episodes   = args.episodes,
        model_path = args.model_path,
        plot_path  = args.plot_path,
        save_plot  = not args.no_plot,
    )
