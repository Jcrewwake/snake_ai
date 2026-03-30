"""
Visualization script – watch the trained Snake DQN agent play.

Pygame mode (default): renders a graphical window at ~15 FPS.
ASCII fallback       : prints the grid to the terminal each step.

Usage
-----
python play.py                         # load model.pth, pygame if available
python play.py --model model.pth       # explicit path
python play.py --episodes 5            # play N games then exit
python play.py --ascii                 # force ASCII terminal mode
python play.py --speed 10              # FPS override (pygame mode only)
"""

import argparse
import os
import sys
import time

import numpy as np

from snake_env import SnakeEnv, PYGAME_AVAILABLE
from dqn_agent import DQNAgent


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Watch trained Snake DQN agent play")
    parser.add_argument("--model",    type=str, default="model.pth",
                        help="Path to the saved model weights (default: model.pth)")
    parser.add_argument("--episodes", type=int, default=0,
                        help="Number of games to play (0 = play forever)")
    parser.add_argument("--ascii",    action="store_true",
                        help="Force ASCII terminal rendering even if pygame is available")
    parser.add_argument("--speed",    type=int, default=15,
                        help="Rendering speed in FPS for pygame mode (default: 15)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Play loop
# ---------------------------------------------------------------------------

def play(model_path: str, max_episodes: int, force_ascii: bool, fps: int):
    # Determine render mode
    if force_ascii or not PYGAME_AVAILABLE:
        render_mode = "ascii"
        if not PYGAME_AVAILABLE and not force_ascii:
            print("[play] pygame not found – falling back to ASCII rendering.")
    else:
        render_mode = "human"

    # Check model file exists
    if not os.path.isfile(model_path):
        print(f"[play] ERROR: model file '{model_path}' not found.")
        print("       Run  python train.py  first to generate a checkpoint.")
        sys.exit(1)

    # Build env & agent
    env = SnakeEnv(render_mode=render_mode)
    agent = DQNAgent()
    agent.load(model_path)
    agent.epsilon = 0.0   # fully greedy – no exploration during play

    # Override FPS if using pygame
    if render_mode == "human" and PYGAME_AVAILABLE:
        env._clock_fps = fps  # SnakeEnv.render reads env._clock.tick(15); override below

    episode = 0
    all_scores = []

    print(f"Playing with model: {model_path}  |  render: {render_mode}")
    print("Press Ctrl+C to quit.\n")

    try:
        while True:
            episode += 1
            state = env.reset()
            done = False
            step_delay = 1.0 / fps  # seconds between frames in ASCII mode

            while not done:
                action = agent.get_action(state, exploit=True)
                next_state, reward, done, info = env.step(action)
                state = next_state

                if render_mode == "human":
                    # Pygame env already handles FPS inside render()
                    env._clock.tick(fps) if env._clock is not None else None
                    env.render()
                    # Check if window was closed mid-game
                    if env._display is None:
                        raise KeyboardInterrupt
                elif render_mode == "ascii":
                    # Clear terminal (works on most Unix terminals)
                    os.system("clear")
                    print(f"Episode {episode}  |  Score: {info['score']}")
                    env.render()
                    time.sleep(step_delay)

            score = info["score"]
            all_scores.append(score)
            print(f"Episode {episode:>4} finished  |  Score: {score:>4}  |  "
                  f"Best so far: {max(all_scores):>4}")

            if max_episodes and episode >= max_episodes:
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user.")

    finally:
        env.close()

    if all_scores:
        print(f"\n--- Summary ({len(all_scores)} games) ---")
        print(f"  Mean score : {np.mean(all_scores):.2f}")
        print(f"  Best score : {max(all_scores)}")
        print(f"  Worst score: {min(all_scores)}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args()
    play(
        model_path   = args.model,
        max_episodes = args.episodes,
        force_ascii  = args.ascii,
        fps          = args.speed,
    )
