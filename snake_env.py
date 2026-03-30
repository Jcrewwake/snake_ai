"""
Snake game environment compatible with the OpenAI Gym interface.

Grid size: 20x20
State:     11 binary features
Actions:   0=straight, 1=turn_right, 2=turn_left (relative to current heading)
"""

import numpy as np
import random
from collections import namedtuple

# Try to import pygame; it is only needed for render mode.
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False

Point = namedtuple("Point", ["x", "y"])

# Cardinal directions as (dx, dy) where +y is down on the grid.
DIRECTION_RIGHT = Point(1, 0)
DIRECTION_DOWN  = Point(0, 1)
DIRECTION_LEFT  = Point(-1, 0)
DIRECTION_UP    = Point(0, -1)

# Clockwise ordering used for relative turn logic.
CLOCKWISE = [DIRECTION_RIGHT, DIRECTION_DOWN, DIRECTION_LEFT, DIRECTION_UP]

GRID_SIZE = 20
CELL_SIZE = 30  # pixels, only relevant when pygame rendering


class SnakeEnv:
    """
    Snake environment.

    Observation space: numpy array of shape (11,), dtype float32.
      [danger_straight, danger_right, danger_left,
       dir_left, dir_right, dir_up, dir_down,
       food_left, food_right, food_up, food_down]

    Action space: Discrete(3)
      0 – go straight
      1 – turn right  (relative to current heading)
      2 – turn left   (relative to current heading)
    """

    metadata = {"render_modes": ["human", "ascii"]}

    def __init__(self, grid_size: int = GRID_SIZE, render_mode: str = None):
        self.grid_size = grid_size
        self.render_mode = render_mode

        # Pygame state (only initialised when needed)
        self._display = None
        self._clock = None
        self._font = None

        # Game state – initialised by reset()
        self.snake = []
        self.head = None
        self.direction = DIRECTION_RIGHT
        self.food = None
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0

        self.reset()

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def reset(self):
        """Reset the environment and return the initial state."""
        mid = self.grid_size // 2
        self.head = Point(mid, mid)
        self.snake = [
            self.head,
            Point(mid - 1, mid),
            Point(mid - 2, mid),
        ]
        self.direction = DIRECTION_RIGHT
        self.score = 0
        self.steps = 0
        self.steps_since_food = 0
        self._place_food()
        return self._get_state()

    def step(self, action: int):
        """
        Apply *action* and advance the environment by one step.

        Returns
        -------
        state  : np.ndarray, shape (11,)
        reward : float
        done   : bool
        info   : dict
        """
        self.steps += 1
        self.steps_since_food += 1

        # --- resolve new direction ----------------------------------------
        idx = CLOCKWISE.index(self.direction)
        if action == 1:          # turn right
            self.direction = CLOCKWISE[(idx + 1) % 4]
        elif action == 2:        # turn left
            self.direction = CLOCKWISE[(idx - 1) % 4]
        # action == 0  →  straight (direction unchanged)

        # --- move ---------------------------------------------------------
        new_head = Point(
            self.head.x + self.direction.x,
            self.head.y + self.direction.y,
        )
        self.snake.insert(0, new_head)
        self.head = new_head

        # --- check collisions / food --------------------------------------
        reward = 0.0
        done = False

        if self._is_collision(self.head):
            reward = -10.0
            done = True
            self.snake.pop()
            state = self._get_state()
            return state, reward, done, {"score": self.score}

        if self.head == self.food:
            self.score += 1
            reward = 10.0
            self.steps_since_food = 0
            self._place_food()
        else:
            self.snake.pop()  # remove tail when no food eaten

            # Small step penalty to discourage loops.
            reward = -0.01

            # Optional: reward for moving closer to food.
            dist_before = abs(new_head.x - self.food.x - self.direction.x) + \
                          abs(new_head.y - self.food.y - self.direction.y)
            dist_after  = abs(new_head.x - self.food.x) + \
                          abs(new_head.y - self.food.y)
            if dist_after < dist_before:
                reward += 0.1

        # Kill episodes that spin in loops without eating.
        max_steps_without_food = self.grid_size * self.grid_size * 2
        if self.steps_since_food > max_steps_without_food:
            reward = -10.0
            done = True

        state = self._get_state()
        return state, reward, done, {"score": self.score}

    # ------------------------------------------------------------------
    # State computation
    # ------------------------------------------------------------------

    def _get_state(self):
        head = self.head
        dir_l = DIRECTION_LEFT
        dir_r = DIRECTION_RIGHT
        dir_u = DIRECTION_UP
        dir_d = DIRECTION_DOWN

        # Relative danger points
        idx = CLOCKWISE.index(self.direction)
        dir_straight = self.direction
        dir_right    = CLOCKWISE[(idx + 1) % 4]
        dir_left_rel = CLOCKWISE[(idx - 1) % 4]

        pt_straight = Point(head.x + dir_straight.x, head.y + dir_straight.y)
        pt_right    = Point(head.x + dir_right.x,    head.y + dir_right.y)
        pt_left_rel = Point(head.x + dir_left_rel.x, head.y + dir_left_rel.y)

        state = np.array([
            # Danger flags
            float(self._is_collision(pt_straight)),
            float(self._is_collision(pt_right)),
            float(self._is_collision(pt_left_rel)),
            # Current direction (one-hot)
            float(self.direction == dir_l),
            float(self.direction == dir_r),
            float(self.direction == dir_u),
            float(self.direction == dir_d),
            # Food relative position
            float(self.food.x < head.x),   # food left
            float(self.food.x > head.x),   # food right
            float(self.food.y < head.y),   # food up   (+y is down in grid)
            float(self.food.y > head.y),   # food down
        ], dtype=np.float32)

        return state

    def _is_collision(self, pt: Point) -> bool:
        # Wall collision
        if pt.x < 0 or pt.x >= self.grid_size:
            return True
        if pt.y < 0 or pt.y >= self.grid_size:
            return True
        # Self collision (skip head itself which is snake[0] before move)
        if pt in self.snake[1:]:
            return True
        return False

    def _place_food(self):
        while True:
            food = Point(
                random.randint(0, self.grid_size - 1),
                random.randint(0, self.grid_size - 1),
            )
            if food not in self.snake:
                self.food = food
                return

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render(self):
        if self.render_mode == "human":
            self._render_pygame()
        elif self.render_mode == "ascii":
            self._render_ascii()

    def _render_ascii(self):
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        for i, pt in enumerate(self.snake):
            if 0 <= pt.x < self.grid_size and 0 <= pt.y < self.grid_size:
                grid[pt.y][pt.x] = "O" if i == 0 else "o"
        if self.food:
            grid[self.food.y][self.food.x] = "F"
        border = "+" + "-" * self.grid_size + "+"
        print(border)
        for row in grid:
            print("|" + "".join(row) + "|")
        print(border)
        print(f"Score: {self.score}  Steps: {self.steps}")

    def _render_pygame(self):
        if not PYGAME_AVAILABLE:
            print("[render] pygame not available; skipping visual render.")
            return

        if self._display is None:
            pygame.init()
            w = self.grid_size * CELL_SIZE
            h = self.grid_size * CELL_SIZE + 40  # extra bar for score
            self._display = pygame.display.set_mode((w, h))
            pygame.display.set_caption("Snake AI")
            self._clock = pygame.time.Clock()
            self._font = pygame.font.SysFont("monospace", 20)

        # Handle quit events so the window can be closed.
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                self._display = None
                return

        self._display.fill((0, 0, 0))

        # Draw food
        if self.food:
            rect = pygame.Rect(
                self.food.x * CELL_SIZE, self.food.y * CELL_SIZE,
                CELL_SIZE, CELL_SIZE,
            )
            pygame.draw.rect(self._display, (200, 0, 0), rect)

        # Draw snake
        for i, pt in enumerate(self.snake):
            color = (0, 200, 0) if i == 0 else (0, 150, 0)
            rect = pygame.Rect(pt.x * CELL_SIZE, pt.y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(self._display, color, rect)
            pygame.draw.rect(self._display, (0, 0, 0), rect, 1)

        # Score bar
        score_surf = self._font.render(
            f"Score: {self.score}   Steps: {self.steps}", True, (255, 255, 255)
        )
        self._display.blit(score_surf, (5, self.grid_size * CELL_SIZE + 5))

        pygame.display.flip()
        self._clock.tick(15)  # 15 FPS default

    def close(self):
        if PYGAME_AVAILABLE and self._display is not None:
            pygame.quit()
            self._display = None
