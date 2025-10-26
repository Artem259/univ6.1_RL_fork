import gymnasium as gym
import numpy as np


class DiscreteMountainCar(gym.Env):
    """
    Discrete version of MountainCar-v0.
    - Position and Velocity are discretized into bins.
    """

    def __init__(self, bins, render_mode=None, *args, **kwargs):
        super().__init__()
        self.env = gym.make("MountainCar-v0", render_mode=render_mode, *args, **kwargs)
        self.bins = bins

        # Define discrete observation space
        self.observation_space = gym.spaces.Discrete(bins[0] * bins[1])
        self.action_space = self.env.action_space

        low = self.env.observation_space.low
        high = self.env.observation_space.high
        self.pos_edges = np.linspace(low[0], high[0], self.bins[0] + 1)
        self.vel_edges = np.linspace(low[1], high[1], self.bins[1] + 1)
        self.pos_centers = 0.5 * (self.pos_edges[:-1] + self.pos_edges[1:])
        self.vel_centers = 0.5 * (self.vel_edges[:-1] + self.vel_edges[1:])

        self.state = None
        self.reset()

    @property
    def unwrapped(self):
        return self

    def observation2bins(self, obs):
        """Return (position_bin, velocity_bin)."""
        pos, vel = obs
        pos_idx = np.digitize(pos, self.pos_edges, right=True) - 1
        vel_idx = np.digitize(vel, self.vel_edges, right=True) - 1
        pos_idx = np.clip(pos_idx, 0, self.bins[0] - 1)
        vel_idx = np.clip(vel_idx, 0, self.bins[1] - 1)
        return pos_idx, vel_idx

    def bins2state(self, pos_idx, vel_idx):
        """Return discrete state index."""
        return pos_idx * self.bins[1] + vel_idx

    def state2bins(self, state):
        """Return (position_bin, velocity_bin)."""
        pos_idx = state // self.bins[1]
        vel_idx = state % self.bins[1]
        return pos_idx, vel_idx

    def bins2observation(self, pos_idx, vel_idx):
        """Return continuous observation values (position, velocity)."""
        pos = self.pos_centers[pos_idx]
        vel = self.vel_centers[vel_idx]
        return pos, vel

    def observation2state(self, obs):
        """Return discrete state index."""
        return self.bins2state(*self.observation2bins(obs))

    def state2observation(self, state):
        """Return continuous observation values (position, velocity)."""
        return self.bins2observation(*self.state2bins(state))

    def _normalize_with_edges(self, pos, vel):
        # Normalize position to [0,1]
        pos_norm = (pos - self.pos_edges[0]) / (self.pos_edges[-1] - self.pos_edges[0])
        pos_norm = np.clip(pos_norm, 0.0, 1.0)

        # Normalize velocity to [-1,1] (preserve direction)
        vel_norm = 2 * (vel - self.vel_edges[0]) / (self.vel_edges[-1] - self.vel_edges[0]) - 1
        vel_norm = np.clip(vel_norm, -1.0, 1.0)

        return pos_norm, vel_norm

    def _compute_reward(self, state, reward, terminated):
        pos, vel = self.state2observation(state)
        pos_norm, vel_norm = self._normalize_with_edges(pos, vel)

        pos_weight = 1.0  # weight for position
        vel_weight = 0.5  # weight for velocity
        r = pos_weight * pos_norm + vel_weight * vel_norm

        if terminated:
            r += 1.0
        return r

    def reset(self, *args, **kwargs):
        """Reset base env first, then update discrete internal state."""
        obs, info = self.env.reset(*args, **kwargs)
        self.state = self.observation2state(obs)
        return self.state, info

    def step(self, action):
        """
        Step the base environment first,
        then update internal discrete state based on returned observation.
        """
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.state = self.observation2state(obs)
        reward = self._compute_reward(self.state, reward, terminated)
        if self.env.render_mode == 'human':
            self.render()
        return self.state, reward, terminated, truncated, info

    def render(self):
        if self.env.render_mode == 'human':
            pos_idx, vel_idx = self.state2bins(self.state)
            pos, vel = self.state2observation(self.state)
            arrow = "→" if vel > 0 else "←"
            print(f"Position: {pos:.2f} [{pos_idx}], Velocity: {arrow}{abs(vel):.2f} [{vel_idx}]")
        return self.env.render()

    def close(self):
        return self.env.close()
