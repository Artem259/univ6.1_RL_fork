import gymnasium as gym
import numpy as np


class DiscreteMountainCar(gym.Env):
    """
    Discrete version of MountainCar-v0.
    - Position and Velocity are discretized into bins.
    """

    def __init__(self, bins, computation_method='dynamics', render_mode=None, *args, **kwargs):
        super().__init__()
        self.env = gym.make("MountainCar-v0", render_mode=render_mode, *args, **kwargs)
        self.bins = bins
        self.computation_method = computation_method

        # Define discrete observation space
        self.observation_space = gym.spaces.Discrete(bins[0] * bins[1])
        self.action_space = self.env.action_space

        low = self.env.observation_space.low
        high = self.env.observation_space.high
        self.pos_edges = np.linspace(low[0], high[0], self.bins[0] + 1)
        self.vel_edges = np.linspace(low[1], high[1], self.bins[1] + 1)
        self.pos_centers = 0.5 * (self.pos_edges[:-1] + self.pos_edges[1:])
        self.vel_centers = 0.5 * (self.vel_edges[:-1] + self.vel_edges[1:])

        self._P = None

        self.state = None
        self.reset()

    @property
    def unwrapped(self):
        return self

    @property
    def P(self):
        if self._P is None:
            self._P = self._compute_transition_probabilities()
        return self._P

    @property
    def decoded_state(self):
        return self.decode_state(self.state)

    def decode_state(self, state):
        """Return (position_bin, velocity_bin)."""
        pos_idx = state // self.bins[1]
        vel_idx = state % self.bins[1]
        return pos_idx, vel_idx

    def encode_state(self, pos_idx, vel_idx):
        """Return discrete state index."""
        return pos_idx * self.bins[1] + vel_idx

    def _compute_reward(self, terminated):
        return 1 if terminated else 0

    def _dynamics(self, obs, action):
        """Compute next state using transition dynamics formula."""
        position, velocity = obs
        force = 0.001
        gravity = 0.0025

        velocity = velocity + (action - 1) * force - np.cos(3 * position) * gravity
        velocity = np.clip(velocity, -0.07, 0.07)
        position = position + velocity
        position = np.clip(position, -1.2, 0.6)

        if position <= -1.2 and velocity < 0:
            velocity = 0.0

        terminated = bool(position >= 0.5)
        next_obs = np.array([position, velocity])
        return next_obs, terminated

    def _compute_transition_probabilities(self):
        """Precompute transition probabilities."""
        P = {s: {a: [] for a in range(self.action_space.n)} for s in range(self.observation_space.n)}
        steps_per_state = 10

        for s in range(self.observation_space.n):
            # Convert s back to continuous observation
            pos_idx, vel_idx = self.decode_state(s)
            pos_val = self.pos_centers[pos_idx]
            vel_val = self.vel_centers[vel_idx]
            obs = np.array([pos_val, vel_val])

            for a in range(self.action_space.n):
                p = {}
                for steps in range(1, steps_per_state + 1):
                    next_obs = obs.copy()
                    if self.computation_method == 'dynamics':
                        for _ in range(steps):
                            next_obs, terminated = self._dynamics(next_obs, a)
                            if terminated:
                                break
                    elif self.computation_method == 'simulation':
                        env = self.env.unwrapped
                        env.state = next_obs
                        for _ in range(steps):
                            next_obs, _, terminated, _, _ = env.step(a)
                            if terminated:
                                break
                        self.reset()
                    else:
                        raise ValueError(f"Unknown computation method: '{self.computation_method}'")
                    next_s = self._discretize(next_obs)[0]
                    reward = self._compute_reward(terminated)
                    if next_s in p:
                        new_prob = ((p[next_s][0] * steps_per_state) + 1) / steps_per_state
                    else:
                        new_prob = 1 / steps_per_state
                    p[next_s] = (new_prob, next_s, reward, terminated)
                P[s][a] = list(p.values())

                prob_sum = sum(v[0] for v in p.values())
                assert abs(prob_sum - 1.0) < 1e-6
        return P

    def _discretize(self, obs):
        """Discretize continuous observation to integer state"""
        pos, vel = obs
        pos_idx = np.digitize(pos, self.pos_edges) - 1
        vel_idx = np.digitize(vel, self.vel_edges) - 1
        pos_idx = np.clip(pos_idx, 0, self.bins[0] - 1)
        vel_idx = np.clip(vel_idx, 0, self.bins[1] - 1)
        state = self.encode_state(pos_idx, vel_idx)
        return state, pos_idx, vel_idx

    def reset(self, *args, **kwargs):
        """Reset base env first, then update discrete internal state."""
        obs, info = self.env.reset(*args, **kwargs)
        self.state = self._discretize(obs)[0]
        return self.state, info

    def step(self, action):
        """
        Step the base environment first,
        then update internal discrete state based on returned observation.
        """
        obs, _, terminated, truncated, info = self.env.step(action)
        self.state = self._discretize(obs)[0]
        reward = self._compute_reward(terminated)
        return self.state, reward, terminated, truncated, info

    def render(self):
        if self.env.render_mode == 'human':
            pos_idx, vel_idx = self.decoded_state
            pos_val = self.pos_centers[pos_idx]
            vel_val = self.vel_centers[vel_idx]
            arrow = "→" if vel_val > 0 else "←"
            print(f"Position: {pos_val:.2f} [{pos_idx}], Velocity: {arrow}{abs(vel_val):.2f} [{vel_idx}]")
        return self.env.render()

    def close(self):
        return self.env.close()
