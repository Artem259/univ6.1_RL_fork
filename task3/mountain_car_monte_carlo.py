import gym
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import random

from tqdm import tqdm

from env.discrete_mountain_car import DiscreteMountainCar
from tools import show_policy_heatmap

max_episode_steps = 500

def epsilon_greedy_policy(state, Q, env, epsilon):
    if random.uniform(0, 1) < epsilon:
        return env.action_space.sample()
    else:
        return max(range(env.action_space.n), key=lambda x: Q[(state, x)])


def generate_episode(Q, epsilon):
    episode = {'data': [], 'steps': 0, 'success': 0}
    state, _ = env.reset()

    while True:

        # select the action according to the epsilon-greedy policy
        action = epsilon_greedy_policy(state, Q, env, epsilon)

        # perform the selected action and store the next state information
        next_state = state
        terminated, truncated = False, False
        while next_state == state and not (terminated or truncated):
            next_state, reward, terminated, truncated, info = env.step(action)
            episode['steps'] += 1

        # store the state, action, reward in the episode list
        episode['data'].append((state, action, reward))

        # if the next state is a final state then break the loop else update the next state to the current
        # state
        if terminated or truncated:
            if terminated:
                episode['success'] = 1
            break

        state = next_state

    return episode


def generate_policy(Q):
    policy = np.zeros(env.observation_space.n)
    policy.fill(np.nan)

    states = {state for (state, action) in Q.keys()}
    for state in states:
        policy[state] = max(list(range(env.action_space.n)), key=lambda x: Q[(state, x)])

    return policy


def test_policy(policy, env):
    num_episodes = 5000
    num_timesteps = 1000
    num_successes = 0

    for i in range(num_episodes):
        state, _ = env.reset()

        for t in range(num_timesteps):
            action = int(policy[state])
            state, reward, terminated, truncated, _ = env.step(action)

            if terminated:
                num_successes += 1

            if terminated or truncated:
                break

    return num_successes / num_episodes


if __name__ == '__main__':
    bins = (40, 20)
    render_mode = 'rgb_array'
    env = DiscreteMountainCar(bins=bins, render_mode=render_mode)
    env.env._max_episode_steps = max_episode_steps

    Q = defaultdict(float)
    total_return = defaultdict(float)
    N = defaultdict(int)

    window_size = 100
    moving_successes = deque(maxlen=window_size)
    moving_steps = deque(maxlen=window_size)
    success_rates = []
    epsilons = []
    episodes = []
    avg_steps = []

    num_iterations = 50_000
    print(f"{max_episode_steps=}")
    print(f"{window_size=}")
    pbar = tqdm(range(num_iterations))
    for i in pbar:
        epsilon = max(0.1, 1 - (i / num_iterations) ** 2)
        episode = generate_episode(Q, epsilon)

        all_state_action_pairs = [(s, a) for (s, a, r) in episode['data']]
        rewards = [r for (s, a, r) in episode['data']]

        moving_successes.append(episode['success'])
        success_rate = np.mean(moving_successes)

        normalized_steps = episode['steps'] / max_episode_steps
        moving_steps.append(normalized_steps)
        avg_step_count = np.mean(moving_steps)

        pbar.set_postfix({
            'eps': f'{epsilon:.2f}',
            'steps': f'{avg_step_count:.2f}',
            'success_rate': f'{success_rate:.2f}',
        })

        success_rates.append(success_rate)
        epsilons.append(epsilon)
        episodes.append(i + 1)
        avg_steps.append(avg_step_count)

        for t, (state, action, reward) in enumerate(episode['data']):
            if not (state, action) in all_state_action_pairs[0:t]:
                R = sum(rewards[t:])
                total_return[(state, action)] += R
                N[(state, action)] += 1
                Q[(state, action)] = total_return[(state, action)] / N[(state, action)]

    # === PLOTTING ===
    plt.figure(figsize=(10, 6))
    plt.plot(episodes, epsilons, label='Epsilon', color='orange', linestyle='--')
    plt.plot(episodes, avg_steps, label='Steps (normalized moving average)', color='blue')
    plt.plot(episodes, success_rates, label='Success Rate (moving average)', color='red')
    plt.xlabel('Episode')
    plt.ylabel('Value')
    plt.title('Performance Over Episodes')
    plt.grid(True, alpha=0.3)
    plt.legend(bbox_to_anchor=(1, 1), loc='upper left')
    plt.show()

    policy = generate_policy(Q)
    show_policy_heatmap(policy, env)
    env.close()

    env = DiscreteMountainCar(bins=bins, render_mode='rgb_array')
    print(test_policy(policy, env))
    env.close()
