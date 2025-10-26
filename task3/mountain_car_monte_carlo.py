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
    episode = []
    state, _ = env.reset()

    while True:

        # select the action according to the epsilon-greedy policy
        action = epsilon_greedy_policy(state, Q, env, epsilon)

        # perform the selected action and store the next state information
        next_state = state
        terminated, truncated = False, False
        while next_state == state and not (terminated or truncated):
            next_state, reward, terminated, truncated, info = env.step(action)
        # next_state, reward, terminated, truncated, info = env.step(action)
        # t += 1

        # store the state, action, reward in the episode list
        episode.append((state, action, reward, terminated))

        # if the next state is a final state then break the loop else update the next state to the current
        # state
        if terminated or truncated:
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
    success_rates = []
    epsilons = []
    episodes = []

    # num_iterations = 100_000  # 15 min
    num_iterations = 50_000
    pbar = tqdm(range(num_iterations))
    for i in pbar:
        epsilon = max(0.1, 1 - (i / num_iterations) ** 2)
        episode = generate_episode(Q, epsilon)

        # get all the state-action pairs in the episode
        all_state_action_pairs = [(s, a) for (s, a, r, _) in episode]

        # store all the rewards obtained in the episode in the rewards list
        rewards = [r for (s, a, r, _) in episode]

        is_success = 1 if episode[-1][3] else 0
        moving_successes.append(is_success)
        success_rate = np.mean(moving_successes)
        pbar.set_postfix({'eps': f'{epsilon:.2f}', 'success_rate': f'{success_rate:.2f}'})

        success_rates.append(success_rate)
        epsilons.append(epsilon)
        episodes.append(i + 1)

        # for each step in the episode
        for t, (state, action, reward, _) in enumerate(episode):

            # if the state-action pair is occurring for the first time in the episode
            if not (state, action) in all_state_action_pairs[0:t]:
                # compute the return R of the state-action pair as the sum of rewards
                R = sum(rewards[t:])

                # update total return of the state-action pair
                total_return[(state, action)] = total_return[(state, action)] + R

                # update the number of times the state-action pair is visited
                N[(state, action)] += 1

                # compute the Q value by just taking the average
                Q[(state, action)] = total_return[(state, action)] / N[(state, action)]

    plt.figure(figsize=(8, 5))
    plt.plot(episodes, success_rates, label='Success Rate (moving average)')
    plt.plot(episodes, epsilons, label='Epsilon')
    plt.xlabel('Episode')
    plt.ylabel('Success Rate')
    plt.title('Monte Carlo Learning: Success Rate vs Episodes')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.show()

    policy = generate_policy(Q)
    show_policy_heatmap(policy, env)

    env = DiscreteMountainCar(bins=bins, render_mode='rgb_array')
    print(test_policy(policy, env))