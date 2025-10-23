import argparse
import numpy as np

from env.discrete_mountain_car import DiscreteMountainCar
from tools import show_policy_heatmap


def make_env(bins, render_mode, computation_method='dynamics'):
    return DiscreteMountainCar(bins=bins, computation_method=computation_method, render_mode=render_mode)


def compute_value_function(policy, env, num_iterations=100000, threshold=1e-20, gamma=0.9):
    # now, we will initialize the value table, with the value of all states to zero
    value_table = np.zeros(env.observation_space.n)

    # for every iteration
    for i in range(num_iterations):

        # update the value table, that is, we learned that on every iteration, we use the updated value
        # table (state values) from the previous iteration
        updated_value_table = np.copy(value_table)

        # thus, for each state, we select the action according to the given policy and then we update the
        # value of the state using the selected action as shown below

        # for each state
        for s in range(env.observation_space.n):
            # select the action in the state according to the policy
            a = policy[s]

            # compute the value of the state using the selected action
            value_table[s] = sum([prob * (r + gamma * updated_value_table[s_])
                                  for prob, s_, r, _ in env.unwrapped.P[s][a]])

        # after computing the value table, that is, value of all the states, we check whether the
        # difference between value table obtained in the current iteration and previous iteration is
        # less than or equal to a threshold value if it is less then we break the loop and return the
        # value table as an accurate value function of the given policy

        if np.sum(np.fabs(updated_value_table - value_table)) <= threshold:
            break

    return value_table

def extract_policy(env, value_table, gamma=0.9):
    # first, we initialize the policy with zeros, that is, first, we set the actions for all the states to
    # be zero
    policy = np.zeros(env.observation_space.n)

    # now, we compute the Q function using the optimal value function obtained from the
    # previous step. After computing the Q function, we can extract policy by selecting action which has
    # maximum Q value. Since we are computing the Q function using the optimal value
    # function, the policy extracted from the Q function will be the optimal policy.

    # As shown below, for each state, we compute the Q values for all the actions in the state and
    # then we extract policy by selecting the action which has maximum Q value.

    # for each state
    for s in range(env.observation_space.n):
        # compute the Q value of all the actions in the state
        Q_values = [sum([prob * (r + gamma * value_table[s_])
                         for prob, s_, r, _ in env.unwrapped.P[s][a]])
                    for a in range(env.action_space.n)]

        # extract policy by selecting the action which has maximum Q value
        policy[s] = np.argmax(np.array(Q_values))

    return policy

def policy_iteration(env, gamma):
    # set the number of iterations
    num_iterations = 1000

    # we learned that in the policy iteration method, we begin by initializing a random policy.
    # so, we will initialize the random policy which selects the action 0 in all the states
    policy = np.zeros(env.observation_space.n)

    # for every iteration
    for i in range(num_iterations):
        # compute the value function using the policy
        value_function = compute_value_function(policy, env, gamma=gamma)

        # extract the new policy from the computed value function
        new_policy = extract_policy(env, value_function, gamma=gamma)

        # if the policy and new_policy are same then break the loop
        if np.all(policy == new_policy):
            break

        # else, update the current policy to new_policy
        policy = new_policy

    return policy

def test(env, optimal_policy, render=True):

    state = env.reset()[0]
    if render:
        env.render()

    total_reward = 0
    steps = 0
    for _ in range(1000):
        action = int(optimal_policy[state])
        state, reward, terminated, truncated, info = env.step(action)

        if render:
            env.render()

        total_reward += reward
        steps += 1
        if terminated or truncated:
            break

    return total_reward, steps


def start(bins, gamma, episodes, computation_method, plt_title="", verbose=True):
    env = make_env(bins=bins, computation_method=computation_method, render_mode="rgb_array")
    print("Observation Space:", env.observation_space, '\n')

    optimal_policy = policy_iteration(env, gamma=gamma)
    show_policy_heatmap(optimal_policy, env, plt_title=plt_title)

    print("Running test:")
    render_mode = "human" if verbose else "rgb_array"
    env = make_env(bins=bins, render_mode=render_mode)
    reward, steps = test(env, optimal_policy)
    print("Total reward and steps from a single test run:", reward, steps, '\n')

    env = make_env(bins=bins, render_mode="rgb_array")
    sum_reward = 0
    steps_sum = 0
    for _ in range(episodes):
        reward, steps = test(env, optimal_policy, render=False)
        sum_reward += reward
        if reward > 0:
            steps_sum += steps

    print(f"Average reward over {episodes} episodes:", sum_reward / episodes)

    num_successes = sum_reward
    print("Average number of steps per successful episode:", steps_sum / num_successes)

    env.close()
    return optimal_policy


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run the RL environment with configurable parameters.")
    parser.add_argument('--bins', type=int, nargs=2, default=[40, 20],
                        help='Number of bins for each dimension, e.g., --bins 40 20')
    parser.add_argument('--gamma', type=float, default=0.9,
                        help='Discount factor')
    parser.add_argument('--episodes', type=int, default=5000,
                        help='Number of testing episodes')
    parser.add_argument('--method', type=str, default='dynamics',
                        help=("Computation method for transition probabilities. "
                              "'dynamics' uses analytical state-transition equations, "
                              "while 'simulation' runs the actual environment dynamics "
                              "via Gym's simulator."))

    args = parser.parse_args()

    bins = tuple(args.bins)
    gamma = args.gamma
    episodes = args.episodes
    computation_method = args.method

    start(bins, gamma, episodes, computation_method)
