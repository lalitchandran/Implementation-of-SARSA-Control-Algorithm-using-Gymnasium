# Implementation-of-SARSA-Control-Algorithm-using-Gymnasium

---

## Aim

To implement the **SARSA control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an action-value function that helps the agent select better actions for reaching the goal state while avoiding holes.

---

## Problem Statement

The `FrozenLake-v1` environment consists of frozen tiles, holes, a start state, and a goal state. The agent must learn, from experience alone, a policy that reaches the goal without falling into a hole.

The objective of this experiment is to:

1. Train an agent with the on-policy SARSA update over many episodes.
2. Use epsilon-greedy action selection with a decaying epsilon for exploration and exploitation.
3. Learn the action-value function $Q(s,a)$ from the transitions the agent actually experiences.
4. Derive the estimated state-value function and the learned policy from the final Q-table.
5. Measure performance as the average reward over the last 1000 episodes and plot the learning curve.

---

## Software Requirements

```bash
pip install gymnasium numpy matplotlib
```

---

## Environment Description

The experiment uses the Gymnasium `FrozenLake-v1` environment with the default 4 × 4 map and slippery dynamics.

```
SFFF
FHFH
FFFH
HFFG
```

Here `S` is the start state, `F` is a frozen (safe) tile, `H` is a hole, and `G` is the goal.

| Component | Description |
|---|---|
| Environment | `FrozenLake-v1` |
| Map | 4 × 4 default map (`map_name="4x4"`) |
| Observation space | 16 discrete states |
| Action space | 4 discrete actions |
| Actions | 0 = Left, 1 = Down, 2 = Right, 3 = Up |
| Reward | +1 for reaching the goal, 0 otherwise |
| Terminal states | Goal (state 15) and hole states (5, 7, 11, 12) |
| Slipperiness | Enabled (`is_slippery=True`) |
| Number of episodes | 10,000 |
| Max steps per episode | 100 |
| Learning rate ($\alpha$) | 0.1 |
| Discount factor ($\gamma$) | 0.99 |
| Initial epsilon | 1.0 |
| Minimum epsilon | 0.05 |
| Epsilon decay (per episode) | 0.9995 |

---

## Theory

SARSA stands for:

$$
S_t, A_t, R_{t+1}, S_{t+1}, A_{t+1}
$$

It is an **on-policy** temporal-difference control method. It updates the Q-value using the action actually selected in the next state, so the learned values reflect the behaviour of the policy being followed, including its exploration.

The SARSA update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma Q(S_{t+1},A_{t+1}) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $A_{t+1}$ | Next action selected using the current policy |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |

When the transition ends an episode (goal or hole), the bootstrapped term is dropped, so the target is just the reward.

---

## Epsilon-Greedy Policy

SARSA uses an epsilon-greedy policy for action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_a Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

Here $\epsilon$ starts at 1.0 and is multiplied by 0.9995 after each episode, but never falls below 0.05. It reaches the minimum after roughly 6,000 episodes, so the last part of training uses 5% random actions.

---

## Algorithm

1. Create the Gymnasium `FrozenLake-v1` environment (4 × 4, slippery).
2. Initialize the Q-table $Q(s,a) = 0$ for all state-action pairs.
3. Set the hyperparameters: $\alpha$, $\gamma$, $\epsilon$, $\epsilon_{\min}$, and the decay factor.
4. For each episode:
   - Reset the environment and choose the first action $A$ with epsilon-greedy.
   - For each step in the episode:
     - Take action $A$, observe reward $R$ and next state $S'$.
     - Choose the next action $A'$ from $S'$ with epsilon-greedy.
     - Update $Q(S,A) \leftarrow Q(S,A) + \alpha\,[R + \gamma Q(S',A') - Q(S,A)]$, using 0 for the future term if the episode has ended.
     - Set $S \leftarrow S'$ and $A \leftarrow A'$.
     - Stop the episode if it terminated or was truncated.
   - Decay $\epsilon$, and store the episode's total reward.
5. Derive the state-value function $V(s) = \max_a Q(s,a)$ and the greedy policy $\pi(s) = \arg\max_a Q(s,a)$.
6. Report the Q-table, state values, policy, and the average reward over the last 1000 episodes, and plot the moving-average learning curve.

---

## Python Program

```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Create FrozenLake Environment
# -------------------------------------------------

env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)

# -------------------------------------------------
# Hyperparameters
# -------------------------------------------------

num_episodes = 10000
max_steps_per_episode = 100

alpha = 0.1          # Learning rate
gamma = 0.99         # Discount factor

epsilon = 1.0        # Initial exploration rate
epsilon_min = 0.05
epsilon_decay = 0.9995

# -------------------------------------------------
# Initialize Q-table
# -------------------------------------------------

Q = np.zeros((env.observation_space.n, env.action_space.n))

# -------------------------------------------------
# Epsilon-Greedy Action Selection
# -------------------------------------------------

def epsilon_greedy_action(state, epsilon):
    """
    Selects an action using epsilon-greedy strategy.
    """
    if np.random.random() < epsilon:
        return env.action_space.sample()
    return np.argmax(Q[state])

# -------------------------------------------------
# SARSA Training
# -------------------------------------------------

episode_rewards = []

for episode in range(num_episodes):

    state, info = env.reset()

    action = epsilon_greedy_action(state, epsilon)

    total_reward = 0

    for step in range(max_steps_per_episode):

        next_state, reward, terminated, truncated, info = env.step(action)

        next_action = epsilon_greedy_action(next_state, epsilon)

        q_target = reward + gamma * Q[next_state, next_action] * (1 - (terminated or truncated))
        Q[state, action] = Q[state, action] + alpha * (q_target - Q[state, action])

        total_reward += reward

        state = next_state
        action = next_action

        if terminated or truncated:
            break

    epsilon = max(epsilon_min, epsilon * epsilon_decay)

    episode_rewards.append(total_reward)

state_values = np.max(Q, axis=1)
learned_policy = np.argmax(Q, axis=1)

# -------------------------------------------------
# Display Functions
# -------------------------------------------------

def print_value_function(values):
    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 4), 3))


def print_policy(policy):
    action_symbols = {
        0: "L",
        1: "D",
        2: "R",
        3: "U"
    }

    policy_grid = np.array(
        [action_symbols[action] for action in policy]
    ).reshape(4, 4)

    print("\nLearned Policy:")
    print(policy_grid)

# -------------------------------------------------
# Output
# -------------------------------------------------

print("Name: S LALIT CHANDRAN")
print("reg no: 212223240077")

print("\nFinal Q-table:")
print(np.round(Q, 3))

print_value_function(state_values)
print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])
print("\nAverage reward over last 1000 episodes:", average_reward)

# -------------------------------------------------
# Plot Learning Curve
# -------------------------------------------------

window = 500

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

plt.figure(figsize=(8, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("SARSA Learning Curve - FrozenLake")
plt.grid(True)
plt.show()

print("Name: S LALIT CHANDRAN")
print("reg no: 212223240077")

env.close()
```

---

## Output
<img width="502" height="592" alt="image" src="https://github.com/user-attachments/assets/348a81c0-395e-4cd1-8415-f8ab024505bc" />


### Learning Curve

The learning curve is a moving average of episode reward with a window of 500 episodes, plotted against the episode number (see the plot in the notebook output).

---

## Result

SARSA was trained for 10,000 episodes on the 4 × 4 slippery FrozenLake environment with epsilon-greedy exploration, decaying from 1.0 to a minimum of 0.05. The final Q-table gave a start-state value of $V(\text{start}) \approx 0.404$, with the learned action at the start state being Left. The average reward over the last 1000 episodes was **0.534**. Since the reward is 1 only when the goal is reached, this means about 53% of those final episodes ended at the goal.

---

## Inference

- SARSA is on-policy: its update uses the action that the epsilon-greedy policy actually selects in the next state. Its learned values therefore include the cost of exploratory moves, which typically makes them more cautious near holes than values from an exact dynamic programming solution.
- The Q-values for the hole states (5, 7, 11, 12) and the goal state (15) are all zero. Episodes end on entering these states, so the agent never selects an action from them and their Q-values are never updated.
- The highest Q-value is at state 14, just above the goal, where the Down action scores 0.888. Values decrease with distance from the goal, which is expected in a discounted MDP with $\gamma = 0.99$.
- The policy arrows in the hole and goal cells are not meaningful. For all-zero rows, `np.argmax` returns the first action, which is why those cells show `L`. They do not affect the agent's performance.
- The average reward of 0.534 is measured while epsilon is still 0.05, so about 5% of the actions in those episodes are random. This is a real cost of slippery dynamics combined with exploration, and a greedy evaluation of the final policy would likely score differently.
- The start-state value of 0.404 is lower than the 0.542 obtained with Policy Iteration on the same map with the same $\gamma$. These are not identical quantities, because SARSA learns its values from sampled, epsilon-greedy experience rather than from the full model, so it has not yet converged to the optimal values.
- Results vary between runs because the environment and exploration are random and no seed is set. Repeating training with fixed seeds would show how much of the difference from the dynamic programming values is due to sampling noise.
