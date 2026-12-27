import numpy as np

def run_episode(env, thief, agent, max_steps=200):
    # Reset the environment and thief
    env.reset()
    thief.reset()

    # Store the actions and probabilities for REINFORCE
    trajectory = []

    outcome = None

    for step in range(max_steps):

        # 1. Surveillance agent selects a room
        room, action_index, probabilities = (
            agent.select_action_with_info()
        )

        trajectory.append((action_index, probabilities))

        # 2. Check whether the thief is caught
        if room == thief.position:
            outcome = "caught"
            break

        # 3. Record the selected camera
        # monitor_room() also increments current_round
        env.monitor_room(room)

        # 4. Move the thief one room
        thief.move()

        # 5. Check whether the thief escaped
        if thief.escaped:
            outcome = "escaped"
            break

    # A safety limit prevents an episode running forever.
    if outcome is None:
        outcome = "timeout"

    # Reward at the end of the episode
    if outcome == "caught":
        terminal_reward = 1.0
    else:
        terminal_reward = -1.0

    return trajectory, terminal_reward, outcome

def calculate_returns(trajectory, terminal_reward, gamma=1.0):
    returns = []

    G = terminal_reward

    for _ in reversed(trajectory):
        returns.insert(0, G)
        G = gamma * G

    return returns

def train_agent(
    env,
    thief,
    agent,
    episodes=3000,
    learning_rate=0.01,
    gamma=1.0
):
    results = []

    for episode in range(episodes):

        # Run one complete heist
        trajectory, reward, outcome = run_episode(
            env, thief, agent
        )

        # Calculate the return for every action
        returns = calculate_returns(
            trajectory,
            reward,
            gamma
        )

        # Update the Softmax policy
        agent.update_policy(
            trajectory,
            returns,
            learning_rate
        )

        results.append(reward)

        # Display progress every 100 episodes
        if (episode + 1) % 100 == 0:
            recent_rewards = results[-100:]
            catch_rate = sum(
                1 for r in recent_rewards if r > 0
            ) / 100

            print(
                f"Episode {episode + 1}/{episodes} | "
                f"Catch rate: {catch_rate:.2%} | "
                f"Average reward: {np.mean(recent_rewards):.3f}"
            )

    return results