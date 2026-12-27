from environment import MuseumEnvironment
from thief import Thief
from agent import SurveillanceAgent
from training import train_agent, evaluate_agent
from training import plot_training_progress


rows = 10
cols = 10

museum = MuseumEnvironment(rows, cols)
thief = Thief(museum, beta=1.0)

rooms = list(museum.graph.nodes)

# 1. Evaluate an untrained agent
baseline_agent = SurveillanceAgent(
    rooms,
    temperature=1.0
)

print("UNTRAINED AGENT")
baseline_results = evaluate_agent(
    museum, thief, baseline_agent, episodes=500
)

# 2. Train a separate agent
trained_agent = SurveillanceAgent(
    rooms,
    temperature=1.0
)

print("\nTRAINING AGENT")
training_rewards = train_agent(
    museum,
    thief,
    trained_agent,
    episodes=3000,
    batch_size=20,
    learning_rate=0.01,
)

# 3. Evaluate the trained agent
print("\nTRAINED AGENT")
trained_results = evaluate_agent(
    museum, thief, trained_agent, episodes=500
)

# 4. Visualize the learned policy
trained_agent.visualize_policy(rows, cols)

# 5. Plot the training progress
plot_training_progress(training_rewards)