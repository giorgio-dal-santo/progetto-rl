from environment import MuseumEnvironment
from thief import Thief
from agent import SurveillanceAgent
from training import train_agent, evaluate_agent
from training import plot_training_progress
from baselines import UniformSurveillance, FixedSurveillance

rows = 3
cols = 3

museum = MuseumEnvironment(rows, cols)
thief = Thief(museum, beta=1.0)

rooms = list(museum.graph.nodes)

# Baseline 1: Uniform surveillance
uniform_agent = UniformSurveillance(rooms)

# Baseline 2: Fixed surveillance
fixed_agent = FixedSurveillance(
    rooms,
    fixed_room=4
)

# Baseline 3: Trained Softmax
trained_agent = SurveillanceAgent(
    rooms,
    temperature=1.0
)

# Train only the Softmax agent
training_rewards = train_agent(
    museum,
    thief,
    trained_agent,
    episodes=3000,
    batch_size=20,
    learning_rate=0.01,
)

# Evaluate all three agents
agents = {
    "Uniform": uniform_agent,
    "Fixed (room 4)": fixed_agent,
    "Trained Softmax": trained_agent
}

results = {}

for name, agent in agents.items():

    print(f"\nEvaluating: {name}")

    results[name] = evaluate_agent(
        museum,
        thief,
        agent,
        episodes=500
    )

# Visualize the learned policy
trained_agent.visualize_policy(rows, cols)

# Plot the training progress
plot_training_progress(training_rewards)