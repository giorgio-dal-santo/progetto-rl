from environment import MuseumEnvironment
from thief import Thief
from agent import SurveillanceAgent
from training import train_agent

# Create the museum
museum = MuseumEnvironment(rows=3, cols=3)

# Create the thief
thief = Thief(museum, beta=1.0)

# Create the surveillance agent
rooms = list(museum.graph.nodes)

agent = SurveillanceAgent(
    rooms,
    temperature=1.0
)

# Train the agent
results = train_agent(
    museum,
    thief,
    agent,
    episodes=100,
    batch_size=20,
    learning_rate=0.01
)

# Display the learned policy
agent.visualize_policy(rows=3, cols=3)