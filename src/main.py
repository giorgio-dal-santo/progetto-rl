from environment import MuseumEnvironment
from agent import SurveillanceAgent

# Create museum
museum = MuseumEnvironment(rows=3, cols=3)
museum.reset()

# Get available rooms
rooms = list(museum.graph.nodes)

# Create surveillance agent
agent = SurveillanceAgent(
    rooms=rooms,
    temperature=1.0
)

# Simulate 10 surveillance rounds
for round_number in range(10):

    # Agent selects a room
    selected_room = agent.select_action()

    # Museum records the monitored room
    museum.monitor_room(selected_room)

    print(
        f"Round {round_number + 1}: "
        f"Monitoring room {selected_room}"
    )

print("\nCamera history:")
print(museum.last_monitored)
agent.visualize_policy(rows=3, cols=3)