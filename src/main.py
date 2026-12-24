from environment import MuseumEnvironment

# Create a 3x3 museum
museum = MuseumEnvironment(rows=3, cols=3)

# Visualize the original museum
museum.visualize()

# Add a wall between rooms 1 and 4
museum.add_wall(1, 4)

# Visualize the modified museum
museum.visualize()

# Initialize a new heist
start, target = museum.reset()

print("Starting room:", start)
print("Painting room:", target)

# Monitor room 4
museum.monitor_room(4)

print("Current round:", museum.current_round)
print("Camera history:", museum.last_monitored)
