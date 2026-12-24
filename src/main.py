from environment import MuseumEnvironment
from thief import Thief

# Create museum
museum = MuseumEnvironment(rows=3, cols=3)

# Initialize heist
museum.reset()

# Create thief
thief = Thief(museum, beta=2.0)

thief.reset()

print("Starting room:", thief.start_room)
print("Painting room:", thief.target_room)

print("\nStarting heist...\n")

while not thief.escaped:

    # Move thief
    thief.move()

    print(
        "Round:", museum.current_round,
        "| Position:", thief.position,
        "| Target:", thief.target_room,
        "| Painting stolen:", thief.painting_stolen
    )

    # Advance time
    museum.current_round += 1

print("\nHeist completed!")
