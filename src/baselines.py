import numpy as np


class UniformSurveillance:
    """
    Independently samples a room with equal probability
    on every round.
    """

    def __init__(self, rooms):
        self.rooms = list(rooms)
        self.probabilities = np.ones(len(self.rooms)) / len(self.rooms)

    def select_action_with_info(self):
        index = np.random.choice(
            len(self.rooms),
            p=self.probabilities
        )

        room = self.rooms[index]

        return room, index, self.probabilities.copy()


class FixedSurveillance:
    """
    Always monitors the same specified room.
    """

    def __init__(self, rooms, fixed_room):
        self.rooms = list(rooms)

        if fixed_room not in self.rooms:
            raise ValueError("Fixed room is not in the museum.")

        self.fixed_room = fixed_room
        self.fixed_index = self.rooms.index(fixed_room)

    def select_action_with_info(self):
        probabilities = np.zeros(len(self.rooms))
        probabilities[self.fixed_index] = 1.0

        return (
            self.fixed_room,
            self.fixed_index,
            probabilities
        )