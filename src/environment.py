import networkx as nx
import numpy as np
import matplotlib.pyplot as plt


class MuseumEnvironment:

    def __init__(self, rows=3, cols=3):

        self.rows = rows
        self.cols = cols

        self.graph = nx.Graph()

        # Create rooms
        for r in range(rows):
            for c in range(cols):

                room = r * cols + c

                self.graph.add_node(
                    room,
                    position=(c, -r)
                )

        # Create doors
        for r in range(rows):
            for c in range(cols):

                room = r * cols + c

                if c < cols - 1:
                    self.graph.add_edge(
                        room, room + 1
                    )

                if r < rows - 1:
                    self.graph.add_edge(
                        room, room + cols
                    )

    def add_wall(self, room1, room2):

        if self.graph.has_edge(room1, room2):
            self.graph.remove_edge(room1, room2)
        else:
            raise ValueError("Rooms are not connected")

    def reset(self):

        rooms = list(self.graph.nodes)

        self.start_room = np.random.choice(rooms)

        possible_targets = [
            room for room in rooms
            if room != self.start_room
        ]

        self.target_room = np.random.choice(
            possible_targets
        )

        self.thief_position = self.start_room

        self.painting_stolen = False

        self.current_round = 0

        self.last_monitored = {
            room: 0 for room in rooms
        }

        return self.start_room, self.target_room

    def monitor_room(self, room):

        if room not in self.graph.nodes:
            raise ValueError("Invalid room")

        self.current_round += 1

        self.last_monitored[room] = self.current_round

    def visualize(self):

        positions = nx.get_node_attributes(
            self.graph,
            "position"
        )

        nx.draw(
            self.graph,
            positions,
            with_labels=True,
            node_size=1200,
            node_color="lightblue",
            font_size=12,
            font_weight="bold"
        )

        plt.title("Museum Layout")
        plt.show()
