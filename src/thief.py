
import networkx as nx


class Thief:

    def __init__(self, environment, beta=2.0):

        self.environment = environment
        self.beta = beta

        self.position = None
        self.start_room = None
        self.target_room = None

        self.painting_stolen = False
        self.escaped = False

    def reset(self):

        env = self.environment

        self.position = env.start_room
        self.start_room = env.start_room
        self.target_room = env.target_room

        self.painting_stolen = False
        self.escaped = False

    def calculate_movement_cost(self, room):

        env = self.environment

        last_time = env.last_monitored[room]

        n = max(1, env.current_round - last_time)

        cost = 1 + self.beta * (
            2 ** (-(n - 1))
        )

        return cost

    def calculate_shortest_path(self):

        graph = self.environment.graph

        weighted_graph = nx.DiGraph()

        weighted_graph.add_nodes_from(graph.nodes)

        for u, v in graph.edges:

            weighted_graph.add_edge(
                u,
                v,
                weight=self.calculate_movement_cost(v)
            )

            weighted_graph.add_edge(
                v,
                u,
                weight=self.calculate_movement_cost(u)
            )

        path = nx.dijkstra_path(
            weighted_graph,
            source=self.position,
            target=self.target_room,
            weight="weight"
        )

        return path

    def update_target(self):

        if not self.painting_stolen:

            self.painting_stolen = True

            self.target_room = self.start_room

            # print("Painting stolen! Returning to entrance.")

        else:

            self.escaped = True

            # print("Thief escaped successfully!")

    def move(self):

        if self.escaped:
            return

        if self.position == self.target_room:
            self.update_target()

            if self.escaped:
                return

        path = self.calculate_shortest_path()

        if len(path) > 1:

            self.position = path[1]

        if self.position == self.target_room:
            self.update_target()
