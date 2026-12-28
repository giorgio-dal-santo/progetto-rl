import heapq
import numpy as np


class Thief:
    def __init__(self, museum, beta=2.0):
        self.museum, self.beta = museum, float(beta)

    def room_costs(self, last_seen, t):
        """Cost of ENTERING each room: 1 + beta * 2^-(n-1), where n is the number
        of rounds since the camera last selected it (n=1: the previous round).
        last_seen[s] = -inf for never-selected rooms, so their cost is 1."""
        n = t - last_seen
        return 1.0 + self.beta * np.power(2.0, -(n - 1.0))

    def distances_to(self, target, costs): # simplify using networkx?
        """Dijkstra run backwards from the target: d[s] = cheapest cost s -> target.""" 
        d = [float("inf")] * self.museum.n_rooms
        d[target] = 0.0
        heap = [(0.0, target)]
        while heap:
            dist, v = heapq.heappop(heap)
            if dist > d[v]:
                continue
            through_v = dist + costs[v]          # any neighbour u pays to enter v
            for u in self.museum.neighbors[v]:
                if through_v < d[u]:
                    d[u] = through_v
                    heapq.heappush(heap, (through_v, u))
        return d

    def next_room(self, position, target, last_seen, t, rng):
        """First step of a cheapest path; ties are broken uniformly at random so
        that the thief has no hidden directional bias."""
        costs = self.room_costs(last_seen, t).tolist()
        d = self.distances_to(target, costs)
        options = self.museum.neighbors[position]
        totals = [costs[v] + d[v] for v in options]
        best = min(totals)
        ties = [v for v, c in zip(options, totals) if c <= best + 1e-9]
        return ties[rng.integers(len(ties))]
