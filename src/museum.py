from collections import deque


class Museum:
    """H x W grid. Room ids are 0..H*W-1 (row-major). A wall removes the door
    between two adjacent rooms; blocked cells are excluded from rooms."""

    def __init__(self, height, width, walls=(), blocked=(), name="museum"):
        self.height, self.width, self.name = height, width, name
        self.n_rooms = height * width
        self.blocked = {self.room(*rc) for rc in blocked}
        self.active_rooms = [s for s in range(self.n_rooms) if s not in self.blocked]

        self.walls = set()
        for a, b in walls:  # a, b are (row, col)
            if abs(a[0] - b[0]) + abs(a[1] - b[1]) != 1:
                raise ValueError(f"wall between non-adjacent cells: {a}, {b}")
            self.walls.add(frozenset((self.room(*a), self.room(*b))))

        self.neighbors = [self._doors(s) for s in range(self.n_rooms)]
        if self.active_rooms:
            start = self.active_rooms[0]
            if self._reachable(start) != set(self.active_rooms):
                raise ValueError(f"{name}: some active rooms are unreachable")

    def room(self, r, c):
        return r * self.width + c

    def cell(self, s):
        return divmod(s, self.width)

    def _doors(self, s):
        if s in self.blocked:
            return []
        r, c = self.cell(s)
        out = []
        for rr, cc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= rr < self.height and 0 <= cc < self.width:
                t = self.room(rr, cc)
                if t not in self.blocked and frozenset((s, t)) not in self.walls:
                    out.append(t)
        return out

    def _reachable(self, start):
        seen, queue = {start}, deque([start])
        while queue:
            for t in self.neighbors[queue.popleft()]:
                if t not in seen:
                    seen.add(t)
                    queue.append(t)
        return seen



def topologies():
    """A collection of museums with different graph structures."""
    
    # 1. Fully open grid
    open_plan = Museum(5, 5, name="open")

    # 2. Two wings joined through one central door
    wings = Museum(5, 5, [((r, 1), (r, 2)) for r in (0, 1, 3, 4)], name="two_wings")

    # 3. Central vault with one entrance
    vault_walls = []
    for k in (1, 2, 3):
        vault_walls += [((0, k), (1, k)), ((3, k), (4, k)), ((k, 0), (k, 1)), ((k, 3), (k, 4))]
    vault_walls.remove(((3, 2), (4, 2)))         # the only door to the vault
    vault = Museum(5, 5, vault_walls, name="vault")

    # 4. Serpentine: a single long corridor (no alternative routes at all).
    snake = []
    for r in range(4):
        open_col = 4 if r % 2 == 0 else 0
        snake += [((r, c), (r + 1, c)) for c in range(5) if c != open_col]
    corridor = Museum(5, 5, snake, name="corridor")

    return {m.name: m for m in (open_plan, wings, vault, corridor)}

