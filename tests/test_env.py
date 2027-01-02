import numpy as np
from gymnasium.utils.env_checker import check_env

from agent import softmax
from env import MuseumHeistEnv
from museum import Museum, topologies
from thief import Thief

def test_environment_and_thief():
    m = Museum(1, 4)
    th = Thief(m, beta=2.0)
    never = np.full(4, -np.inf)
    assert np.allclose(th.room_costs(never, 1), 1)
    seen = never.copy(); seen[1] = 3
    assert th.room_costs(seen, 4)[1] == 3.0 and th.room_costs(seen, 5)[1] == 2.0

    # Corridor: camera elsewhere -> thief steals and escapes in 6 moves.
    env = MuseumHeistEnv(m, start=0, target=3)
    env.reset(seed=0)
    for i in range(6):
        _, r, term, _, info = env.step(0 if i < 5 else 1)
    assert info["outcome"] == "escaped" and r == -1 and not term
    _, r, term, _, _ = env.step(3)
    assert term and r == 0                            # theft discovered

    env.reset(seed=0)
    _, r, term, _, info = env.step(1)                 # thief enters room 1
    assert term and r == 1 and info["outcome"] == "caught"

    # A watched room is avoided when an equally long alternative exists.
    m2 = Museum(2, 2)
    th = Thief(m2, beta=2.0)
    seen = np.full(4, -np.inf); seen[1] = 1
    rng = np.random.default_rng(0)
    assert all(th.next_room(0, 3, seen, 2, rng) == 2 for _ in range(50))

    assert np.isclose(softmax(np.array([1000.0, 0.0]), 0.1).sum(), 1)
    for museum in topologies().values():
        check_env(MuseumHeistEnv(museum), skip_render_check=True)
