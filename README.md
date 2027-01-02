# Museum Heist (PG-2)
todo: brief description

## Project Overview (Project ID: PG-2):
Main Focus stochastic policies, policy gradient

Scientific Objective the project investigates the challenges related to strategic environments that require the use of stochastic policies.

Problem Description A thief is trying to steal a specific painting from an art museum. A security camera is located in the correspondence of each exhibition room, but the security guard in the control room can only watch one video feed at a time. Once per minute, an algorithm selects the next location to show on the screen. Simultaneously, the thief can move to a nearby room or stay in the same room. The thief starts from an unknown initial room, has to reach an unknown target room (the one with the painting they want to steal) and go back to the initial room in order to escape. The thief has a map of the museum and is also in radio contact with a hacker who knows the current active security camera. The episode ends if the surveillance algorithm selects the room currently occupied by the thief, or if it selects the target room after the painting has been stolen, but the thief has already escaped.

Tasks
1. Model the environment as a gridworld, where each cell represents a room and nearby cells communicate through a door unless otherwise specified. Try different museum topologies by inserting “walls” between cells.
2. Model the policy of the adversary (thief) as follows: at each round the adversary computes the shortest path to the target room using the modified costs defined below, then moves to the next cell in the shortest path. The modified cost to move to any neighboring room is `1+𝛃*2^-(n-1)`, where n is the number of rounds since the room was last selected by the surveillance algorithm and `𝛃` is a “prudence” constant. After stealing the painting, the thief’s new target becomes the initial room.
3. Model the surveillance algorithm as an agent that selects a room at each round, using a stateless tabular Softmax policy: each action (room) has a real parameter `θ(a)` and the action probability is proportional to `exp(θ(a)/𝛕)`, where `𝛕>0` is a scalar temperature.
4. Train the surveillance agent using a policy gradient method of choice on repeated episodes (“heists”) and devise a way to evaluate the agent’s performance.
5. Visualize how the learned action probability is distributed across the rooms (e.g. using a heatmap). Discuss how the museum topology, policy temperature, and the thief’s prudence affect the action distribution.

Challenging Variants
1. Make the adversary also adaptive, for example by making the prudence parameter 𝛃 learnable.
2. Make the policy state-dependent by modeling an “alert” state carrying information on whether a missing artwork has been detected by the guard and in which room.

## Repository structure:
| File | Content |
|---|---|
| `museum.py` | Grid, walls, four topologies |
| `thief.py` | Camera-aware Dijkstra |
| `agent.py` | Softmax guard, REINFORCE with baseline, evaluation |
| `env.py` | Gymnasium environment |
| `experiments.py` | Training, baselines, heatmaps, beta and tau studies |

Run: `pip install -r requirements.txt`, then `python test_env.py` and `python experiments.py` (`experiments.py` resumes from `results/runs` if interrupted). Figures and `all_runs.csv` go to `results/`; `results.txt` holds one reference run (5 seeds).

## todo: 
Modelling choices:
- Moves are simultaneous: the thief sees only previous camera choices.
- Shortest-path ties are broken at random.
- Staying is never chosen: costs are frozen while planning, so waiting only adds cost.
- Start and target are drawn uniformly (distinct) each episode.
- After the thief escapes, the environment continues running until the theft is discovered; however, training stops at the point of escape, because later actions cannot change the reward.
- Reward +1 / -1; undiscounted return; truncation (reward 0) after 500 rounds.

## Running the three studies

From the repository root:

```bash
pip install -r requirements.txt
python src/experiments.py --seeds 5 --episodes 40000
```

Run individual studies with:

```bash
PYTHONPATH=src python -m studies.topology
PYTHONPATH=src python -m studies.temperature
PYTHONPATH=src python -m studies.prudence
```

- Topology: compare layouts at tau=1 and beta=2.
- Temperature: vary tau across layouts at beta=2.
- Prudence: vary beta across layouts at tau=1.

Shared training, caching and plotting helpers live in `src/studies/common.py`;
CLI reporting is in `src/studies/runner.py`. Results and cached runs are
written under `src/results/`. Remove or move the cache when changing the
environment or training algorithm to avoid reusing old runs.

Environment checks live in `tests/test_env.py` and can be run with
`python -m pytest tests` (install pytest separately).
