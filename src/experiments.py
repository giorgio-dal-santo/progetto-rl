from agent import SurveillanceAgent
from baselines import FixedSurveillance, UniformSurveillance
from environment import MuseumEnvironment
from thief import Thief
from training import evaluate_agent, train_agent


# 1. Baseline comparison
def run_baseline_experiment(museum):
    rooms = list(museum.graph.nodes)
    thief = Thief(museum, beta=1.0)

    uniform_agent = UniformSurveillance(rooms)
    fixed_agent = FixedSurveillance(rooms, fixed_room=4)
    trained_agent = SurveillanceAgent(rooms, temperature=1.0)

    training_rewards = train_agent(
        museum,
        thief,
        trained_agent,
        episodes=3000,
        batch_size=20,
        learning_rate=0.01,
    )

    agents = {
        "Uniform": uniform_agent,
        "Fixed (room 4)": fixed_agent,
        "Trained Softmax": trained_agent,
    }

    results = {}

    for name, agent in agents.items():
        print(f"\nEvaluating: {name}")

        results[name] = evaluate_agent(
            museum,
            thief,
            agent,
            episodes=500,
        )

    return training_rewards, trained_agent, results
    
    
# 2. Museum topology
def run_topology_experiment(museum, layout_name):

    print(f"\n===== {layout_name} =====")

    rooms = list(museum.graph.nodes)

    thief = Thief(museum, beta=1.0)

    trained_agent = SurveillanceAgent(
        rooms,
        temperature=1.0
    )

    train_agent(
        museum,
        thief,
        trained_agent,
        episodes=3000,
        learning_rate=0.01,
    )

    agents = {
        "Uniform": UniformSurveillance(rooms),
        "Fixed": FixedSurveillance(rooms, fixed_room=4),
        "Trained Softmax": trained_agent
    }

    layout_results = {}

    for name, agent in agents.items():

        layout_results[name] = evaluate_agent(
            museum,
            thief,
            agent,
            episodes=500
        )

    return layout_results

def create_walled_museum():
    museum = MuseumEnvironment(rows=3, cols=3)

    museum.add_wall(1, 4)
    museum.add_wall(4, 7)
    museum.add_wall(3, 4)

    return museum

def create_bottleneck_museum():
    museum = MuseumEnvironment(rows=3, cols=3)

    allowed_edges = {
        (0, 1),
        (1, 2),
        (1, 4),
        (3, 4),
        (4, 5),
        (4, 7),
        (6, 7),
        (7, 8)
    }

    for u, v in list(museum.graph.edges):
        if (u, v) not in allowed_edges and (v, u) not in allowed_edges:
            museum.add_wall(u, v)

    return museum


# 3. Temperature
def run_temperature_experiment(museum, temperatures):

    results = {}

    rooms = list(museum.graph.nodes)

    for tau in temperatures:

        print(f"\n===== Temperature: {tau} =====")

        thief = Thief(museum, beta=1.0)

        agent = SurveillanceAgent(
            rooms,
            temperature=tau
        )

        train_agent(
            museum,
            thief,
            agent,
            episodes=3000,
            learning_rate=0.01,
        )

        results[tau] = evaluate_agent(
            museum,
            thief,
            agent,
            episodes=500
        )

    return results

# 4. Thief prudence
def run_prudence_experiment(museum, prudence_values):

    results = {}

    rooms = list(museum.graph.nodes)

    for beta in prudence_values:

        print(f"\n===== Thief prudence: {beta} =====")

        thief = Thief(museum, beta=beta)

        agent = SurveillanceAgent(
            rooms,
            temperature=1.0
        )

        train_agent(
            museum,
            thief,
            agent,
            episodes=3000,
            learning_rate=0.01,
        )

        results[beta] = evaluate_agent(
            museum,
            thief,
            agent,
            episodes=500
        )

    return results