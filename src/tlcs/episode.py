from dataclasses import dataclass

from numpy.typing import NDArray
import traci  # ✅ IMPORTANT

from tlcs.agent import Agent
from tlcs.env import Environment, EnvStats


@dataclass
class Record:
    """Single time-step transition experienced during an episode."""

    state: NDArray
    action: int
    reward: float


def run_episode(env: Environment, agent: Agent, seed: int) -> tuple[list[Record], list[EnvStats]]:
    """Runs one episode and returns per-step records and environment statistics."""

    env.generate_routefile(seed=seed)

    previous_total_wait = 0.0
    history: list[Record] = []
    env_stats: list[EnvStats] = []

    env.activate()

    step_counter = 0  # optional (for safety/debug)

    while not env.is_over():
        state = env.get_state()
        action = agent.choose_action(state)

        action_stats = env.execute(action)
        env_stats.extend(action_stats)

        # ✅ NEW: Stop if no vehicles left
        if traci.simulation.getMinExpectedNumber() == 0:
            print("No more vehicles, ending simulation early")
            break

        current_total_wait = env.get_cumulated_waiting_time()
        reward = previous_total_wait - current_total_wait
        previous_total_wait = current_total_wait

        record = Record(state=state, action=action, reward=reward)
        history.append(record)

        step_counter += 1

    env.deactivate()

    return history, env_stats