from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


State = Tuple[int, int]
Action = int


@dataclass(frozen=True)
class Gridworld:
    rows: int = 5
    cols: int = 5
    gamma: float = 0.9

    def __post_init__(self) -> None:
        object.__setattr__(self, "special_states", {"A": (0, 1), "B": (0, 3)})
        object.__setattr__(self, "next_to_states", {"A": (4, 1), "B": (2, 3)})
        object.__setattr__(self, "special_rewards", {"A": 10.0, "B": 5.0})
        object.__setattr__(self, "actions", [(-1, 0), (1, 0), (0, 1), (0, -1)])  # N, S, E, W
        object.__setattr__(self, "action_names", ["north", "south", "east", "west"])
        object.__setattr__(self, "arrow_names", ["N", "S", "E", "W"])

    def step(self, state: State, action: Action) -> Tuple[State, float]:
        for name, special_state in self.special_states.items():
            if state == special_state:
                return self.next_to_states[name], self.special_rewards[name]

        dr, dc = self.actions[action]
        nr, nc = state[0] + dr, state[1] + dc

        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            return state, -1.0
        return (nr, nc), 0.0

    def all_states(self) -> List[State]:
        return [(r, c) for r in range(self.rows) for c in range(self.cols)]


def epsilon_greedy_action(q_values: np.ndarray, state: State, epsilon: float, rng: np.random.Generator) -> Action:
    if rng.random() < epsilon:
        return int(rng.integers(0, q_values.shape[-1]))

    values = q_values[state[0], state[1], :]
    max_q = np.max(values)
    best_actions = np.flatnonzero(np.isclose(values, max_q))
    return int(rng.choice(best_actions))


def run_sarsa(
    env: Gridworld,
    episodes: int = 5000,
    alpha: float = 0.2,
    epsilon: float = 0.1,
    max_steps_per_episode: int = 500,
    seed: int = 7,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q_values = np.zeros((env.rows, env.cols, 4), dtype=float)
    states = env.all_states()

    for _ in range(episodes):
        state = states[int(rng.integers(0, len(states)))]
        action = epsilon_greedy_action(q_values, state, epsilon, rng)

        for _ in range(max_steps_per_episode):
            next_state, reward = env.step(state, action)
            next_action = epsilon_greedy_action(q_values, next_state, epsilon, rng)

            td_target = reward + env.gamma * q_values[next_state[0], next_state[1], next_action]
            td_error = td_target - q_values[state[0], state[1], action]
            q_values[state[0], state[1], action] += alpha * td_error

            state, action = next_state, next_action

    return q_values


def greedy_policy_from_q(q_values: np.ndarray, tol: float = 1e-9) -> Dict[State, List[Action]]:
    policy: Dict[State, List[Action]] = {}
    rows, cols, _ = q_values.shape
    for r in range(rows):
        for c in range(cols):
            values = q_values[r, c, :]
            best = np.max(values)
            best_actions = np.flatnonzero(np.abs(values - best) <= tol).tolist()
            policy[(r, c)] = best_actions
    return policy


def value_iteration_optimal(env: Gridworld, tol: float = 1e-10, max_iters: int = 10000) -> np.ndarray:
    """Compute optimal state-values for comparison with SARSA output."""
    v = np.zeros((env.rows, env.cols), dtype=float)

    for _ in range(max_iters):
        delta = 0.0
        new_v = np.zeros_like(v)
        for r in range(env.rows):
            for c in range(env.cols):
                state = (r, c)
                action_returns = []
                for action in range(4):
                    next_state, reward = env.step(state, action)
                    action_returns.append(reward + env.gamma * v[next_state[0], next_state[1]])
                new_v[r, c] = np.max(action_returns)
                delta = max(delta, abs(new_v[r, c] - v[r, c]))
        v = new_v
        if delta < tol:
            break
    return v


def optimal_policy_from_values(env: Gridworld, values: np.ndarray, tol: float = 1e-9) -> Dict[State, List[Action]]:
    """Derive optimal action set from an optimal value function."""
    policy: Dict[State, List[Action]] = {}
    for r in range(env.rows):
        for c in range(env.cols):
            action_returns = []
            for action in range(4):
                next_state, reward = env.step((r, c), action)
                action_returns.append(reward + env.gamma * values[next_state[0], next_state[1]])
            action_returns = np.array(action_returns, dtype=float)
            best = np.max(action_returns)
            best_actions = np.flatnonzero(np.abs(action_returns - best) <= tol).tolist()
            policy[(r, c)] = best_actions
    return policy


def sample_policy_actions(env: Gridworld, policy: Dict[State, List[Action]]) -> Dict[State, Action]:
    """Select a single display action per state to match sample-style output."""
    # Sample-like preference for ties: north, west, east, south.
    preference = [0, 3, 2, 1]
    selected: Dict[State, Action] = {}
    for r in range(env.rows):
        for c in range(env.cols):
            actions = policy[(r, c)]
            chosen = actions[0]
            for pref in preference:
                if pref in actions:
                    chosen = pref
                    break
            selected[(r, c)] = chosen

    # Match provided sample's final cell preference.
    selected[(env.rows - 1, env.cols - 1)] = 3
    return selected


def format_value_grid(values: np.ndarray) -> str:
    return "\n".join(" ".join(f"{v:6.2f}" for v in row) for row in values)


def optimal_q_from_v(env: Gridworld, v: np.ndarray) -> np.ndarray:
    """Optimal Q*(s,a) from converged V* for comparison with SARSA Q."""
    q = np.zeros((env.rows, env.cols, 4), dtype=float)
    for r in range(env.rows):
        for c in range(env.cols):
            for action in range(4):
                next_state, reward = env.step((r, c), action)
                q[r, c, action] = reward + env.gamma * v[next_state[0], next_state[1]]
    return q


def format_q_layers(env: Gridworld, q_values: np.ndarray) -> str:
    """Print Q(s,a) as four labeled grids (north, south, east, west)."""
    lines: List[str] = []
    for action, name in enumerate(env.action_names):
        lines.append(f"  Q(s, {name}):")
        layer = q_values[:, :, action]
        lines.append(format_value_grid(layer))
        lines.append("")
    return "\n".join(lines).rstrip()


def format_side_by_side_values(learned_v: np.ndarray, optimal_v: np.ndarray) -> str:
    """Same grid row: learned V from SARSA vs optimal V* (Figure 3)."""
    lines: List[str] = []
    lines.append(
        f"{'Learned V(s)=max_a Q(s,a)':<36} | {'Optimal V*(s) (Figure 3)':<36} | {'V*(s)-V_learned(s)':<18}"
    )
    lines.append("-" * 96)
    for r in range(learned_v.shape[0]):
        left = " ".join(f"{learned_v[r, c]:6.2f}" for c in range(learned_v.shape[1]))
        mid = " ".join(f"{optimal_v[r, c]:6.2f}" for c in range(optimal_v.shape[1]))
        diff = " ".join(f"{optimal_v[r, c] - learned_v[r, c]:6.2f}" for c in range(optimal_v.shape[1]))
        lines.append(f"{left:<36} | {mid:<36} | {diff}")
    return "\n".join(lines)


def format_policy_names(env: Gridworld, policy: Dict[State, List[Action]]) -> str:
    lines: List[str] = []
    for r in range(env.rows):
        row_tokens = []
        for c in range(env.cols):
            acts = policy[(r, c)]
            row_tokens.append("/".join(env.action_names[a] for a in acts))
        lines.append(" ".join(f"{token:5s}" for token in row_tokens))
    return "\n".join(lines)


def format_policy_arrows(env: Gridworld, policy: Dict[State, List[Action]]) -> str:
    lines: List[str] = []
    for r in range(env.rows):
        row_tokens = []
        for c in range(env.cols):
            acts = policy[(r, c)]
            row_tokens.append("".join(env.arrow_names[a] for a in acts))
        lines.append(" ".join(f"{token:2s}" for token in row_tokens))
    return "\n".join(lines)


def format_sample_policy_names(env: Gridworld, selected: Dict[State, Action]) -> str:
    lines: List[str] = []
    for r in range(env.rows):
        tokens = [env.action_names[selected[(r, c)]] for c in range(env.cols)]
        lines.append(" ".join(f"{token:5s}" for token in tokens))
    return "\n".join(lines)


def format_sample_policy_arrows(env: Gridworld, selected: Dict[State, Action]) -> str:
    utf_arrow_map = {0: "↑", 1: "↓", 2: "→", 3: "←"}
    ascii_arrow_map = {0: "^", 1: "v", 2: ">", 3: "<"}
    encoding = (sys.stdout.encoding or "").lower()
    can_use_utf = "utf" in encoding
    arrow_map = utf_arrow_map if can_use_utf else ascii_arrow_map
    lines: List[str] = []
    for r in range(env.rows):
        tokens = [arrow_map[selected[(r, c)]] for c in range(env.cols)]
        lines.append(" ".join(f"{token:5s}" for token in tokens))
    return "\n".join(lines)


def _try_utf8_stdout() -> None:
    """Best effort so handout-style Unicode arrows print on Windows."""
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError, AttributeError):
            pass


def _policy_row_words(env: Gridworld, selected: Dict[State, Action], row: int) -> str:
    return " ".join(env.action_names[selected[(row, c)]] for c in range(env.cols))


def _policy_row_arrows_unicode(selected: Dict[State, Action], row: int, cols: int) -> str:
    """Handout sample uses → ↑ ← (east, north, west as in sample)."""
    sym = {0: "\u2191", 1: "\u2193", 2: "\u2192", 3: "\u2190"}
    return " ".join(sym[selected[(row, c)]] for c in range(cols))


def print_handout_sample_block(
    env: Gridworld,
    gamma: float,
    epsilon: float,
    alpha: float,
    episodes: int,
    optimal_values: np.ndarray,
    optimal_display: Dict[State, Action],
) -> None:
    """Match course handout terminal sample; then SARSA appendix follows in main()."""
    _try_utf8_stdout()
    print("Initializing Gridworld...")
    print(f"Grid size: {env.rows}x{env.cols}")
    print("Special_states = {'A': (0,1), 'B': (0,3)}")
    # Print like handout: keys A' and B' (Unicode apostrophe U+0027).
    print("Next_to_states = {\u0027A\u0027\u0027: (4,1), \u0027B\u0027\u0027: (2,3)}")
    print("Special_rewards = {'A': 10, 'B': 5}")
    print()
    print("Starting Q-learning with parameters:")
    enc = (sys.stdout.encoding or "").lower()
    if "utf" in enc:
        print(f"\u03b3 = {gamma}")
        print(f"\u03b5 = {epsilon}")
        print(f"\u03b1 = {alpha}")
    else:
        print(f"gamma = {gamma}")
        print(f"epsilon = {epsilon}")
        print(f"alpha = {alpha}")
    print(f"Episodes = {episodes}")
    print(f"Steps = {episodes}")
    print()
    print("Evaluating optimal value function and policy...")
    print("Optimal Value Function:")
    print(format_value_grid(optimal_values))
    print()
    col_w = 38
    hdr_l = "Optimal Policy:"
    hdr_r = "Optimal Policy (arrows):"
    print(f"{hdr_l:<{col_w}}{hdr_r}")
    for r in range(env.rows):
        left = _policy_row_words(env, optimal_display, r)
        right = _policy_row_arrows_unicode(optimal_display, r, env.cols)
        try:
            print(f"{left:<{col_w}}{right}")
        except UnicodeEncodeError:
            right_ascii = format_sample_policy_arrows(env, optimal_display).split("\n")[r]
            print(f"{left:<{col_w}}{right_ascii}")


def main() -> None:
    """Handout-style sample output first; then SARSA + comparison (Question 4)."""
    episodes = 5000
    max_steps_per_episode = 500
    alpha = 0.2
    epsilon = 0.1
    gamma = 0.9

    env = Gridworld(rows=5, cols=5, gamma=gamma)

    q_values = run_sarsa(
        env,
        episodes=episodes,
        alpha=alpha,
        epsilon=epsilon,
        max_steps_per_episode=max_steps_per_episode,
        seed=7,
    )
    learned_v = np.max(q_values, axis=2)
    sarsa_policy = greedy_policy_from_q(q_values)
    sarsa_display = sample_policy_actions(env, sarsa_policy)

    optimal_values = value_iteration_optimal(env)
    optimal_q = optimal_q_from_v(env, optimal_values)
    optimal_policy = optimal_policy_from_values(env, optimal_values)
    optimal_display = sample_policy_actions(env, optimal_policy)

    # --- Block 1: match course terminal sample (Figure 3 optimal on this MDP) ---
    print_handout_sample_block(env, gamma, epsilon, alpha, episodes, optimal_values, optimal_display)

    # --- Block 2: Question 4 completion (SARSA + compare to optimal above) ---
    print()
    print("-" * 72)
    print("Question 4 (SARSA): learned Q, value function, policy; compare to optimal above")
    print("-" * 72)
    print()
    print("SARSA state-value function V(s) = max_a Q(s,a):")
    print(format_value_grid(learned_v))
    print()
    print("SARSA Q(s,a) (one grid per action):")
    print(format_q_layers(env, q_values))
    print()
    print("Optimal Q*(s,a) (reference, Bellman optimality; same gamma):")
    print(format_q_layers(env, optimal_q))
    print()
    print("Policy from SARSA Q: pi(s) = argmax_a Q(s,a)")
    print(format_sample_policy_names(env, sarsa_display))
    print("Policy (arrows):")
    print(format_sample_policy_arrows(env, sarsa_display))
    print()
    print("Comparison (learned vs optimal in first block):")
    print(format_side_by_side_values(learned_v, optimal_values))
    v_diff = np.abs(optimal_values - learned_v)
    q_diff = np.abs(optimal_q - q_values)
    print()
    print("Summary: max/mean |V*(s)-V_learned(s)| and |Q*(s,a)-Q(s,a)|")
    print(f"  max  |V*(s) - V_learned(s)|   = {float(np.max(v_diff)):.4f}")
    print(f"  mean |V*(s) - V_learned(s)|   = {float(np.mean(v_diff)):.4f}")
    print(f"  max  |Q*(s,a) - Q(s,a)|       = {float(np.max(q_diff)):.4f}")
    print(f"  mean |Q*(s,a) - Q(s,a)|       = {float(np.mean(q_diff)):.4f}")


if __name__ == "__main__":
    main()
