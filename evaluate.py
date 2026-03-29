import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from env import RateLimiterEnv
from agent import DQNAgent

MODEL_PATH = "models/dqn_rate_limiter.pth"
os.makedirs("plots", exist_ok=True)

ACTION_COLORS = {0: "green", 1: "gold", 2: "red"}
ACTION_LABELS = {0: "ALLOW", 1: "THROTTLE", 2: "BLOCK MOST"}

# ── Scenario traffic functions ─────────────────────────────────────────────────
SCENARIOS = {
    "Normal Traffic":      lambda s: 0.45 + 0.15 * np.sin(2 * np.pi * s / 200),
    "Sudden Spike":        lambda s: 0.3 if s < 100 else 0.95,
    "Sustained High Load": lambda s: 0.85 + np.random.normal(0, 0.02),
    "Low Traffic":         lambda s: np.random.uniform(0.1, 0.2),
}


def run_scenario(traffic_fn, agent=None, fixed_action=None):
    """Run 200 steps. agent=None means fixed_action baseline."""
    env = RateLimiterEnv()
    env.traffic_override = traffic_fn  # env uses this for BOTH state and dynamics
    state = env.reset()

    cpu_hist, act_hist, total_reward = [], [], 0.0

    for _ in range(200):
        action = agent.select_action(state, greedy=True) if agent else fixed_action
        state, reward, done = env.step(action)
        cpu_hist.append(state[1])
        act_hist.append(action)
        total_reward += reward

    cpu = np.array(cpu_hist)
    act = np.array(act_hist)
    return {
        "total_reward": total_reward,
        "avg_cpu": float(np.mean(cpu)),
        "crash_rate": float(np.mean(cpu > 0.9)) * 100,
        "over_throttle_rate": float(np.mean((act == 2) & (cpu < 0.5))) * 100,
        "cpu_hist": cpu, "act_hist": act,
    }


def plot_timeline(name, cpu, actions):
    fig, ax = plt.subplots(figsize=(12, 4))
    for i in range(len(cpu)):
        ax.axvspan(i, i + 1, alpha=0.15, color=ACTION_COLORS[actions[i]])
    ax.plot(cpu, color="black", linewidth=1.5, label="CPU Load")
    ax.axhline(0.9, color="red",    linestyle="--", linewidth=1, label="Crash (0.9)")
    ax.axhline(0.75, color="orange", linestyle="--", linewidth=1, label="High (0.75)")
    patches = [mpatches.Patch(color=c, alpha=0.4, label=ACTION_LABELS[a])
               for a, c in ACTION_COLORS.items()]
    ax.legend(handles=ax.get_legend_handles_labels()[0] + patches, fontsize=8)
    ax.set(xlabel="Step", ylabel="CPU Load", ylim=(0, 1.05),
           title=f"CPU Timeline — {name}")
    fig.tight_layout()
    path = "plots/cpu_timeline_" + name.lower().replace(" ", "_") + ".png"
    fig.savefig(path, dpi=150); plt.close(fig)
    print(f"  Saved {path}")


def plot_comparison(names, rl_res, bl_res):
    metrics = ["avg_cpu", "crash_rate", "over_throttle_rate"]
    labels  = ["Avg CPU Load", "CPU Crash Rate (%)", "Over-Throttle Rate (%)"]
    x, w = np.arange(len(names)), 0.35

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, m, lbl in zip(axes, metrics, labels):
        ax.bar(x - w/2, [rl_res[n][m] for n in names], w, label="RL Agent",       color="steelblue")
        ax.bar(x + w/2, [bl_res[n][m] for n in names], w, label="Fixed Baseline", color="tomato")
        ax.set_xticks(x); ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
        ax.set_title(lbl); ax.legend()
    fig.suptitle("RL Agent vs Fixed Baseline — All Scenarios", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig("plots/scenario_comparison.png", dpi=150); plt.close(fig)
    print("  Saved plots/scenario_comparison.png")


def evaluate():
    agent = DQNAgent()
    agent.load(MODEL_PATH)
    print(f"Loaded model from {MODEL_PATH}\n")

    rl_res, bl_res = {}, {}

    for name, traffic_fn in SCENARIOS.items():
        print(f"{'─'*52}\nScenario: {name}")
        rl = run_scenario(traffic_fn, agent=agent)
        bl = run_scenario(traffic_fn, fixed_action=1)
        rl_res[name], bl_res[name] = rl, bl

        print(f"  {'Metric':<26} {'RL Agent':>10} {'Baseline':>10}")
        for key, label in [("total_reward","Total Reward"),("avg_cpu","Avg CPU"),
                            ("crash_rate","Crash Rate (%)"),("over_throttle_rate","Over-Throttle (%)")]:
            print(f"  {label:<26} {rl[key]:>10.2f} {bl[key]:>10.2f}")
        plot_timeline(name, rl["cpu_hist"], rl["act_hist"])

    print(f"\n{'─'*52}\nGenerating comparison chart...")
    plot_comparison(list(SCENARIOS.keys()), rl_res, bl_res)
    print("Evaluation complete.")


if __name__ == "__main__":
    evaluate()
