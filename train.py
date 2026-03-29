import os
import numpy as np
import matplotlib.pyplot as plt
import mlflow

from env import RateLimiterEnv
from agent import DQNAgent

# ── Config ────────────────────────────────────────────────────────────────────
EPISODES = 500
PRINT_EVERY = 50
MODEL_PATH = "models/dqn_rate_limiter.pth"
os.makedirs("models", exist_ok=True)
os.makedirs("plots", exist_ok=True)


def train():
    env = RateLimiterEnv()
    agent = DQNAgent()

    # Tracking metrics
    all_rewards = []
    all_cpu = []

    mlflow.set_experiment("rl_rate_limiter")
    with mlflow.start_run():

        # Log hyperparameters once
        mlflow.log_params({
            "gamma": DQNAgent.GAMMA,
            "lr": DQNAgent.LR,
            "epsilon_start": DQNAgent.EPSILON_START,
            "epsilon_decay": DQNAgent.EPSILON_DECAY,
        })

        for episode in range(1, EPISODES + 1):
            state = env.reset()
            total_reward = 0.0
            cpu_loads = []
            sla_breaches = 0       # steps where cpu > 0.9
            over_throttles = 0     # steps where action==2 but cpu < 0.5

            done = False
            while not done:
                action = agent.select_action(state)
                next_state, reward, done = env.step(action)

                agent.store(state, action, reward, next_state, float(done))
                agent.train_step()

                # Metrics
                cpu = next_state[1]
                cpu_loads.append(cpu)
                total_reward += reward
                if cpu > 0.9:
                    sla_breaches += 1
                if action == 2 and cpu < 0.5:
                    over_throttles += 1

                state = next_state

            agent.end_episode()

            avg_cpu = float(np.mean(cpu_loads))
            all_rewards.append(total_reward)
            all_cpu.append(avg_cpu)

            # Log per-episode metrics to MLflow
            mlflow.log_metrics({
                "reward": total_reward,
                "avg_cpu_load": avg_cpu,
                "epsilon": agent.epsilon,
                "sla_breaches": sla_breaches,
                "over_throttles": over_throttles,
            }, step=episode)

            if episode % PRINT_EVERY == 0:
                avg_rew = np.mean(all_rewards[-50:])
                print(f"Episode {episode:4d} | Avg Reward (last 50): {avg_rew:7.2f} | Epsilon: {agent.epsilon:.3f}")

        # Save model
        agent.save(MODEL_PATH)
        mlflow.log_artifact(MODEL_PATH)
        print(f"\nModel saved to {MODEL_PATH}")

    _plot_results(all_rewards, all_cpu)


def _plot_results(all_rewards, all_cpu):
    episodes = range(1, len(all_rewards) + 1)

    # ── Plot 1: Reward curve ──────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(episodes, all_rewards, alpha=0.3, color="steelblue", label="Episode Reward")

    # Rolling 50-episode average
    rolling = [
        np.mean(all_rewards[max(0, i - 49): i + 1])
        for i in range(len(all_rewards))
    ]
    ax.plot(episodes, rolling, color="steelblue", linewidth=2, label="Rolling Avg (50 eps)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total Reward")
    ax.set_title("Training Reward Curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig("plots/reward_curve.png", dpi=150)
    plt.close(fig)

    # ── Plot 2: CPU load per episode ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(episodes, all_cpu, color="tomato", linewidth=1.2)
    ax.axhline(0.9, color="red", linestyle="--", linewidth=1, label="Crash threshold (0.9)")
    ax.axhline(0.75, color="orange", linestyle="--", linewidth=1, label="High load (0.75)")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Avg CPU Load")
    ax.set_title("Average CPU Load per Training Episode")
    ax.legend()
    fig.tight_layout()
    fig.savefig("plots/cpu_load_training.png", dpi=150)
    plt.close(fig)

    print("Plots saved to plots/")


if __name__ == "__main__":
    train()
