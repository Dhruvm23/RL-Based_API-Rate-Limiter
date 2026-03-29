# RL-Based API Rate Limiter

## What This Project Is

Traditional API rate limiters use static rules — e.g., "block requests if traffic exceeds 1000 req/s." These rules are rigid: they block clients unnecessarily during low load and react too slowly to sudden spikes. This project replaces static rules with a **Deep Q-Network (DQN) agent** trained in a custom simulator. The agent continuously observes server CPU load, incoming request rate, and queue depth, and dynamically chooses a throttle policy to keep the server healthy while minimising unnecessary client blocking. It is implemented from scratch using PyTorch — no RL libraries used.

---

## State / Action / Reward

| Component | Details |
|-----------|---------|
| **State** | `request_rate` (0–1), `cpu_load` (0–1), `queue_depth` (0–1) |
| **Actions** | `0` = Allow All, `1` = Throttle 50%, `2` = Block Most (80%) |
| **Reward** | `+1.0` if CPU < 0.75 (healthy), `-0.5` if CPU > 0.75 (high load), `-2.0` if CPU > 0.9 (crash risk), `-1.0` extra if action=BLOCK MOST but CPU < 0.5 (over-throttling) |

---

## Project Structure

```
rl_rate_limiter/
├── env.py          # Custom simulator (RateLimiterEnv)
├── agent.py        # DQN agent, QNetwork, ReplayBuffer
├── train.py        # Training loop, MLflow logging, plots
├── evaluate.py     # 4-scenario evaluation vs fixed baseline
├── requirements.txt
└── README.md
```

---

## Setup

```bash
pip install -r requirements.txt
```

---

## How to Train

```bash
python train.py
```

Trains the DQN agent for 500 episodes. Prints progress every 50 episodes. Saves:
- Model weights → `models/dqn_rate_limiter.pth`
- Training plots → `plots/reward_curve.png`, `plots/cpu_load_training.png`
- MLflow experiment logs (view with `mlflow ui`)

---

## How to Evaluate

```bash
python evaluate.py
```

Loads the trained model and runs it through 4 test scenarios, comparing against a fixed baseline (always throttle 50%). Prints a metrics table for each scenario and saves plots to `plots/`.

---

## Results

**Training plots** (`plots/`):
- `reward_curve.png` — Shows episode reward over 500 episodes with a rolling 50-episode average. A rising curve confirms the agent is learning to keep the server healthy.
- `cpu_load_training.png` — Shows average CPU load per episode. A declining trend confirms the agent is learning to prevent overload.

**Evaluation plots** (`plots/`):
- `scenario_comparison.png` — Grouped bar chart comparing RL agent vs fixed baseline across all 4 scenarios on 3 KPIs: avg CPU load, crash rate, over-throttle rate.
- `cpu_timeline_<scenario>.png` — Per-scenario step-by-step CPU load with agent actions colour-coded (green = Allow, yellow = Throttle, red = Block Most).

---

## Evaluation Harness

The agent is stress-tested across 4 distinct traffic scenarios, each 200 steps long. Both the RL agent and a fixed baseline (always THROTTLE 50%) face identical traffic for a fair comparison.

| Scenario | Traffic Pattern | What It Tests |
|----------|----------------|---------------|
| **Normal Traffic** | Gentle sine wave (0.3–0.6) | Agent allows traffic freely at moderate load |
| **Sudden Spike** | Low (0.3) for 100 steps → High (0.95) after | Agent reacts quickly to spikes |
| **Sustained High Load** | Constant 0.85 + noise | Agent holds throttle consistently under pressure |
| **Low Traffic** | Uniform 0.1–0.2 | Agent does NOT over-throttle when server is healthy |

**KPIs measured per scenario:**
- Total reward
- CPU crash rate (% of steps where CPU > 0.9)
- Over-throttle rate (% of steps where action = BLOCK MOST and CPU < 0.5)
- Average CPU load
