import numpy as np


class RateLimiterEnv:
    """
    Custom simulator for an API Rate Limiter environment.
    The agent observes server state and chooses a throttle policy.
    Set traffic_override = callable(step) -> float for controlled eval scenarios.
    """

    THROTTLE_FRACTIONS = {0: 0.0, 1: 0.5, 2: 0.8}  # action -> fraction blocked
    MAX_STEPS = 200

    def __init__(self):
        self.state_dim = 3
        self.action_dim = 3
        self.traffic_override = None  # set this in evaluate.py per scenario
        self.reset()

    def reset(self):
        self.step_count = 0
        self.cpu_load = np.random.uniform(0.1, 0.4)
        self.queue_depth = np.random.uniform(0.0, 0.2)
        self.traffic_phase = np.random.uniform(0, 2 * np.pi)
        return self._get_state()

    def _get_traffic(self):
        # Use scenario override if set, otherwise sine wave + noise
        if self.traffic_override is not None:
            return float(np.clip(self.traffic_override(self.step_count), 0.0, 1.0))
        t = self.step_count / self.MAX_STEPS
        sine = 0.5 + 0.4 * np.sin(2 * np.pi * t * 3 + self.traffic_phase)
        return float(np.clip(sine + np.random.normal(0, 0.05), 0.0, 1.0))

    def _get_state(self):
        # Same _get_traffic() call used for state AND dynamics — always consistent
        return np.array([self._get_traffic(), self.cpu_load, self.queue_depth], dtype=np.float32)

    def step(self, action):
        assert action in (0, 1, 2), "Invalid action"

        throttle_fraction = self.THROTTLE_FRACTIONS[action]
        request_rate = self._get_traffic()

        effective_requests = request_rate * (1 - throttle_fraction)

        # CPU has inertia — changes gradually
        noise = np.random.normal(0, 0.02)
        self.cpu_load = float(np.clip(
            self.cpu_load * 0.7 + effective_requests * 0.5 + noise, 0.0, 1.0
        ))

        # Queue depth grows with load, drains over time
        q_noise = np.random.normal(0, 0.01)
        self.queue_depth = float(np.clip(
            self.queue_depth + effective_requests * 0.3 - 0.2 + q_noise, 0.0, 1.0
        ))

        reward = self._compute_reward(action)

        self.step_count += 1
        done = self.step_count >= self.MAX_STEPS

        return self._get_state(), reward, done

    def _compute_reward(self, action):
        reward = 0.0
        if self.cpu_load > 0.9:
            reward -= 2.0   # severe: crash risk
        elif self.cpu_load > 0.75:
            reward -= 0.5   # mild: high load warning
        else:
            reward += 1.0   # good: server healthy

        # Penalize blocking everything when server is fine
        if action == 2 and self.cpu_load < 0.5:
            reward -= 1.0

        return reward
