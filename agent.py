import numpy as np
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    """Simple 2-layer MLP that maps state -> Q-values for each action."""

    def __init__(self, state_dim=3, action_dim=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Stores past transitions and samples random mini-batches for training."""

    def __init__(self, capacity=10_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.FloatTensor(np.array(states)),
            torch.LongTensor(actions),
            torch.FloatTensor(rewards),
            torch.FloatTensor(np.array(next_states)),
            torch.FloatTensor(dones),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """
    Deep Q-Network agent.
    Uses two networks (online + target) and experience replay for stable training.
    """

    # Hyperparameters
    GAMMA = 0.99
    LR = 1e-3
    EPSILON_START = 1.0
    EPSILON_END = 0.05
    EPSILON_DECAY = 0.995
    BATCH_SIZE = 64
    MIN_REPLAY_SIZE = 500
    TARGET_UPDATE_FREQ = 10  # episodes

    def __init__(self, state_dim=3, action_dim=3):
        self.action_dim = action_dim
        self.epsilon = self.EPSILON_START
        self.episode_count = 0

        self.online_net = QNetwork(state_dim, action_dim)
        self.target_net = QNetwork(state_dim, action_dim)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()  # target net is never trained directly

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=self.LR)
        self.loss_fn = nn.MSELoss()
        self.replay_buffer = ReplayBuffer()

    def select_action(self, state, greedy=False):
        """Epsilon-greedy action selection. Set greedy=True for evaluation."""
        if not greedy and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.online_net(state_t)
            return int(q_values.argmax().item())

    def store(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        """Sample a batch and perform one gradient update."""
        if len(self.replay_buffer) < self.MIN_REPLAY_SIZE:
            return

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.BATCH_SIZE)

        # Q-values for actions actually taken
        current_q = self.online_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target: r + gamma * max_a Q_target(s') for non-terminal steps
        with torch.no_grad():
            max_next_q = self.target_net(next_states).max(1)[0]
            target_q = rewards + self.GAMMA * max_next_q * (1 - dones)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def end_episode(self):
        """Called at end of each episode: decay epsilon, maybe update target net."""
        self.episode_count += 1
        self.epsilon = max(self.EPSILON_END, self.epsilon * self.EPSILON_DECAY)

        # Hard copy online -> target every N episodes
        if self.episode_count % self.TARGET_UPDATE_FREQ == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

    def save(self, path):
        torch.save(self.online_net.state_dict(), path)

    def load(self, path):
        self.online_net.load_state_dict(torch.load(path, map_location="cpu"))
        self.online_net.eval()
