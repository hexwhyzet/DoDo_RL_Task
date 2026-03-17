import random
import subprocess
from collections import deque

import gymnasium
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


# --- Neural Network ---
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc1 = nn.Linear(state_dim, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, action_dim)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


# --- DQN Agent ---
class DQNAgent:
    def __init__(self, state_dim, action_dim):
        self.state_dim = state_dim
        self.action_dim = action_dim

        # Detect device: use GPU if available, otherwise fall back to CPU
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        self.model = DQN(state_dim, action_dim).to(self.device)
        self.target_model = DQN(state_dim, action_dim).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.0005)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=500, gamma=0.5)
        self.criterion = nn.MSELoss()

        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9995

        self.memory = deque(maxlen=100000)  # Replay buffer
        self.batch_size = 256

        self.gamma = 0.999

        self.update_target_model()

    def update_target_model(self):
        self.target_model.load_state_dict(self.model.state_dict())

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def act(self, state):
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.action_dim)
        state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            q_values = self.model(state)
        return torch.argmax(q_values).item()

    def replay(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Compute current Q values
        curr_q = self.model(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q values
        next_q = self.target_model(next_states).max(1)[0]
        expected_q = rewards + (1 - dones) * self.gamma * next_q

        loss = self.criterion(curr_q, expected_q.detach())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Epsilon decay
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay


def norm(x, sigma, m=0):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-(x - m) ^ 2 / (2 * sigma ^ 2))


SAFE_AREA = 0.3


# --- TODO: Custom Reward Function ---
def calculate_custom_reward(state, next_state, action, original_reward, done):
    """
    Design your own reward function here!

    Args:
        state (np.array): The current state vector [cart_pos, cart_vel, pole_angle, pole_vel]
        action (int): The action taken (0: Left, 1: Right)
        original_reward (float): The default reward from Gym (+1 for every step alive)
        done (bool): Whether the episode has ended (pole fell or out of bounds)

    Returns:
        float: The modified reward value

    Hints:
        - state[0]: Cart Position (Range: -4.8 to 4.8, termination at ±2.4)
        - state[1]: Cart Velocity
        - state[2]: Pole Angle (Range: ±0.418 rad, termination at ±0.2095 rad)
        - state[3]: Pole Angular Velocity

    Goals:
        1. Keep the pole upright (implied by survival).
        2. Keep the cart close to the center (state[0] close to 0).
        3. Make the movement smooth (minimize large velocities if possible).

    Challenge:
        - Try to penalize the agent if it moves too far from the center.
        - Try to penalize high angular velocity to make it stable.
    """

    # --- YOUR CODE HERE ---

    cart_pos = next_state[0]
    cart_vel = next_state[1]
    pole_angle = next_state[2]
    pole_vel = next_state[3]

    prev_cart_pos = state[0]
    prev_cart_vel = state[1]
    prev_pole_angle = state[2]
    prev_pole_vel = state[3]

    # Example Structure (Dummy components):
    # 1. Survival Reward (Keep it alive)
    r_survival = original_reward

    # 2. Position Reward (Dummy placeholder - currently does nothing)
    # Hint: Maybe 1.0 - abs(state[0]) / 2.4 ?
    cart_pos_norm = abs(cart_pos / 2.4)

    # SAFE_ZONE = 0.1
    # if cart_pos_norm > SAFE_ZONE:
    #     r_position = -np.exp(cart_pos_norm * 5)
    # else:
    #     # r_position = 1.0 - cart_pos_norm ** 0.2 - np.sign(cart_vel * cart_pos)
    #     r_position = 1.0 - cart_pos_norm ** 0.2

    # r_position = 1.0 - cart_pos_norm ** 0.2 - np.sign(cart_vel * cart_pos)
    r_position = - cart_pos_norm ** 0.1
    # r_progress_center = abs(state[0]) - abs(next_state[0])
    r_angle = - abs(pole_angle / 2.095) ** 0.5

    # 3. Stability Reward
    r_stability = - abs(pole_vel / 2.0) ** 0.5

    # Combine them with weights (Tune these weights!)
    w1 = 1.0
    w2_0 = 0.5
    w2_1 = 1.0
    w2_2 = 0.1
    w3 = 0.3

    modified_reward = w1 * r_survival + w2_1 * r_position + w2_2 * r_angle + w3 * r_stability

    # Default is just survival (Agent learns basics but wobbles)
    # Change this to 0.0 if you want to force yourself to write code immediately!
    # modified_reward = 0.0

    return modified_reward
    # ----------------------


# --- Main Training Loop ---

env = gymnasium.make('CartPole-v1')
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = DQNAgent(state_dim, action_dim)

episodes = 10000
rewards_per_episode = []

print("Starting training... (Press Ctrl+C to stop early and save results)")

perfect_reached = False
best_avg_reward = -np.inf

try:
    for episode in range(episodes):
        state, _ = env.reset()
        if episode > 200:
            scale = min((episode - 200) / 200.0, 1.0)
            env.unwrapped.state = np.array([
                np.random.uniform(-0.5 * scale, 0.5 * scale),  # cart_pos
                np.random.uniform(-0.2 * scale, 0.2 * scale),  # cart_vel
                np.random.uniform(-0.1 * scale, 0.1 * scale),  # pole_angle
                np.random.uniform(-0.5 * scale, 0.5 * scale),  # pole_vel
            ], dtype=np.float32)
            state = np.array(env.unwrapped.state)
        done = False
        total_reward = 0
        total_modified_reward = 0

        step = 0
        while not done:
            step += 1
            action = agent.act(state)
            next_state, reward, terminated, truncated, info = env.step(action)

            # Determine if episode is done
            done = terminated or truncated

            if perfect_reached and np.random.rand() < 0.02:
                push = np.random.uniform(-1.5, 1.5)
                env.unwrapped.state[3] += push
                next_state = np.array(env.unwrapped.state, dtype=np.float32)

            if step > 490:
                perfect_reached = True

            # Calculate custom reward
            modified_reward = calculate_custom_reward(state, next_state, action, reward, done)

            agent.remember(state, action, modified_reward, next_state, done)
            agent.replay()

            state = next_state
            total_reward += reward  # We track the ORIGINAL reward to see how long it survives
            total_modified_reward += modified_reward

        rewards_per_episode.append(total_reward)

        agent.scheduler.step()

        # Save best model based on average reward over last 100 episodes
        if len(rewards_per_episode) >= 100:
            avg_reward = np.mean(rewards_per_episode[-100:])
            if avg_reward > best_avg_reward:
                best_avg_reward = avg_reward
                torch.save(agent.model.state_dict(), "student_model_best.pth")

        # Every 100 episodes: save checkpoint and run evaluation
        if (episode + 1) % 100 == 0:
            checkpoint_path = f"checkpoints/model_ep{episode + 1}.pth"
            import os; os.makedirs("checkpoints", exist_ok=True)
            torch.save(agent.model.state_dict(), checkpoint_path)
            print(f"\n--- Checkpoint saved: {checkpoint_path} ---")
            subprocess.run(["python", "-c", f"from evaluate_performance import evaluate; evaluate(model_path='{checkpoint_path}')"], check=False)
            subprocess.run(["python", "-c", f"from evaluate_challenge import run_challenge; run_challenge(model_path='{checkpoint_path}')"], check=False)

        # Update target network every 10 episodes
        if (episode + 1) % 10 == 0:
            agent.update_target_model()

        if (episode + 1) % 10 == 0:
            print(
                f"Episode {episode + 1:4d} | "
                f"Original Reward: {total_reward:6.2f} | "
                f"Modified Reward: {total_modified_reward:6.2f} | "
                f"Steps: {step:4d} | "
                f"Epsilon: {agent.epsilon:6.4f} | "
                f"Best Avg: {best_avg_reward:6.2f}"
            )
except KeyboardInterrupt:
    print(f"\nTraining interrupted after {len(rewards_per_episode)} episodes.")
finally:
    env.close()

    # Save the model
    torch.save(agent.model.state_dict(), "student_model.pth")
    print("Model saved as 'student_model.pth'!")

    # --- Plotting ---
    if rewards_per_episode:
        plt.figure(figsize=(10, 6))
        plt.plot(rewards_per_episode)
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title('My DQN Training Performance')
        plt.grid()
        plt.savefig('student_training_curve.png')
        print("Training curve saved as 'student_training_curve.png'.")
