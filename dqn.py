"""
DQN with an experience replay buffer

required: neural-network Q-function (function approximation) and a replay buffer
optional: --double (Double DQN) and --curriculum (easier LunarLander gravity first)

example usage:
python 3 dqn.py --env CartPole-v1 --episodes 300 --seed 0 --out results/cartpole_test
python 3 dqn.py --env LunarLander-v3 --episodes 600 --seed 0 --out results/baseline_seed0
python 3 dqn.py --env LunarLander-v3 --episodes 600 --seed 0 --curriculum --out results/curriculum_seed0
"""

import argparse
import csv
import os
import random
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1) #lets several runs go in parallel without fighting over cores

#Curriculum: LunarLander gravity for each stage (last one is normal game)
GRAVITY_STAGES = [-4.0, -7.0, -10.0]

class ReplayBuffer:
    #Fixed-size buffer of past transitions; old ones overwritten when is full
    def __init__(self, capacity, obs_dim):
        self.capacity = capacity
        self.states = np.zeros ((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros (capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros ((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0
        
    def add(self, state, action, reward, next_state, done):
        i = self.pos
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.dones[i] = done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
        
    def sample(self, batch_size):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (torch.from_numpy(self.states[idx]),
                torch.from_numpy(self.actions[idx]),
                torch.from_numpy(self.rewards[idx]),
                torch.from_numpy(self.next_states[idx]),
                torch.from_numpy(self.dones[idx]))
    
    def __len__(self):
        return self.size
        
class QNetwork(nn.Module):
    #neural network that maps a state to one Q-value per action
    def __init__(self, obs_dim, n_actions, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )
        
    def forward(self, x):
        return self.net(x)
        
class DQNAgent:
    def __init__(self, obs_dim, n_actions, args):
        self.n_actions = n_actions
        self.gamma = args.gamma
        self.tau = args.tau
        self.batch_size = args.batch_size
        self.double = args.double
        self.online = QNetwork(obs_dim, n_actions, args.hidden)
        self.target = QNetwork(obs_dim, n_actions, args.hidden)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=args.lr)
        self.buffer = ReplayBuffer(args.buffer_size, obs_dim)
        
    def act(self, state, epsilon):
        #Epsilon-greedy action
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            q = self.online(torch.from_numpy(state).float().unsqueeze(0))
        return int(q.argmax(dim=1).item())
        
    def learn(self):
        #one gradient step on a random minibatch from the replay buffer
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        q = self.online(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.double:
                #double DQN: online net picks action, target net evaluates it
                best = self.online(s2).argmax(dim=1, keepdim=True)
                next_q = self.target(s2).gather(1, best).squeeze(1)
            else:
                next_q = self.target(s2).max(dim=1)[0]
            target = r + self.gamma * next_q * (1.0 - d)
        loss = F.mse_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        #soft update of target network
        for tp, op in zip(self.target.parameters(), self.online.parameters()):
            tp.data.copy_(self.tau * op.data + (1.0 - self.tau) * tp.data)
                
def stage_for(episode, args):
    #curriculum stage for a 0-based episode number (always 0 without a curriculum)
    if not args.curriculum:
        return 0
    n = len(GRAVITY_STAGES)
    return min(n - 1, int(n * episode / args.episodes))

def make_env(args, stage):
    if args.curriculum:
        return gym.make(args.env, gravity=GRAVITY_STAGES[stage])
    return gym.make(args.env)

def evaluate(agent, env_id, n_episodes, seed):
    #average return of greedy policy on normal (target) environment
    env = gym.make(env_id)
    returns = []
    for i in range(n_episodes):
        state, _ = env.reset(seed=seed + i)
        done = False
        total = 0.0
        while not done:
            action = agent.act(state, 0.0)
            state, reward, terminated, truncated, _ = env.step(action)
            total += reward
            done = terminated or truncated
        returns.append(total)
    env.close()
    return float(np.mean(returns))

def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    
    stage = stage_for(0, args)
    env = make_env(args, stage)
    obs_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n
    agent = DQNAgent(obs_dim, n_actions, args)
    
    train_file = open(args.out + "_train.csv", "w", newline="")
    eval_file = open(args.out + "_eval.csv", "w", newline="")
    train_writer = csv.writer(train_file)
    eval_writer = csv.writer(eval_file)
    train_writer.writerow(["episode", "return", "steps", "epsilon", "stage"])
    eval_writer.writerow(["episode", "eval_return"])
    
    epsilon = args.eps_start
    step_count = 0
    recent = deque(maxlen=100)
    start = time.time()
    
    for ep in range(1, args.episodes + 1):
        new_stage = stage_for(ep - 1, args)
        if new_stage != stage:
            env.close()
            stage = new_stage
            env = make_env(args, stage)
            print("--- curriculum: moving to stage %d (gravity %.1f) ---"
                    % (stage, GRAVITY_STAGES[stage]), flush=True)
            
        state, _ = env.reset(seed=args.seed + ep)
        done = False
        total = 0.0
        steps = 0
        
        while not done:
            action = agent.act(state, epsilon)
            next_state, reward, terminated, truncated, _ = env.step(action)
            #only a real terminal state stops bootstrapping, not a time-limit cutoff
            agent.buffer.add(state, action, reward, next_state, float(terminated))
            state = next_state
            total += reward
            steps += 1
            step_count += 1
            done = terminated or truncated
            if len(agent.buffer) >= args.warmup and step_count % args.update_every == 0:
                agent.learn()
        
        epsilon = max(args.eps_end, epsilon * args.eps_decay)
        recent.append(total)
        train_writer.writerow([ep, round(total, 2), steps, round(epsilon, 4), stage])
        train_file.flush()
        
        if ep % 10 == 0:
            print("episode %d | return %.1f | avg last 100: %.1f | epsilon %.3f | %.0f s"
                    % (ep, total, np.mean(recent), epsilon, time.time() - start), flush=True)
        
        if ep % args.eval_every == 0 or ep == args.episodes:
            score = evaluate(agent, args.env, args.eval_episodes, 100000)
            eval_writer.writerow([ep, round(score, 2)])
            eval_file.flush()
            print("   >>> evaluation after episode %d: %.1f (normal environment)"
                    % (ep, score), flush=True)
    
    env.close()
    train_file.close()
    eval_file.close()
    torch.save(agent.online.state_dict(), args.out + "_model.pt")
    print("done in %.0f s. results saved with prefix %s" % (time.time() - start, args.out))
    
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="LunarLander-v3")
    p.add_argument("--episodes", type=int, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default = "results/run")
    p.add_argument("--double", action="store_true", help="use Double DQN")
    p.add_argument("--curriculum", action="store_true", help="easier gravity first(LunarLander only)")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--buffer-size", type=int, default=100000)
    p.add_argument("--tau", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--update-every", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.01)
    p.add_argument("--eps-decay", type=float, default=0.995)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--eval-episodes", type=int, default=5)
    args = p.parse_args()
    train(args)
        
if __name__ == "__main__":
    main()