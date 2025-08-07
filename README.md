# DQN Agent for BNPL Credit Recommendation 🎯

This project implements a Deep Q-Network (DQN) in PyTorch to learn optimal BNPL credit offerings based on user profiles.

## 🤖 What It Does

- Simulates a BNPL environment for credit decision-making
- Uses reinforcement learning to learn when to offer credit
- Trains a DQN to map user features → best credit action

## 🔍 Components

### 1. Model
A feedforward neural network with 4 layers to estimate Q-values for each credit action.

### 2. Replay Buffer
Experience replay to improve sample efficiency and stability.

### 3. Custom Environment
Simulates BNPL logic using `SimpleBNPLEnv`:
- Returns reward based on whether credit was given and user paid.

### 4. Training
- DQN learns over 100 episodes
- Uses ε-greedy strategy for exploration
- Loss is computed with `MSELoss`
- Optimizer: `Adam`, LR=0.001

## ⚙️ Hyperparameters

| Parameter        | Value     |
|------------------|-----------|
| γ (discount)     | 0.99      |
| ε (start)        | 1.0       |
| ε (min)          | 0.01      |
| ε decay
