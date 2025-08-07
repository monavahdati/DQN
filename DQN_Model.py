import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from google.colab import files, drive
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score, precision_recall_curve, roc_curve, auc
import shap
from tqdm import trange
# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ----------------------------
# SECTION 1: Data Preprocessing
# ----------------------------
drive.mount('/content/drive')
data = pd.read_csv('/content/drive/My Drive/Data/bnpl_credit_data_200.csv')

data.fillna(0, inplace=True)
data['Age Condition'] = np.where(data['Age'] < 18, 0, 1)
data['Credit_Condition'] = np.where(data['Credit Score'] > 519, 1, 0)

freq_cols = [f'Monthly Purchase Frequency {i}' for i in range(1, 7)]
amount_cols = [f'Monthly Purchase Amount {i}' for i in range(1, 7)]
data['Total_Purchase_Frequency'] = data[freq_cols].sum(axis=1)
data['Total_Purchase_Amount'] = data[amount_cols].sum(axis=1)
data['Repeat Usage'] = data['Repeat Usage'].map({'Yes': 1, 'No': 0})

def determine_credit(row):
    if row['Credit_Condition'] == 0:
        return 0, 0
    if row['Payment Status'] == 'No':
        if row['Total_Purchase_Amount'] > 310000001:
            return 10000000, 1
        elif row['Total_Purchase_Amount'] > 150000001:
            return 5000000, 1
    else:
        if row['Total_Purchase_Frequency'] > 79 and row['Total_Purchase_Amount'] > 220000000:
            return 10000000, 3
        elif row['Total_Purchase_Frequency'] > 79 and row['Total_Purchase_Amount'] < 220000001:
            return 10000000, 1
        elif row['Total_Purchase_Frequency'] < 80 and row['Total_Purchase_Amount'] > 110000000:
            return 5000000, 3
        elif row['Total_Purchase_Frequency'] < 80 and row['Total_Purchase_Amount'] < 1100000001:
            return 5000000, 1
        elif row['Total_Purchase_Frequency'] < 41 and row['Total_Purchase_Amount'] < 80000001:
            return 2000000, 1
    return 0, 0


data[['Credit Amount', 'Repayment Period']] = data.apply(determine_credit, axis=1, result_type='expand')
data['Target'] = np.where(data['Credit_Condition'] & (data['Total_Purchase_Amount'] > 10), 1, 0)

features = data[['Age', 'Credit Score', 'Total_Purchase_Frequency', 'Total_Purchase_Amount', 'Age Condition', 'Rating', 'Repeat Usage']]
target = data['Target']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, target, test_size=0.3, random_state=42)

# ----------------------------
# SECTION 2: DQN Agent
# ----------------------------
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DQN, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )

    def forward(self, x):
        return self.fc(x)

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)

class SimpleBNPLEnv:
    def __init__(self, X, y, action_space):
        self.X = X
        self.y = y
        self.index = 0
        self.action_space = action_space
        self.n = len(X)

    def reset(self):
        self.index = 0
        return self.X[self.index]

    def step(self, action):
        credit_amount, months = self.action_space[action]
        y_true = self.y[self.index]
        reward = 2 if y_true == 1 and credit_amount > 0 else -1 if credit_amount > 0 else 1
        self.index += 1
        done = self.index >= self.n
        next_state = self.X[self.index] if not done else self.X[0]
        return next_state, reward, done

state_dim = X_train.shape[1]
action_space = [(0, 0), (2000000, 1), (5000000, 1), (5000000, 3), (10000000, 1), (10000000, 3)]
action_dim = len(action_space)

env = SimpleBNPLEnv(X_train, y_train.values, action_space)
buffer = ReplayBuffer(capacity=2000)
policy_net = DQN(state_dim, action_dim).to(device)
target_net = DQN(state_dim, action_dim).to(device)
target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=0.001)
criterion = nn.MSELoss()

gamma = 0.99
batch_size = 64
epsilon = 1.0
min_epsilon = 0.01
epsilon_decay = 0.995
num_episodes = 100
rewards_per_episode = []

train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []

for episode in range(num_episodes):
    state = env.reset()
    episode_reward = 0
    losses = []

    for t in range(env.n):
        if random.random() < epsilon:
            action = random.randint(0, action_dim - 1)
        else:
            with torch.no_grad():
                state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                q_values = policy_net(state_tensor)
                action = torch.argmax(q_values).item()

        next_state, reward, done = env.step(action)
        buffer.push(state, action, reward, next_state, done)
        state = next_state
        episode_reward += reward

        if len(buffer) >= batch_size:
            b_states, b_actions, b_rewards, b_next_states, b_dones = buffer.sample(batch_size)

            b_states_tensor = torch.tensor(b_states, dtype=torch.float32).to(device)
            b_actions_tensor = torch.tensor(b_actions, dtype=torch.int64).unsqueeze(1).to(device)
            b_rewards_tensor = torch.tensor(b_rewards, dtype=torch.float32).unsqueeze(1).to(device)
            b_next_states_tensor = torch.tensor(b_next_states, dtype=torch.float32).to(device)
            b_dones_tensor = torch.tensor(b_dones, dtype=torch.float32).unsqueeze(1).to(device)

            q_values = policy_net(b_states_tensor).gather(1, b_actions_tensor)
            next_q_values = target_net(b_next_states_tensor).max(1)[0].detach().unsqueeze(1)
            target_q_values = b_rewards_tensor + gamma * next_q_values * (1 - b_dones_tensor)

            loss = criterion(q_values, target_q_values)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        if done:
            break
    print(f"Starting episode {episode + 1}")

    epsilon = max(min_epsilon, epsilon * epsilon_decay)
    rewards_per_episode.append(episode_reward)
    avg_loss = np.mean(losses) if losses else 0.0

    with torch.no_grad():
        X_train_tensor_eval = torch.tensor(X_train, dtype=torch.float32).to(device)
        q_train = policy_net(X_train_tensor_eval)
        pred_train = torch.argmax(q_train, dim=1).cpu().numpy()
        train_accuracy = accuracy_score(y_train, pred_train != 0)

        X_test_tensor_eval = torch.tensor(X_test, dtype=torch.float32).to(device)
        q_test = policy_net(X_test_tensor_eval)
        pred_test = torch.argmax(q_test, dim=1).cpu().numpy()
        val_accuracy = accuracy_score(y_test, pred_test != 0)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)
    train_losses.append(avg_loss)

    print(f"Epoch [{episode + 1}/{num_episodes}], Train Loss: {avg_loss:.4f}, Train Accuracy: {train_accuracy:.4f} , Val Accuracy: {val_accuracy:.4f}")

# Evaluation Metrics
policy_net.eval()
with torch.no_grad():
    X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
    q_values = policy_net(X_test_tensor)
    best_actions = torch.argmax(q_values, dim=1).cpu().numpy()

predictions = (best_actions != 0).astype(int)
y_true = y_test.values

accuracy = accuracy_score(y_true, predictions)
recall = recall_score(y_true, predictions)
precision = precision_score(y_true, predictions)
f1 = f1_score(y_true, predictions)
auc_score_val = roc_auc_score(y_true, predictions)
conf_matrix = confusion_matrix(y_true, predictions)

results_df = pd.DataFrame({'Actual': y_true, 'Predicted': predictions})
results_df['Positive'] = np.where(results_df['Actual'] == 1, results_df['Predicted'], 0)
results_df['Negative'] = np.where(results_df['Actual'] == 0, results_df['Predicted'], 0)
cum_pos = results_df['Positive'].cumsum() / results_df['Positive'].sum()
cum_neg = results_df['Negative'].cumsum() / results_df['Negative'].sum()
ks_statistic = np.max(np.abs(cum_pos - cum_neg))

print("--- DQN Evaluation Metrics ---")
print(f"Accuracy: {accuracy:.4f}")
print(f"Recall: {recall:.4f}")
print(f"Precision: {precision:.4f}")
print(f"F1 Score: {f1:.4f}")
print(f"AUC: {auc_score_val:.4f}")
print(f"KS Statistic: {ks_statistic:.4f}")
print("Confusion Matrix:", conf_matrix)


# ----------------------------
# SECTION 4: DQN Evaluation Plots
# ----------------------------
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve, auc
import shap

# KS Curve
plt.figure(figsize=(10, 6))
plt.plot(cum_pos, label='Cumulative Positive', color='blue')
plt.plot(cum_neg, label='Cumulative Negative', color='orange')
plt.axhline(y=ks_statistic, color='red', linestyle='--', label='KS Statistic')
plt.title('KS Statistic Curve')
plt.xlabel('Threshold')
plt.ylabel('Cumulative Distribution')
plt.legend()
plt.grid(True)
plt.show()

# Confusion Matrix Plot
plt.figure(figsize=(6, 5))
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

# Precision-Recall Curve
precision_vals, recall_vals, thresholds_pr = precision_recall_curve(y_true, predictions)
plt.figure(figsize=(8, 5))
plt.plot(recall_vals, precision_vals, marker='.', label='Precision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.grid(True)
plt.legend()
plt.show()

# ROC Curve
fpr, tpr, thresholds_roc = roc_curve(y_true, predictions)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 5))
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.grid(True)
plt.legend()
plt.show()

# Accuracy Plot
plt.figure(figsize=(8, 5))
plt.plot(train_accuracies, label='Train Accuracy')
plt.plot(val_accuracies, label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Training vs Validation Accuracy')
plt.legend()
plt.grid(True)
plt.show()

# Loss Plot
plt.figure(figsize=(8, 5))
plt.plot(train_losses, label='Train Loss')
plt.plot(val_losses, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training vs Validation Loss')
plt.legend()
plt.grid(True)
plt.show()

# Scatter Accuracy
metrics_df = pd.DataFrame({'Accuracy': train_accuracies, 'Val_Accuracy': val_accuracies})
plt.figure(figsize=(8, 6))
sns.scatterplot(data=metrics_df, x='Accuracy', y='Val_Accuracy')
plt.title('Train vs Validation Accuracy')
plt.grid(True)
plt.show()

# Box Plot
plt.figure(figsize=(8, 6))
sns.boxplot(x='Payment Status', y='Total_Purchase_Amount', data=data)
plt.xlabel('Payment Status')
plt.ylabel('Total Purchase Amount')
plt.title('Box Plot by Payment Status')
plt.show()


# SHAP Analysis with GPU
class SimpleModel(nn.Module):
    def __init__(self):
        super(SimpleModel, self).__init__()
        self.layer = nn.Linear(X_train.shape[1], 1)

    def forward(self, x):
        return self.layer(x)

shap_model = SimpleModel().to(device)

def model_predict(x):
    x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
    if x_tensor.ndim == 1:
        x_tensor = x_tensor.unsqueeze(0)
    with torch.no_grad():
        return shap_model(x_tensor).cpu().numpy()

explainer = shap.Explainer(model_predict, X_train)
shap_values = explainer(X_test)
shap.summary_plot(shap_values, X_test, feature_names=features.columns.tolist())


# Save the results to a new CSV file
data.to_csv('customer_credit_offers_DQN.csv', index=False)
files.download('customer_credit_offers_DQN.csv')