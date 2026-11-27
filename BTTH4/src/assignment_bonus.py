import os
import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

sys.path.append(os.path.abspath("."))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.svm_sgd import SoftMarginSVM

data_path = "data/data.json"
if not os.path.exists(data_path):
    data_path = os.path.join(os.path.dirname(__file__), "../data/data.json")
if not os.path.exists(data_path):
    data_path = os.path.join(os.path.dirname(__file__), "../../BTTH1/Cau 2/data.json")

fig_dir = "figures"
if not os.path.exists(fig_dir):
    fig_dir = os.path.join(os.path.dirname(__file__), "../figures")
os.makedirs(fig_dir, exist_ok=True)

with open(data_path, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

music_types = {"CD", "1LP", "2LP", "Cassette", "7in", "Digital"}

X_list = []
a_list = []

for item in raw_data:
    price_str = item.get("price")
    if price_str == "N/A" or price_str is None:
        continue
    try:
        price = float(price_str)
    except ValueError:
        continue

    title = item.get("title", "")
    ptype = item.get("type", "")

    title_len = len(title)
    word_count = len(title.split())

    label = 1 if ptype in music_types else -1

    X_list.append([price, title_len, word_count])
    a_list.append(label)

X = np.array(X_list, dtype=np.float64)
a = np.array(a_list, dtype=np.int64)

np.random.seed(42)
indices = np.arange(len(X))
np.random.shuffle(indices)

train_size = int(len(X) * 0.8)
train_idx = indices[:train_size]
test_idx = indices[train_size:]

X_train, a_train = X[train_idx], a[train_idx]
X_test, a_test = X[test_idx], a[test_idx]

mu = np.mean(X_train, axis=0)
std = np.std(X_train, axis=0)
std[std == 0] = 1e-15

X_train_std = (X_train - mu) / std
X_test_std = (X_test - mu) / std

print("Total samples:", len(X))
print("Train shape:", X_train_std.shape, a_train.shape)
print("Test shape:", X_test_std.shape, a_test.shape)

manual_svm = SoftMarginSVM(C=2.0, lr=0.01, epoch=200)
manual_svm.fit(X_train_std, a_train)
manual_pred = manual_svm.predict(X_test_std)
manual_metrics = manual_svm.evaluate(a_test, manual_pred)

sklearn_svm = LinearSVC(C=2.0, random_state=42)
sklearn_svm.fit(X_train_std, a_train)
sklearn_pred = sklearn_svm.predict(X_test_std)
sklearn_metrics = {
    "precision": precision_score(a_test, sklearn_pred, pos_label=1, zero_division=0),
    "recall": recall_score(a_test, sklearn_pred, pos_label=1, zero_division=0),
    "f1": f1_score(a_test, sklearn_pred, pos_label=1, zero_division=0)
}

print("\n" + "=" * 10 + " BONUS ASSIGNMENT: CRAWLED DATA (ARIANA GRANDE STORE) " + "=" * 10)
print("\n--- [1] SOFT-MARGIN SVM (SGD - NUMPY THUẦN) ---")
for metric in manual_metrics:
    print(f"{metric}:\t{manual_metrics[metric]:.4f}")

cfm_manual = confusion_matrix(a_test, manual_pred, labels=[-1, 1])
print("Confusion Matrix (Manual):")
print(cfm_manual)

print("\n--- [2] SKLEARN SVM (LinearSVC) ---")
for metric in sklearn_metrics:
    print(f"{metric}:\t{sklearn_metrics[metric]:.4f}")

cfm_sklearn = confusion_matrix(a_test, sklearn_pred, labels=[-1, 1])
print("Confusion Matrix (LinearSVC):")
print(cfm_sklearn)

plt.figure(figsize=(5, 5))
sns.heatmap(cfm_manual, annot=True, fmt="d", cmap="Purples", xticklabels=["MERCH (-1)", "MUSIC (1)"], yticklabels=["MERCH (-1)", "MUSIC (1)"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Bonus Crawled Data (Manual SVM)")
plt.tight_layout()
cm_bonus_path = os.path.join(fig_dir, "cm_bonus.png")
plt.savefig(cm_bonus_path)
plt.close()
print(f"\nSaved confusion matrix to {cm_bonus_path}")

plt.figure(figsize=(6, 4))
plt.plot(manual_svm.losses, color="purple")
plt.title("Hinge Loss Curve - Bonus Crawled Data (SGD)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.tight_layout()
loss_bonus_path = os.path.join(fig_dir, "loss_bonus.png")
plt.savefig(loss_bonus_path)
plt.close()
print(f"Saved loss curve to {loss_bonus_path}")
