import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

sys.path.append(os.path.abspath("."))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import load_xray_subset
from src.svm_sgd import SoftMarginSVM

train_dir = "data/chest_xray/train"
if not os.path.exists(train_dir):
    train_dir = os.path.join(os.path.dirname(__file__), "../data/chest_xray/train")

test_dir = "data/chest_xray/test"
if not os.path.exists(test_dir):
    test_dir = os.path.join(os.path.dirname(__file__), "../data/chest_xray/test")

X_train, a_train = load_xray_subset(
    base_dir=train_dir,
    samples_per_class=200,
    img_size=512,
    seed=42
)

X_test, a_test = load_xray_subset(
    base_dir=test_dir,
    samples_per_class=100,
    img_size=512,
    seed=42
)

print("Train shape:", X_train.shape, a_train.shape)
print("Test shape:", X_test.shape, a_test.shape)

model = SoftMarginSVM(
    C=1.0,
    lr=1e-6,
    epoch=30
)

model.fit(X_train, a_train)
a_pred = model.predict(X_test)
metrics = model.evaluate(a_test, a_pred)

print("=" * 10 + " ASSIGNMENT 3: SOFT-MARGIN SVM (SGD - NUMPY) " + "=" * 10)
for metric in metrics:
    print(f"{metric}:\t{metrics[metric]:.4f}")

cfm = confusion_matrix(a_test, a_pred, labels=[-1, 1])
print("\nConfusion Matrix:")
print(cfm)

fig_dir = "figures"
if not os.path.exists(fig_dir):
    fig_dir = os.path.join(os.path.dirname(__file__), "../figures")
os.makedirs(fig_dir, exist_ok=True)

plt.figure(figsize=(5, 5))
sns.heatmap(cfm, annot=True, fmt="d", cmap="Blues", xticklabels=["NORMAL", "PNEUMONIA"], yticklabels=["NORMAL", "PNEUMONIA"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Manual SVM (SGD)")
plt.tight_layout()
cm_path = os.path.join(fig_dir, "cm_manual_svm.png")
plt.savefig(cm_path)
plt.close()
print(f"\nSaved confusion matrix to {cm_path}")

plt.figure(figsize=(6, 4))
plt.plot(model.losses)
plt.title("Hinge Loss Curve (SGD)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.tight_layout()
loss_path = os.path.join(fig_dir, "loss_svm.png")
plt.savefig(loss_path)
plt.close()
print(f"Saved loss curve to {loss_path}")
