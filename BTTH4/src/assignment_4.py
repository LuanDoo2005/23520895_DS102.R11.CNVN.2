import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import LinearSVC
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix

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

manual_svm = SoftMarginSVM(C=1.0, lr=1e-6, epoch=30)
manual_svm.fit(X_train, a_train)
manual_pred = manual_svm.predict(X_test)
manual_metrics = manual_svm.evaluate(a_test, manual_pred)

sklearn_svm = LinearSVC(C=1.0, max_iter=1000, random_state=42)
sklearn_svm.fit(X_train, a_train)
sklearn_pred = sklearn_svm.predict(X_test)

sklearn_metrics = {
    "precision": precision_score(a_test, sklearn_pred, pos_label=1, zero_division=0),
    "recall": recall_score(a_test, sklearn_pred, pos_label=1, zero_division=0),
    "f1": f1_score(a_test, sklearn_pred, pos_label=1, zero_division=0)
}

print("=" * 10 + " MANUAL SVM (SGD - NUMPY) " + "=" * 10)
for metric in manual_metrics:
    print(f"{metric}:\t{manual_metrics[metric]:.4f}")

print("\n" + "=" * 10 + " SKLEARN SVM (LinearSVC) " + "=" * 10)
for metric in sklearn_metrics:
    print(f"{metric}:\t{sklearn_metrics[metric]:.4f}")

cfm_sklearn = confusion_matrix(a_test, sklearn_pred, labels=[-1, 1])
print("\nConfusion Matrix (LinearSVC):")
print(cfm_sklearn)

fig_dir = "figures"
if not os.path.exists(fig_dir):
    fig_dir = os.path.join(os.path.dirname(__file__), "../figures")
os.makedirs(fig_dir, exist_ok=True)

plt.figure(figsize=(5, 5))
sns.heatmap(cfm_sklearn, annot=True, fmt="d", cmap="Greens", xticklabels=["NORMAL", "PNEUMONIA"], yticklabels=["NORMAL", "PNEUMONIA"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Sklearn LinearSVC")
plt.tight_layout()
cm_path = os.path.join(fig_dir, "cm_linearsvc.png")
plt.savefig(cm_path)
plt.close()
print(f"\nSaved confusion matrix to {cm_path}")
