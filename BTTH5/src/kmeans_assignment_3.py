import os

import matplotlib.pyplot as plt
import numpy as np

from src.kmeans import KMeans


np.random.seed(42)
covariance_1 = np.eye(2)
covariance_2 = np.array([[10.0, 0.0], [0.0, 1.0]])
X_1 = np.random.multivariate_normal((2, 2), covariance_1, size=200)
X_2 = np.random.multivariate_normal((8, 3), covariance_1, size=200)
X_3 = np.random.multivariate_normal((3, 6), covariance_2, size=200)
X = np.concatenate([X_1, X_2, X_3], axis=0)
source_labels = np.repeat(0, len(X))
source_labels[len(X_1) : len(X_1) + len(X_2)] = 1
source_labels[len(X_1) + len(X_2) :] = 2

model = KMeans(K=3, random_state=42)
centroids, labels = model.fit(X)
print("Dataset shape:", X.shape)
print("Centroids:")
print(centroids)
print("Assigned cluster sizes:", np.bincount(labels, minlength=3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(X[:, 0], X[:, 1], c=source_labels, s=12, cmap="viridis", alpha=0.7)
axes[0].set_title("Generated groups; third covariance is elongated")
axes[1].scatter(X[:, 0], X[:, 1], c=labels, s=12, cmap="viridis", alpha=0.7)
axes[1].scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=130)
axes[1].set_title(f"K-Means result after {model.n_iter} iterations")
for axis in axes:
    axis.set_xlabel("x1")
    axis.set_ylabel("x2")

os.makedirs("Output_Evidence", exist_ok=True)
fig.tight_layout()
fig.savefig("Output_Evidence/kmeans_ass3_covariance.png", bbox_inches="tight")
plt.show()