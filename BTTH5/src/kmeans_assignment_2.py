import os

import matplotlib.pyplot as plt
import numpy as np

from src.kmeans import KMeans


np.random.seed(42)
covariance = np.eye(2)
X_1 = np.random.multivariate_normal((2, 2), covariance, size=200)
X_2 = np.random.multivariate_normal((8, 3), covariance, size=200)
X_3 = np.random.multivariate_normal((3, 6), covariance, size=1000)
X = np.concatenate([X_1, X_2, X_3], axis=0)
source_labels = np.repeat((0, 1, 2), (len(X_1), len(X_2), len(X_3)))

model = KMeans(K=3, random_state=42)
centroids, labels = model.fit(X)
print("Dataset shape:", X.shape)
print("Centroids:")
print(centroids)
print("Assigned cluster sizes:", np.bincount(labels, minlength=3))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(X[:, 0], X[:, 1], c=source_labels, s=12, cmap="viridis", alpha=0.65)
axes[0].set_title("Generated groups: 200 / 200 / 1000")
axes[1].scatter(X[:, 0], X[:, 1], c=labels, s=12, cmap="viridis", alpha=0.65)
axes[1].scatter(centroids[:, 0], centroids[:, 1], c="red", marker="X", s=130)
axes[1].set_title(f"K-Means result after {model.n_iter} iterations")
for axis in axes:
    axis.set_xlabel("x1")
    axis.set_ylabel("x2")

os.makedirs("Output_Evidence", exist_ok=True)
fig.tight_layout()
fig.savefig("Output_Evidence/kmeans_ass2_sizes.png", bbox_inches="tight")
plt.show()