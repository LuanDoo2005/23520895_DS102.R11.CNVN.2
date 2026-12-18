import os

import matplotlib.pyplot as plt
import numpy as np

from src.kmeans import KMeans


np.random.seed(42)
covariance = np.eye(2)
X_1 = np.random.multivariate_normal((2, 2), covariance, size=200)
X_2 = np.random.multivariate_normal((8, 3), covariance, size=200)
X_3 = np.random.multivariate_normal((3, 6), covariance, size=200)
X = np.concatenate([X_1, X_2, X_3], axis=0)

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.ravel()
os.makedirs("Output_Evidence", exist_ok=True)

for run, seed in enumerate((1, 5, 10, 25)):
    model = KMeans(K=3, random_state=seed)
    centroids, labels = model.fit(X)
    inertia = sum(
        np.sum((X[labels == k] - centroids[k]) ** 2)
        for k in range(model.K)
    )
    print(f"Run {run + 1}, seed={seed}, iterations={model.n_iter}, J={inertia:.2f}")
    print("Centroids:")
    print(centroids)

    axes[run].scatter(X[:, 0], X[:, 1], c=labels, s=14, cmap="viridis", alpha=0.7)
    axes[run].scatter(
        centroids[:, 0], centroids[:, 1], c="red", marker="X", s=130
    )
    axes[run].set_title(f"Seed {seed}; J={inertia:.1f}")

fig.tight_layout()
fig.savefig("Output_Evidence/kmeans_ass1_runs.png", bbox_inches="tight")
plt.show()