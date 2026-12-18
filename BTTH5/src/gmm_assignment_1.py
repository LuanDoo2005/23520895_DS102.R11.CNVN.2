import os

import matplotlib.pyplot as plt
import numpy as np

from src.gmm import GaussianMixtureModel


np.random.seed(42)
covariance_1 = np.eye(2)
covariance_2 = np.array([[10.0, 0.0], [0.0, 1.0]])
X_1 = np.random.multivariate_normal((2, 2), covariance_1, size=200)
X_2 = np.random.multivariate_normal((8, 3), covariance_1, size=200)
X_3 = np.random.multivariate_normal((3, 6), covariance_2, size=200)
X = np.concatenate([X_1, X_2, X_3], axis=0)
source_labels = np.repeat((0, 1, 2), 200)

model = GaussianMixtureModel(K=3, max_iter=100, tol=1e-4, random_state=42)
means, covariances, weights = model.fit(X)
labels = model.predict(X)
print("Iterations:", len(model.log_likelihoods))
print("Estimated means:")
print(means)
print("Mixing coefficients:")
print(weights)
print("Estimated covariance matrices:")
print(covariances)

os.makedirs("Output_Evidence", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].scatter(X[:, 0], X[:, 1], c=source_labels, s=12, cmap="viridis", alpha=0.7)
axes[0].set_title("Generated Gaussian components")
axes[1].scatter(X[:, 0], X[:, 1], c=labels, s=12, cmap="viridis", alpha=0.7)
axes[1].scatter(means[:, 0], means[:, 1], c="red", marker="X", s=130)
axes[1].set_title("GMM clustering")
for axis in axes:
    axis.set_xlabel("x1")
    axis.set_ylabel("x2")
fig.tight_layout()
fig.savefig("Output_Evidence/gmm_ass1_result.png", bbox_inches="tight")
plt.show()

plt.figure(figsize=(6, 4))
plt.plot(np.arange(1, len(model.log_likelihoods) + 1), model.log_likelihoods)
plt.xlabel("EM iteration")
plt.ylabel("Log-likelihood")
plt.title("GMM training")
plt.tight_layout()
plt.savefig("Output_Evidence/gmm_ass1_loglikelihood.png", bbox_inches="tight")
plt.show()