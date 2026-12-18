import numpy as np


class KMeans:
    def __init__(self, K, max_iter=100, tol=1e-8, random_state=None):
        if K < 1:
            raise ValueError("K must be a positive integer.")
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.centroids = None
        self.n_iter = 0

    def init_centroids(self, X):
        if X.ndim != 2 or self.K > X.shape[0]:
            raise ValueError("X must be 2D and contain at least K observations.")
        indices = self.rng.choice(X.shape[0], size=self.K, replace=False)
        return X[indices].copy()

    def assign_labels(self, X):
        distances = np.empty((X.shape[0], self.K), dtype=float)
        for k in range(self.K):
            distances[:, k] = np.linalg.norm(X - self.centroids[k], axis=1)
        return np.argmin(distances, axis=1)

    def has_converged(self, new_centroids, centroids):
        return np.allclose(new_centroids, centroids, rtol=0.0, atol=self.tol)

    def update_centroids(self, X, labels):
        new_centroids = self.centroids.copy()
        for k in range(self.K):
            points = X[labels == k]
            if points.shape[0] > 0:
                new_centroids[k] = np.mean(points, axis=0)
            else:
                new_centroids[k] = X[self.rng.integers(X.shape[0])]
        return new_centroids

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.centroids = self.init_centroids(X)

        for iteration in range(1, self.max_iter + 1):
            labels = self.assign_labels(X)
            updated_centroids = self.update_centroids(X, labels)
            self.n_iter = iteration
            converged = self.has_converged(updated_centroids, self.centroids)
            self.centroids = updated_centroids
            if converged:
                break

        labels = self.assign_labels(X)
        return self.centroids, labels