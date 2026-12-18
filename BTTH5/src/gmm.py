import numpy as np


class GaussianMixtureModel:
    def __init__(self, K, max_iter=100, tol=1e-4, reg=1e-4, random_state=None):
        if K < 1:
            raise ValueError("K must be a positive integer.")
        self.K = K
        self.max_iter = max_iter
        self.tol = tol
        self.reg = reg
        self.random_state = random_state
        self.rng = np.random.default_rng(random_state)
        self.mu = None
        self.sigma = None
        self.pi = None
        self.log_likelihoods = []

    def init_params(self, X):
        sample_count, feature_count = X.shape
        if self.K > sample_count:
            raise ValueError("X must contain at least K observations.")
        selected = self.rng.choice(sample_count, size=self.K, replace=False)
        self.mu = X[selected].copy()
        self.sigma = np.repeat(np.eye(feature_count)[None, :, :], self.K, axis=0)
        self.pi = np.full(self.K, 1.0 / self.K)

    def _log_gaussian_pdf(self, X, mu, sigma):
        dimension = X.shape[1]
        stable_sigma = sigma + self.reg * np.eye(dimension)
        sign, log_determinant = np.linalg.slogdet(stable_sigma)
        if sign <= 0:
            raise np.linalg.LinAlgError("Covariance matrix must be positive definite.")
        difference = X - mu
        solved = np.linalg.solve(stable_sigma, difference.T).T
        quadratic = np.sum(difference * solved, axis=1)
        return -0.5 * (dimension * np.log(2.0 * np.pi) + log_determinant + quadratic)

    def _log_joint(self, X):
        scores = np.empty((X.shape[0], self.K), dtype=float)
        for k in range(self.K):
            scores[:, k] = np.log(self.pi[k] + 1e-300) + self._log_gaussian_pdf(
                X, self.mu[k], self.sigma[k]
            )
        return scores

    def e_step(self, X):
        log_joint = self._log_joint(X)
        row_max = np.max(log_joint, axis=1, keepdims=True)
        weights = np.exp(log_joint - row_max)
        return weights / np.sum(weights, axis=1, keepdims=True)

    def m_step(self, X, gamma):
        sample_count, feature_count = X.shape
        effective_sizes = np.sum(gamma, axis=0)
        self.pi = np.maximum(effective_sizes, 1e-12)
        self.pi /= np.sum(self.pi)

        for k in range(self.K):
            if effective_sizes[k] < 1e-10:
                self.mu[k] = X[self.rng.integers(sample_count)]
                self.sigma[k] = np.eye(feature_count)
                continue
            weights = gamma[:, k]
            self.mu[k] = np.sum(weights[:, None] * X, axis=0) / effective_sizes[k]
            difference = X - self.mu[k]
            self.sigma[k] = (difference.T @ (weights[:, None] * difference)) / effective_sizes[k]

    def compute_log_likelihood(self, X):
        log_joint = self._log_joint(X)
        row_max = np.max(log_joint, axis=1)
        return float(
            np.sum(row_max + np.log(np.sum(np.exp(log_joint - row_max[:, None]), axis=1)))
        )

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("X must be a non-empty 2D array.")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values.")

        self.init_params(X)
        self.log_likelihoods = []
        previous_likelihood = None

        for _ in range(self.max_iter):
            responsibilities = self.e_step(X)
            self.m_step(X, responsibilities)
            likelihood = self.compute_log_likelihood(X)
            self.log_likelihoods.append(likelihood)
            if (
                previous_likelihood is not None
                and abs(likelihood - previous_likelihood) < self.tol
            ):
                break
            previous_likelihood = likelihood

        return self.mu, self.sigma, self.pi

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return np.argmax(self.e_step(X), axis=1)