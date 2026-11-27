import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score

class SoftMarginSVM:
    def __init__(self, C=1.0, lr=1e-6, epoch=30):
        self.C = C
        self.lr = lr
        self.epoch = epoch
        self.w = None
        self.b = 0.0
        self.losses = []

    def hinge_loss(self, X, a):
        scores = X @ self.w + self.b
        margins = 1.0 - a * scores
        hinge = np.maximum(0.0, margins)
        loss = 0.5 * np.dot(self.w, self.w) + self.C * np.sum(hinge)
        return loss

    def fit(self, X, a):
        N, d = X.shape
        self.w = np.zeros(d, dtype=np.float64)
        self.b = 0.0
        self.losses = []

        for e in tqdm(range(self.epoch), desc="Training SVM"):
            indices = np.arange(N)
            np.random.shuffle(indices)

            for i in indices:
                x_n = X[i]
                a_n = a[i]
                y_n = np.dot(x_n, self.w) + self.b

                if a_n * y_n >= 1.0:
                    grad_w = self.w
                    grad_b = 0.0
                else:
                    grad_w = self.w - self.C * a_n * x_n
                    grad_b = -self.C * a_n

                self.w = self.w - self.lr * grad_w
                self.b = self.b - self.lr * grad_b

            current_loss = self.hinge_loss(X, a)
            self.losses.append(current_loss)

    def predict(self, X):
        y_scores = X @ self.w + self.b
        preds = np.where(y_scores >= 0.0, 1, -1)
        return preds

    def evaluate(self, a_true, a_pred):
        return {
            "precision": precision_score(a_true, a_pred, pos_label=1, zero_division=0),
            "recall": recall_score(a_true, a_pred, pos_label=1, zero_division=0),
            "f1": f1_score(a_true, a_pred, pos_label=1, zero_division=0)
        }
