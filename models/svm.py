import numpy as np


class SVM:
    def __init__(self, lr=0.01, lambda_param=0.01, epochs=1000, decay=0.0, seed=42):
        self.lr = lr
        self.lambda_param = lambda_param
        self.epochs = epochs
        self.decay = decay
        self.seed = seed
        self.weights = None
        self.bias = 0.0

    def _dot(self, a, b):
        s = 0.0
        for i in range(len(a)):
            s += a[i] * b[i]
        return s

    def fit(self, X, y):
        n_samples = len(X)
        n_features = len(X[0])

        self.weights = [0.0] * n_features
        self.bias = 0.0

        y_ = [1 if label == 1 else -1 for label in y]

        rng = np.random.default_rng(self.seed)

        for epoch in range(self.epochs):
            lr_t = self.lr / (1.0 + self.decay * epoch) if self.decay > 0 else self.lr

            idx = list(range(n_samples))
            rng.shuffle(idx)

            for ii in idx:
                condition = y_[ii] * (self._dot(self.weights, X[ii]) + self.bias) >= 1

                if condition:
                    for j in range(n_features):
                        self.weights[j] -= lr_t * (2 * self.lambda_param * self.weights[j])
                else:
                    for j in range(n_features):
                        self.weights[j] -= lr_t * (2 * self.lambda_param * self.weights[j] - y_[ii] * X[ii][j])
                    self.bias -= lr_t * (-y_[ii])

    def decision_function(self, X):
        return [self._dot(self.weights, x) + self.bias for x in X]

    def predict(self, X):
        preds = []
        for x in X:
            approx = self._dot(self.weights, x) + self.bias
            preds.append(1 if approx >= 0 else 0)
        return preds