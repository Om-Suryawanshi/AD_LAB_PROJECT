import math


class DecisionTree:
    """
    Binary decision tree (for OvR) using Entropy + Information Gain (ID3-style).

    Assumes y values are 0/1 (true in your OneVsRest wrapper).
    """
    def __init__(self, max_depth=6, min_samples_split=10, min_info_gain=0.001):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_info_gain = min_info_gain
        self.tree = None

    def _entropy(self, y):
        n = len(y)
        if n == 0:
            return 0.0
        c1 = sum(y)
        c0 = n - c1
        e = 0.0
        for c in (c0, c1):
            if c == 0:
                continue
            p = c / n
            e -= p * math.log2(p)
        return e

    def _majority(self, y):
        return 1 if sum(y) >= len(y) / 2 else 0

    def _best_split(self, X, y):
        n = len(y)
        if n < self.min_samples_split:
            return None, None, 0.0

        base_entropy = self._entropy(y)
        n_features = len(X[0])

        best_feature = None
        best_threshold = None
        best_gain = 0.0

        for f in range(n_features):
            # candidate thresholds: midpoints between sorted unique values (faster & better than using each value)
            vals = sorted(set(x[f] for x in X))
            if len(vals) <= 1:
                continue
            thresholds = [(vals[i] + vals[i + 1]) / 2 for i in range(len(vals) - 1)]

            for t in thresholds:
                left_y = [y[i] for i in range(n) if X[i][f] <= t]
                right_y = [y[i] for i in range(n) if X[i][f] > t]
                if len(left_y) == 0 or len(right_y) == 0:
                    continue

                w_left = len(left_y) / n
                w_right = len(right_y) / n
                split_entropy = w_left * self._entropy(left_y) + w_right * self._entropy(right_y)
                gain = base_entropy - split_entropy

                if gain > best_gain:
                    best_gain = gain
                    best_feature = f
                    best_threshold = t

        return best_feature, best_threshold, best_gain

    def _build(self, X, y, depth):
        if len(y) == 0:
            return 0
        if len(set(y)) == 1:
            return y[0]
        if depth == 0:
            return self._majority(y)
        if len(y) < self.min_samples_split:
            return self._majority(y)

        feature, threshold, gain = self._best_split(X, y)
        if feature is None or gain < self.min_info_gain:
            return self._majority(y)

        left_X, left_y, right_X, right_y = [], [], [], []
        for i in range(len(X)):
            if X[i][feature] <= threshold:
                left_X.append(X[i])
                left_y.append(y[i])
            else:
                right_X.append(X[i])
                right_y.append(y[i])

        return {
            "feature": feature,
            "threshold": threshold,
            "left": self._build(left_X, left_y, depth - 1),
            "right": self._build(right_X, right_y, depth - 1),
        }

    def fit(self, X, y):
        self.tree = self._build(X, y, self.max_depth)

    def _predict_one(self, x, node):
        if not isinstance(node, dict):
            return node
        if x[node["feature"]] <= node["threshold"]:
            return self._predict_one(x, node["left"])
        return self._predict_one(x, node["right"])

    def predict(self, X):
        return [self._predict_one(x, self.tree) for x in X]