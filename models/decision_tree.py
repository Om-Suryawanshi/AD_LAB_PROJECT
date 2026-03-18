import numpy as np

class DecisionTree:
    def __init__(self, max_depth=None, min_samples_split=2, min_info_gain=0):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_info_gain = min_info_gain

    def fit(self, X, y):
        # Implement ID3-style entropy and information gain for binary OvR
        # Training logic goes here
        pass

    def predict(self, X):
        # Prediction logic goes here
        pass

    def _calculate_entropy(self, y):
        # Calculate entropy
        pass

    def _best_split(self, X, y):
        # Determine the best split based on information gain
        pass
