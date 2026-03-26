import numpy as np
from collections import Counter

from models import LogisticRegression, SVM, DecisionTree
from multiclass import OneVsRest
from dataset_loader import load_wintqt_csv
from preprocessing import min_max_scale_fit, min_max_scale_transform

from metrics import (
    accuracy,
    confusion_matrix,
    classification_report,
    balanced_accuracy,
)


from plots import *


def stratified_split(X, y, test_size=0.2, seed=42):
    rng = np.random.default_rng(seed)
    class_to_idx = {}
    for i, cls in enumerate(y):
        class_to_idx.setdefault(cls, []).append(i)

    train_idx = []
    test_idx = []

    for cls, idxs in class_to_idx.items():
        idxs = idxs[:]
        rng.shuffle(idxs)
        n_test = max(1, int(len(idxs) * test_size))
        test_idx.extend(idxs[:n_test])
        train_idx.extend(idxs[n_test:])

    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    X_train = [X[i] for i in train_idx]
    y_train = [y[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    y_test = [y[i] for i in test_idx]
    return X_train, X_test, y_train, y_test


def oversample_train(X_train, y_train, seed=42, target_count=None):
    rng = np.random.default_rng(seed)
    cls_to_items = {}
    for x, cls in zip(X_train, y_train):
        cls_to_items.setdefault(cls, []).append(x)

    counts = [len(v) for v in cls_to_items.values()]
    max_count = max(counts)

    if target_count is None:
        target_count = max_count  # old behavior
    target_count = min(target_count, max_count)

    X_out, y_out = [], []
    for cls, items in cls_to_items.items():
        n = len(items)
        X_out.extend(items)
        y_out.extend([cls] * n)

        if n < target_count:
            extra = target_count - n
            pick = rng.integers(0, n, size=extra)
            for pi in pick:
                X_out.append(items[pi])
                y_out.append(cls)

    perm = rng.permutation(len(X_out))
    return [X_out[i] for i in perm], [y_out[i] for i in perm]


def eval_and_print(name, y_true, y_pred, labels):
    print(f"{name}")
    print(f"  accuracy         : {accuracy(y_true, y_pred):.4f}")
    print(f"  balanced accuracy: {balanced_accuracy(y_true, y_pred, labels=labels):.4f}")
    print(classification_report(y_true, y_pred, labels=labels, digits=4))
    cm, cm_labels = confusion_matrix(y_true, y_pred, labels=labels)
    print("Confusion matrix labels:", cm_labels)
    for row in cm:
        print(row)


# Load dataset
X, y = load_wintqt_csv("dataset/WineQT.csv")
labels = sorted(set(y))

# Stratified train/test split (better than random split for imbalanced data)
X_train, X_test, y_train, y_test = stratified_split(X, y, test_size=0.2, seed=42)

print("Train class distribution:", Counter(y_train))
print("Test class distribution :", Counter(y_test))

# Scale using train stats only
scaler = min_max_scale_fit(X_train)
X_train = min_max_scale_transform(X_train, scaler)
X_test = min_max_scale_transform(X_test, scaler)

# Oversample only the training set
X_train_bal, y_train_bal = oversample_train(X_train, y_train, seed=42, target_count=200)
print("Balanced train distribution:", Counter(y_train_bal))

models = [
    ("LogReg-OvR", OneVsRest(LogisticRegression, lr=0.05, epochs=8000, reg_lambda=0.01)),
    ("SVM-OvR", OneVsRest(SVM, lr=0.001, lambda_param=0.01, epochs=6000, decay=0.001)),
    ("Tree-OvR", OneVsRest(DecisionTree, max_depth=5, min_samples_split=30, min_info_gain=0.01)),
]

for name, model in models:
    model.fit(X_train_bal, y_train_bal)

    preds_test = model.predict(X_test)
    preds_train = model.predict(X_train)

    print("=" * 60)
    print(name)
    print("- Train metrics (original train set) -")
    eval_and_print("Train", y_train, preds_train, labels)

    print("- Test metrics -")
    eval_and_print("Test", y_test, preds_test, labels)
    print("=" * 60)


model_results = {}

for name, model in models:
    model.fit(X_train, y_train)
    preds_test = model.predict(X_test)
    preds_train = model.predict(X_train)
    
    test_acc = sum(1 for i in range(len(y_test)) if preds_test[i] == y_test[i]) / len(y_test)
    train_acc = sum(1 for i in range(len(y_train)) if preds_train[i] == y_train[i]) / len(y_train)
    
    model_results[name] = {'train': train_acc, 'test': test_acc}
    
    print(name)
    print(f"  Train accuracy: {train_acc:.4f}")
    print(f"  Test  accuracy: {test_acc:.4f}")
    print("-" * 40)
    
    # Generate plots for each model
    plot_confusion_matrix(y_test, preds_test, name)
    plot_per_class_metrics(y_test, preds_test, name)
    plot_average_metrics(y_test, preds_test, name)
    plot_support_per_class(y_test, preds_test, name)
    plot_error_analysis(y_test, preds_test, name)
    plot_overall_metrics(y_test, preds_test, name)

# Overall comparison
plot_class_distribution(y_train, y_test)
plot_model_accuracy_comparison(model_results)