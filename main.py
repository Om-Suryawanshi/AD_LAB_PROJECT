from models import LogisticRegression, SVM, DecisionTree
from metrics import accuracy

X = [
    [0.2, 0.4],
    [0.4, 0.6],
    [0.5, 0.9],
    [0.9, 0.2],
]
y = [0, 0, 1, 1]

models = [
    LogisticRegression(lr=0.5, epochs=2000),
    SVM(lr=0.01, epochs=2000),
    DecisionTree(max_depth=3)
]

for model in models:
    model.fit(X, y)
    preds = model.predict(X)
    acc = accuracy(y, preds)
    print(model.__class__.__name__, preds, acc)
