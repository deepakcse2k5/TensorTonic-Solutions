import numpy as np
import math
from collections import Counter

def _majority(labels) -> int:
    counts = Counter(int(v) for v in labels)
    return max(sorted(counts), key=lambda c:counts[c])

def _gini(labels) -> float:
    n = len(labels)
    if n==0:
        return 0.0
    counts = Counter(int(v) for v in labels)
    return 1.0 - sum((c/n) **2 for c in counts.values())
def _resolve_m(max_features, d:int) -> int:
    if max_features == "sqrt":
        return max(1, int(math.floor(math.sqrt(d))))
    if max_features == "log2":
        return max(1, int(math.floor(math.log2(d))))
    return min(d, int(max_features))

def _build(X:np.ndarray, y:np.ndarray, depth:int, max_depth:int, max_feat, rs:np.random.RandomState):
    n, d = X.shape
    if len(set(y.tolist())) ==1 or n<2 or depth >= max_depth:
        return ("leaf", _majority(y))
    m = _resolve_m(max_feat, d)
    feats = np.sort(rs.choice(d, size=m, replace=False))

    parent = _gini(y)
    best_gain = 0.0
    best = None
    for f in feats:
        col = X[:, f]
        for t in np.unique(col):
            left = col <=t
            nl = int(left.sum())
            nr = n-nl
            if nl==0 or nr==0:
                continue 
            gain = parent - (nl/n) * _gini(y[left]) - (nr/n) * _gini(y[~left])
            if gain > best_gain:
                best_gain = gain
                best = (int(f), float(t), left)
    if best is None:
        return ("leaf", _majority(y))
    f, t, left = best 
    left_node = _build(X[left], y[left], depth+1, max_depth, max_feat, rs)
    right_node = _build(X[~left], y[~left], depth+1, max_depth, max_feat, rs)

    return ("node", f, t, left_node, right_node)
def _predict_one(node,x) -> int:
    while node[0]=="node":
        _, f, t, left_node, right_node = node 
        node = left_node if x[f] <=t else right_node
    return int(node[1])
            
        

def random_forest_classify(X_train: list, y_train: list, X_test: list, n_estimators: int = 10, max_depth: int = 5, max_features = "sqrt", seed: int = 42) -> list:
    """
    Returns one random-forest prediction per test row.
    """
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=int)
    X_test = np.asarray(X_test, dtype=float)
    n = X.shape[0]

    rs = np.random.RandomState(seed)
    trees = []
    for _ in range(n_estimators):
        idx = rs.randint(0,n, size=n)
        trees.append(_build(X[idx], y[idx], 0, max_depth, max_features, rs))
    predictions = []
    for x in X_test:
        votes = Counter(_predict_one(tree,x) for tree in trees)
        predictions.append(max(sorted(votes), key=lambda c:votes[c]))
    return [int(p) for p in predictions]
    
