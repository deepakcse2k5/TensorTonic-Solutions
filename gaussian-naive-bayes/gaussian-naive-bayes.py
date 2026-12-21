import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    # Write code here
    eps = 1e-9
    n = len(X_train)
    n_features = len(X_train[0])
    classes = sorted(set(y_train))

    stats = {}
    for c in classes:
        rows = [X_train[i] for i in range(n) if y_train[i]==c]
        nc = len(rows)
        log_prior = math.log(nc/n)
        means = [sum(r[j] for r in rows)/nc for j in range(n_features)]
        variances = [
            sum((r[j]-means[j])**2 for r in rows) / nc+eps
            for j in range(n_features)
        ]
        stats[c] = (log_prior, means, variances)

    predictions = []
    for x in X_test:
        best_class, best_score = None, -float("inf")
        for c in classes:
            log_prior, means, variances = stats[c]
            score = log_prior
            for j in range(n_features):
                var = variances[j]
                score += -0.5*math.log(2*math.pi*var) - (x[j]-means[j]) **2 / (2*var)
            if score > best_score:
                best_class, best_score = c, score
        predictions.append(int(best_class))
    return predictions