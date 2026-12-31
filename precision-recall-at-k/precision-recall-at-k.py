def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    # Write code here
    relevent_set = set(relevant)
    hits = len(set(recommended[:k]) & relevent_set)

    precision = hits/ k
    recall = hits / len(relevent_set)
    return [ float(precision), float(recall)]