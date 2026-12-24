import numpy as np

def info_nce_loss(Z1: list, Z2: list, temperature: float = 0.1) -> float:
    """
    Returns the loss as a float.
    """
    # Write code here
    z1 = np.asarray(Z1, dtype=float)
    z2 = np.asarray(Z2, dtype=float)
    S = z1 @z2.T / temperature

    row_max = S.max(axis=1, keepdims=True)
    shifted = S- row_max
    log_denom = np.log(np.exp(shifted).sum(axis=1)) + row_max.squeeze(1)
    positives = np.diagonal(S)

    loss = np.mean(log_denom-positives)

    return float(loss)