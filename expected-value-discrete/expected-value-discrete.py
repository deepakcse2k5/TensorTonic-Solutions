import numpy as np

def expected_value_discrete(x: list, p: list) -> float:
    """
    Returns the expected value as a Python float.
    """
    x = np.asarray(x, dtype = float)
    p = np.asarray(p, dtype = float)
    # Write code here
    return float(np.sum(x*p))