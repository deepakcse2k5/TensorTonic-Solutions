import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    # Write code here
    if not A:
        return np.empty((0,0))

    n = len(A)
    m = len(A[0])
    result = [[A[i][j] for i in range(n)] for j in range(m)]
    return np.array(result)
