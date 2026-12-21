import numpy as np

def dropout(
    x: list,
    p: float = 0.5,
    rng: np.random.Generator = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (output, dropout_pattern) as NumPy arrays matching the shape of x.
    """
    # Write code here
    x_arr = np.array(x, dtype=float)
    if rng is not None:
        draws = rng.random(x_arr.shape)
    else:
        draws = np.random.random(x_arr.shape)

    keep = draws>=p
    dropout_pattern = keep.astype(float) / (1.0-p)
    output = x_arr * dropout_pattern
    return output, dropout_pattern