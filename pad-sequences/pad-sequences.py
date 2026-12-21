import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    """
    Returns: np.ndarray of shape (N, L) where:
      N = len(seqs)
      L = max_len if provided else max(len(seq) for seq in seqs) or 0
    """
    # Your code here
    if not seqs:
        return np.empty((0,0), dtype=int)
    # if max_len is None:
    #     L = max(len(seq) for seq in seqs)
    # else:
    #     L = max_len
    L = max_len if max_len is not None else max(len(seq) for seq in seqs)
    # result = np.full((len(seqs),L), pad_value, dtype=int)
    padded = []
    for seq in seqs:
        truncated = seq[:L]
        padded.append(truncated+[pad_value] * (L-len(truncated)))
    return np.array(padded, dtype=int)

    # for i, seq in enumerate(seqs):
    #     length = min(len(seq), L)
    #     if length >0:
    #         result[i,:length] = seq[:length]
    #     return result
            
        