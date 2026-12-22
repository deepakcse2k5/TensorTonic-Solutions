import math
from collections import Counter
import numpy as np

def bm25_score(query_tokens: list[str], docs: list[list[str]], k1: float = 1.2, b: float = 0.75) -> np.ndarray:
    """
    Returns a NumPy array with one score per document.
    """
    # Write code here
    n_docs = len(docs)
    if n_docs==0:
        return np.zeros(0, dtype=float)
    doc_counts = [Counter(d) for d in docs]
    lengths = np.array([len(d) for d in docs], dtype=float)
    avgdl = lengths.mean()

    scores = np.zeros(n_docs, dtype=float)
    for term in set(query_tokens):
        df = sum(1 for c in doc_counts if term in c)
        idf = math.log((n_docs-df+0.5)/ (df+0.5)+1)
        for i, counts in enumerate(doc_counts):
            tf = counts.get(term, 0)
            if tf==0:
                continue 
            norm = k1 * (1-b+b*lengths[i]/avgdl)
            scores[i] += idf*tf*(k1+1)/ (tf+norm)
    return scores
        
        
        