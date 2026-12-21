def train_bpe(corpus: list[str], vocab_size: int) -> dict:
    """
    Returns a dictionary of learned vocab entries and ordered merges.
    """
    token_bytes = {i:bytes([i]) for i in range(256)}

    seqs = [list(s.encode("utf-8")) for s in corpus]

    merges = []
    vocab = []
    next_id = 256

    while next_id < vocab_size:
        counts = {}
        for seq in seqs :
            for j in range(len(seq)-1):
                pair = (seq[j], seq[j+1])
                counts[pair] = counts.get(pair,0) +1
        if not counts:
            break

        best = max(counts, key = lambda p:(counts[p], token_bytes[p[0]], token_bytes[p[1]]),)
        left, right = best
        new_id = next_id
        token_bytes[new_id] = token_bytes[left] + token_bytes[right]

        new_seqs = []
        for seq in seqs:
            out = []
            j = 0
            while j < len(seq):
                if j+1 < len(seq) and seq[j]==left and seq[j+1]==right:
                    out.append(new_id)
                    j+=2
                else:
                    out.append(seq[j])
                    j+=1
            new_seqs.append(out)
        seqs = new_seqs

        merges.append([left, right, new_id])
        vocab.append([new_id, list(token_bytes[new_id])])
        next_id+=1
    return {"vocab":vocab, "merges":merges}
                        
                
