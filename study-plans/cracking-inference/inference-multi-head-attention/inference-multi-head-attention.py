import torch

def multi_head_attention(
    hidden_states: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    w_o: torch.Tensor,
    num_heads: int,
    causal: bool = False,
) -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as hidden_states.
    """
    B, S, D = hidden_states.shape
    h = num_heads
    d = D//h

    x = hidden_states.to(torch.float32)
    q = x @ w_q.to(torch.float32)
    k = x@w_k.to(torch.float32)
    v = x@w_v.to(torch.float32)

    def split_heads(t):
        return t.reshape(B,S,h,d).transpose(1,2)
    q, k, v = split_heads(q), split_heads(k), split_heads(v)

    scores = q @k.transpose(-2,-1) / math.sqrt(d)
    if causal:
        future = torch.triu(
            torch.ones(S, S, dtype= torch.bool, device=scores.device),diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))

    attn = torch.softmax(scores, dim=-1)
    heads = attn @v

    concat = heads.transpose(1,2).reshape(B,S,D)
    out = concat @w_o.to(torch.float32)
    return out.to(torch.float32)
        
