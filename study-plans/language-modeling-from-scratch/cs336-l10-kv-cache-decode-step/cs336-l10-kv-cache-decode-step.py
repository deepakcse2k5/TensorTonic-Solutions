import torch 
import math

def kv_cache_decode_step(
    query: torch.Tensor, new_key: torch.Tensor, new_value: torch.Tensor,
    key_cache: torch.Tensor, value_cache: torch.Tensor,
    num_query_heads: int, num_kv_heads: int,
) -> dict:
    """
    Returns a dict of tensors: output, new_key_cache, new_value_cache.
    """
    in_dtype = query.dtype
    compute_dtype = torch.float64 if in_dtype==torch.float64 else torch.float32

    B, Hq, D = query.shape
    Hkv = num_kv_heads
    G = num_query_heads // num_kv_heads

    new_key_cache = torch.cat([key_cache, new_key.unsqueeze(2)], dim=2)
    new_value_cache = torch.cat([value_cache, new_value.unsqueeze(2)], dim=2)

    q = query.to(compute_dtype).reshape(B,Hkv,G,D)
    k = new_key_cache.to(compute_dtype)
    v = new_value_cache.to(compute_dtype)

    scores = torch.matmul(q, k.transpose(-1,-2))/ math.sqrt(D)
    attn = torch.softmax(scores, dim=-1)
    out = torch.matmul(attn,v)

    output = out.reshape(B,Hq,D).to(in_dtype)

    return {
        "output": output,
        "new_key_cache": new_key_cache,
        "new_value_cache": new_value_cache,
    }
