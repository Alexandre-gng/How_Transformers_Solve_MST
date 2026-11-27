
import torch
import torch.nn as nn

class PrefixLMAttention(nn.Module):
    """Multi-head attention with prefix LM masking."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        if n_heads < 1 or d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by a positive n_heads.")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x, prefix_len, padding_mask=None, return_attention=False):
        batch_size, seq_len, _ = x.shape

        # project Q, K and V
        q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        k = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.head_dim)
        v = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.head_dim)

        # transpose for attention: (batch, heads, seq, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Compute attention score
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)

        if isinstance(prefix_len, int):
            prefix_len = torch.full(
                (batch_size,), prefix_len, dtype=torch.long, device=x.device
            )
        else:
            prefix_len = prefix_len.to(device=x.device, dtype=torch.long)

        positions = torch.arange(seq_len, device=x.device)
        query_positions = positions.view(1, seq_len, 1)
        key_positions = positions.view(1, 1, seq_len)
        prefix_lengths = prefix_len.view(batch_size, 1, 1)

        prefix_mask = (
            (query_positions < prefix_lengths)
            & (key_positions < prefix_lengths)
        )
        causal_mask = key_positions <= query_positions
        mask = torch.where(
            query_positions < prefix_lengths, prefix_mask, causal_mask
        )

        if padding_mask is not None:
            mask = mask & padding_mask.to(device=x.device).view(
                batch_size, 1, seq_len
            )

        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))
        
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)

        # transpose back and reshape
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        out = self.out_proj(out)
        if return_attention:
            return out, attn
        return out
        