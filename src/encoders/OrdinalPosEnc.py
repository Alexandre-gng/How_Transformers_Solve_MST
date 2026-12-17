import torch
import torch.nn as nn


class OrdinalWeightEmbedding(nn.Module):
    """
    Additive embedding for weights: embedding(w) is the sum of u_0..u_w.
    u_k is a learnable vector for each weight k, and u_0 is a zero vector.
    This allows the model to learn a representation for each weight that is sensitive to the ordinal nature of the weights, while also allowing for a shared representation across weights.
    """
    def __init__(self, w_max, d_model):
        """
        Args:
            w_max (int): Maximum weight value (inclusive).
            d_model (int): Dimension of the embedding vectors.
        """
        super().__init__()
        self.inc = nn.Parameter(torch.randn(w_max + 1, d_model) * 0.02)

    def forward(self, weights):
        """
        Forward pass of the OrdinalWeightEmbedding.

        Args:
            weights (torch.Tensor): Tensor of shape (batch_size, seq_len) containing the weights
        Returns:
            torch.Tensor: Tensor of shape (batch_size, seq_len, d_model) containing the embeddings for the weights
        """
        table = torch.cumsum(self.inc, dim=0)
        embeddings = table[weights]
        return embeddings * (weights > 0).unsqueeze(-1)