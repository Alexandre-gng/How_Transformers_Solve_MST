import torch
import torch.nn as nn

class EdgeStructureEmbedding(nn.Module):
    """
    Add one shared random vector to each three-token edge in the graph prefix. This vector is shared across all edges in the same graph, but different for different graphs. This allows the model to learn a representation for each edge that is sensitive to the structure of the graph, while also allowing for a shared representation across edges.
    """

    def __init__(self, d_model, std=0.02):
        """
        Args:
            d_model (int): Dimension of the embedding vectors.
            std (float): Standard deviation of the random vectors added to each edge.
        """
        super().__init__()
        self.d_model = d_model
        self.std = std

    def forward(self, token_ids, token_embeddings, separator_id):
        """
        Args:
            token_ids (torch.Tensor): IDs of the tokens in the input sequence.
            token_embeddings (torch.Tensor): Embeddings of the tokens in the input sequence.
            separator_id (int): ID of the separator token.

        Returns:
            torch.Tensor: Updated token embeddings with edge structure information.
        """
        batch_size, seq_len = token_ids.shape
        if seq_len < 2:
            return token_embeddings

        positions = torch.arange(seq_len, device=token_ids.device)
        separator_mask = token_ids == separator_id
        separator_positions = torch.where(
            separator_mask, positions.unsqueeze(0), seq_len
        ).amin(dim=1)
        separator_positions = torch.where(
            separator_mask.any(dim=1), separator_positions, 0
        )

        edge_token_count = ((separator_positions - 1).clamp_min(0) // 3) * 3
        edge_end_positions = 1 + edge_token_count
        # Create a mask for tokens that are part of an edge (between the first token and the separator)
        edge_mask = (
            (positions.unsqueeze(0) >= 1)
            & (positions.unsqueeze(0) < edge_end_positions.unsqueeze(1))
        )
        max_groups = (seq_len + 1) // 3
        if max_groups == 0:
            return token_embeddings

        # Create a random vector for each group of three tokens and add it to the token embeddings
        group_vectors = torch.randn(
            batch_size,
            max_groups,
            self.d_model,
            device=token_embeddings.device,
            dtype=token_embeddings.dtype,
        ) * self.std
        group_indices = ((positions - 1).clamp_min(0) // 3)
        group_indices = group_indices.unsqueeze(0).expand(batch_size, -1)
        token_vectors = group_vectors.gather(
            1,
            group_indices.unsqueeze(-1).expand(-1, -1, self.d_model),
        )
        token_vectors = token_vectors * edge_mask.unsqueeze(-1)
        return token_embeddings + token_vectors