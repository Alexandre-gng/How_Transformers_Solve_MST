import torch
import torch.nn as nn

from transformer.PrefixLMAttention import PrefixLMAttention
from encoders.OrdinalPosEnc import OrdinalWeightEmbedding
from encoders.EdgeStructEnc import EdgeStructureEmbedding

# [0, 9] nodes - <bos> beggining of sequence, <eos> end of sequence, 20 * <wk> edge with a value k, <sep> beginning of the correct output
alphabet = [ "<pad>", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", 
            "<bos>", "<eos>", 
            "<w1>", "<w2>", "<w3>", "<w4>", "<w5>", "<w6>", "<w7>", "<w8>", "<w9>", "<w10>", 
            "<w11>", "<w12>", "<w13>", "<w14>", "<w15>", "<w16>", "<w17>", "<w18>", "<w19>", "<w20>", 
            "<sep>"] # <sep> beginning of the correct output
PAD_ID = alphabet.index("<pad>")
SEP_ID = alphabet.index("<sep>")
"""
Example of usage (probably false correct tree, but it is just an example):
<bos> 0 1 <w7> 1 2 <w3> 2 3 <w17> 3 4 <w2> 2 4 <w10> <sep> 0 1 2 3 4 3 2 <eos>
"""


class PrefixLMTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=2, max_len=128, ffn_dim=512, dropout=0.1):
        super().__init__()
        
        self.model_dim = d_model
        self.n_layers = n_layers
        self.ffn_dim = ffn_dim
        self.n_heads = n_heads
        self.max_len = max_len
        self.vocab_size = vocab_size
        self.dropout_rate = dropout

        self.token_emb = torch.nn.Embedding(vocab_size, d_model)
        self.ordinal_pos_emb = OrdinalWeightEmbedding(20, d_model)
        self.edge_structure_emb = EdgeStructureEmbedding(d_model)
        weight_values_by_token = torch.zeros(vocab_size, dtype=torch.long)
        for weight in range(1, 21):
            token_id = alphabet.index(f"<w{weight}>")
            if token_id < vocab_size:
                weight_values_by_token[token_id] = weight
        self.register_buffer(
            "_weight_values_by_token", weight_values_by_token, persistent=False
        )
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Attn layer
        self.attention_layers = nn.ModuleList(
            [PrefixLMAttention(d_model, n_heads) for _ in range(n_layers)]
        )

        # Feedforward layer
        self.ffn_layers = nn.ModuleList(
            [nn.Sequential(
                nn.Linear(d_model, ffn_dim),
                nn.ReLU(),
                nn.Linear(ffn_dim, d_model)
            ) for _ in range(n_layers)]
        )

        # Last layer normalization
        self.final_layer_norm = nn.LayerNorm(d_model)

        # Projection to vocab size for output logits
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, x, prefix_len, padding_mask=None, return_intermediates=False):
        """
        Forward pass of the PrefixLMTransformer.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len).
            prefix_len (int): Length of the prefix for masking in attention.
            return_intermediates (bool): Whether to return attention and layer activations.
        Returns:
            torch.Tensor: Logits, optionally paired with an intermediate trace.
        """
        # x: (batch_size, seq_len)
        token_ids = x
        x = self.token_emb(token_ids)
        weights = self._weight_values_by_token[token_ids]
        x = x + self.ordinal_pos_emb(weights)
        x = self.edge_structure_emb(token_ids, x, SEP_ID)
        intermediates = None
        if return_intermediates:
            intermediates = {
                "attention": [],
                "attention_output": [],
                "residual_after_attention": [],
                "mlp_activation": [],
                "mlp_output": [],
                "residual_stream": [],
            }

        # Apply attention and feedforward layers
        for attn_layer, ffn_layer in zip(self.attention_layers, self.ffn_layers):
            if return_intermediates:  
                attention_output, attention = attn_layer(
                    x, prefix_len, padding_mask, return_attention=True
                )
                intermediates["attention"].append(attention)
                intermediates["attention_output"].append(attention_output)
            else:
                attention_output = attn_layer(x, prefix_len, padding_mask)

            x = self.layer_norm(x + self.dropout(attention_output))
            if return_intermediates:
                mlp_activation = ffn_layer[1](ffn_layer[0](x))
                mlp_output = ffn_layer[2](mlp_activation)
                intermediates["residual_after_attention"].append(x)
                intermediates["mlp_activation"].append(mlp_activation)
                intermediates["mlp_output"].append(mlp_output)
            else:
                mlp_output = ffn_layer(x)
            x = self.layer_norm(x + self.dropout(mlp_output))
            if return_intermediates:
                intermediates["residual_stream"].append(x)

        # Final layer normalization
        hidden = self.final_layer_norm(x)
        # Project to vocab size for output logits
        logits = self.lm_head(hidden)

        if return_intermediates:
            intermediates["hidden"] = hidden
            return logits, intermediates
        return logits  # (batch_size, seq_len, vocab_size)

    def generate(self, src, max_length=128):
        """
        Generate a sequence of tokens using the trained model.

        Args:
            src (torch.Tensor): The input tensor containing the source sequence.
            max_length (int): The maximum length of the generated sequence.
        Returns:
            torch.Tensor: The generated sequence of tokens.
        """
        was_training = self.training
        self.eval()
        try:
            return self._generate(src, max_length)
        finally:
            self.train(was_training)

    @torch.no_grad()
    def _generate(self, src, max_length):
        if src.ndim != 2:
            raise ValueError("src must have shape (batch_size, seq_len).")
        generated_sequence = src.clone()
        separator_positions = (src == SEP_ID).nonzero(as_tuple=False)

        separator_counts = torch.bincount(
            separator_positions[:, 0], minlength=src.shape[0]
        )
        if not torch.all(separator_counts == 1):
            raise ValueError("Every sequence must contain exactly one <sep> token.")
        prefix_len = torch.zeros(src.shape[0], dtype=torch.long, device=src.device)
        prefix_len[separator_positions[:, 0]] = separator_positions[:, 1] + 1
        next_positions = prefix_len - 1
        finished = torch.zeros(src.shape[0], dtype=torch.bool, device=src.device)
        eos_id = alphabet.index("<eos>")
        
        for _ in range(max_length):
            padding_mask = generated_sequence != PAD_ID
            logits = self.forward(generated_sequence, prefix_len, padding_mask)
            rows = torch.arange(src.shape[0], device=src.device)
            next_token_logits = logits[rows, next_positions]
            next_token = torch.multinomial(
                torch.softmax(next_token_logits, dim=-1), num_samples=1
            )
            next_token = torch.where(
                finished.unsqueeze(1),
                torch.full_like(next_token, PAD_ID),
                next_token,
            )
            generated_sequence = torch.cat((generated_sequence, next_token), dim=1)
            finished |= next_token.squeeze(1) == eos_id
            if finished.all():
                break
            next_positions = torch.full_like(next_positions, generated_sequence.shape[1] - 1)
        return generated_sequence

    def compute_loss(self, logits, targets):
        """
        Compute the cross-entropy loss between the predicted logits and the target sequence.
        Only one comparison because of the considered "unique" right MST.
        Args:
            logits (torch.Tensor): The predicted logits.
            targets (torch.Tensor): The target sequence.
        Returns:
            torch.Tensor: The computed loss.
        """
        # logits: (batch_size, seq_len, vocab_size)
        # targets: (batch_size, seq_len, list of targets)
        loss_fn = nn.CrossEntropyLoss()
        # Reshape logits and targets for loss computation
        logits = logits.view(-1, self.vocab_size)  # (batch_size * seq_len, vocab_size)
        targets = targets.view(-1)  # (batch_size * seq_len)
        loss = loss_fn(logits, targets)
        return loss