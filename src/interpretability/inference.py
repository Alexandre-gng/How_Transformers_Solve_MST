import os
from pathlib import Path

import torch

from dataset.GraphDataset import ALPHABET, GraphDataset
from transformer.PrefixLM import PAD_ID, PrefixLMTransformer
from transformer.TrainPrefixLM import generate, tokens_to_indices


ROOT = Path(__file__).resolve().parents[2]
checkpoint_path = Path(
    os.environ.get(
        "MODEL_CHECKPOINT_PATH",
        str(ROOT / "models" / "mst_prefixlm" / "best.pt"),
    )
)
dataset_path = ROOT / "graphs" / "datasets" / "mini_dataset" / "val.npz"
if not checkpoint_path.is_file():
    raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

device_name = os.environ.get("TRAIN_DEVICE", "auto")
if device_name == "auto":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
else:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this runtime.")

checkpoint = torch.load(
    checkpoint_path,
    map_location=device,
    weights_only=False,
)
if checkpoint.get("format_version") != 1:
    raise ValueError(
        "This is a legacy weights-only checkpoint. Train with the current "
        "single-pass-per-layer architecture before interpreting its activations."
    )

model_config = checkpoint["model_config"]
model = PrefixLMTransformer(
    vocab_size=model_config["vocab_size"],
    d_model=model_config["model_dim"],
    n_heads=model_config["n_heads"],
    n_layers=model_config["n_layers"],
    max_len=model_config["max_len"],
    ffn_dim=model_config["ffn_dim"],
    dropout=model_config["dropout"],
).to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

dataset_eval = GraphDataset(path=dataset_path, seed=43)
input_sequence = dataset_eval[0]
separator = input_sequence.index("<sep>")
input_ids = torch.tensor(
    tokens_to_indices(input_sequence, ALPHABET),
    dtype=torch.long,
    device=device,
).unsqueeze(0)
prefix_len = torch.tensor([separator + 1], dtype=torch.long, device=device)
padding_mask = input_ids != PAD_ID

with torch.no_grad():
    logits, trace = model(
        input_ids,
        prefix_len,
        padding_mask,
        return_intermediates=True,
    )

_, generated_tokens = generate(
    model,
    input_sequence[: separator + 1],
    max_length=2 * (int(dataset_eval.n[0]) - 1) + 1,
    device=device,
)
print(f"Expected MST tokens: {input_sequence[separator + 1:-1]}")
print(f"Generated MST tokens: {generated_tokens}")
print(
    "Attention matrices by layer:",
    [tuple(layer_attention.shape) for layer_attention in trace["attention"]],
)
print(f"Logits shape: {tuple(logits.shape)}")
