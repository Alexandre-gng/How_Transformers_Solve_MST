# How Transformers Solve the Minimum Spanning Tree Problem

This project trains a Prefix-LM Transformer to predict a minimum spanning tree
(MST) from a serialized weighted graph, with a focus on mechanistic
interpretability.

## Training

The training entry point is `src/main.py`. It defaults to a maximum of 500
epochs, selects CUDA when available, shuffles training examples, and generates
a fresh deterministic node relabeling and weight assignment for each training
graph on each epoch. Validation and test examples remain fixed.

```powershell
python src\main.py
```

Set `TRAIN_DEVICE=cuda` to require a GPU; training exits with an explicit error
if CUDA is unavailable. `TRAIN_DEVICE=cpu` forces CPU. Set
`TRAIN_NUM_WORKERS=0` to disable DataLoader worker processes when diagnosing a
first-batch stall; otherwise the runner chooses a default based on the device.
To continue from a local checkpoint, set `RESUME_FROM` to the path of `last.pt`,
for example:

```powershell
$env:RESUME_FROM = "models\mst_prefixlm\last.pt"
python src\main.py
```

For mounted persistent volumes, set `CHECKPOINT_DIR` before starting. Set
`DATASET_DIR` to override the dataset location.

MLflow stores its SQLite database in `mlruns/mlflow.db` when running locally.
Set `MLFLOW_DIR` to choose another local directory. In Colab, run
[`src/main.ipynb`](src/main.ipynb) from top to bottom. It mounts Google Drive,
stores `mlflow.db`, MLflow artifacts, and checkpoints there, starts a local
tracking server, and exposes the UI through an authenticated ngrok tunnel.
The notebook clones this repository into Colab's temporary disk; training
outputs remain under `MyDrive/mlflow` and `MyDrive/mst_prefixlm`.

Before starting the notebook, add `NGROK_AUTHTOKEN` (your ngrok token) and
`MLFLOW_TUNNEL_AUTH` (a private `username:password` pair) in Colab's **Secrets**
panel and allow notebook access to both. The printed ngrok URL opens the MLflow
UI; enter the configured username and password when prompted. The training
script itself only configures the MLflow tracking URI: local runs use SQLite,
while the Colab notebook supplies the URI of its Drive-backed MLflow server.
For a custom Drive location, edit `MLFLOW_DIR` in the notebook before starting
the server.

Training checkpoints also store the MLflow tracking URI. When resuming, the
saved URI is used unless `MLFLOW_TRACKING_URI` or `MLFLOW_DIR` is set in the
current environment. Checkpoints created before this setting was added continue
to use the current environment or the default tracking location.

Training writes an atomic `last.pt` checkpoint every epoch and a `best.pt`
checkpoint selected by validation loss under `models/mst_prefixlm`. MLflow
records token-level metrics each epoch, generated-MST validation samples every
five epochs, checkpoints at the best epoch and every ten epochs, and a final
test evaluation, as well as MLflow system metrics. It also stores attention
maps and selected residual/MLP activations for up to eight fixed validation
examples at the best epoch and every ten epochs. Set
`interpretability_capture_every` to `0` to disable these captures without
changing training. The default early-stopping patience is 50 epochs; configure
it through the `run_training` parameter dictionary in a notebook or script.

The runner currently targets one CPU or CUDA device; it does not implement
multi-GPU distributed training.

The notebook `src/main.ipynb` calls the same `run_training` entry point. Its
parameter cell can be edited before starting a run.

After training, `interpretability/inference.py` loads `best.pt` and exposes
attention maps and layer activations for a validation graph. Run it from the
`src` directory with `python -m interpretability.inference`; set
`MODEL_CHECKPOINT_PATH` to select another current-format checkpoint.

## Evaluation and interpretability

Evaluation reports token loss/accuracy and, on a fixed sample, generated-tree
validity and optimality, also grouped by node and edge counts. Optimality is
based on total edge weight, so any minimum-weight tree is accepted even when
several MSTs tie. The supervised target remains one deterministic reference
MST.

To collect internal model signals:

```python
logits, trace = model(
    input_ids,
    prefix_len,
    padding_mask,
    return_intermediates=True,
)
attention_by_layer = trace["attention"]       # (batch, heads, query, key)
attention_outputs = trace["attention_output"]
mlp_activations = trace["mlp_activation"]
mlp_outputs = trace["mlp_output"]
residual_after_attention = trace["residual_after_attention"]
residual_streams = trace["residual_stream"]
final_hidden = trace["hidden"]
```

Trace collection is opt-in because it retains intermediate tensors and uses
additional memory. For attribution or causal claims, combine attention
visualizations with interventions such as head ablation.

## Background and State-of-the-art

Several research studies have already focused on understanding AI reasoning; this subfield is gaining increasing importance as it is crucial for the development of reliable models. 

Thus, the scientific community has so far focused on understanding AI for the following problems:
- Les additions et soustractions modulaires
- Les multiplications [Qiu et al., 2024]
- La recherche du chemin le plus court [Cohen et al., 2025]
- Le problème du voyageur de commerce [Narad et al., 2025]

The last two are problems on graphs; they represent the two best-known problems in this field. After extensive research on Google Scholar (a scientific article search engine), the study of AI models trained on trees in graphs has not yet been done.

Selected references:
- *Spectral Journey: How Transformers Predict the Shortest Path*, Cohen et al.
- *Mechanistic Interpretability for Neural TSP Solvers*, Narad et al.
- *Sparse Autoencoders Find Highly Interpretable Features in Language Models*,
  Cunningham et al.
- *Dissecting Multiplication in Transformers: Insights into LLMs*, Qui et al.