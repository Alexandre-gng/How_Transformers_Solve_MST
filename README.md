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
if CUDA is unavailable. `TRAIN_DEVICE=cpu` forces CPU. To continue from a local
checkpoint, set `RESUME_FROM` to the path of `last.pt`, for example:

```powershell
$env:RESUME_FROM = "models\mst_prefixlm\last.pt"
python src\main.py
```

For mounted persistent volumes, set `CHECKPOINT_DIR` before starting. Set
`DATASET_DIR` to override the dataset location.

For remote tracking, set `MLFLOW_TRACKING_URI` to the tracking server configured
with a durable artifact store. Without it, MLflow uses its local default
tracking and artifact locations, which may be ephemeral on hosted GPU machines.
Keep the checkpoint directory on persistent storage as well.

For training in Colab Pro+, set `isColabPro` to `True` in the
`run_training` parameter dictionary to start a local MLflow server in Colab and
expose its UI through an authenticated ngrok tunnel. `NGROK_AUTHTOKEN` lets
pyngrok create the tunnel; get it from your ngrok account dashboard.
`MLFLOW_TUNNEL_AUTH` is a separate `username:password` pair that protects the
public tunnel, so the ngrok URL alone is not enough to access the UI.

In Colab, open the **Secrets** panel (key icon), add secrets named
`NGROK_AUTHTOKEN` and `MLFLOW_TUNNEL_AUTH`, and enable notebook access for both.
Install the project requirements if needed, then load the secrets and enable
tunneling in the notebook's training parameter cell:

```python
import os
from google.colab import userdata

os.environ["NGROK_AUTHTOKEN"] = userdata.get("NGROK_AUTHTOKEN")
os.environ["MLFLOW_TUNNEL_AUTH"] = userdata.get("MLFLOW_TUNNEL_AUTH")
training_params["isColabPro"] = True
```

The run prints the ngrok URL; open it in your local browser and enter the
`MLFLOW_TUNNEL_AUTH` credentials when prompted. The tunnel is available while
the Colab runtime is running. If `MLFLOW_TRACKING_URI` is set, it takes
precedence and this tunnel is not started.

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

## Background

Selected references:

- *Spectral Journey: How Transformers Predict the Shortest Path*, Cohen et al.
- *Mechanistic Interpretability for Neural TSP Solvers*, Narad et al.
- *Sparse Autoencoders Find Highly Interpretable Features in Language Models*,
  Cunningham et al.
