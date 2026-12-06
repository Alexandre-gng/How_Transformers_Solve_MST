import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen
from pathlib import Path

from pyngrok import ngrok, conf
import getpass

import mlflow
import numpy as np
import torch
import torch.nn as nn
from mlflow.models import ModelSignature
from mlflow.types.schema import Schema, TensorSpec

from dataset.GraphDataset import ALPHABET, GraphDataset, collate_fn
from transformer.PrefixLM import PAD_ID, SEP_ID, PrefixLMTransformer
from transformer.TrainPrefixLM import (
    evaluate,
    evaluate_generated_msts,
    train_n_epochs,
)


ROOT = Path(__file__).resolve().parent.parent

_MLFLOW_SERVER_PROCESS = None
_MLFLOW_TUNNEL = None


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable in this runtime.")
    return device


def _is_colab_runtime():
    return "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules


def _start_colab_mlflow_tunnel():
    global _MLFLOW_SERVER_PROCESS, _MLFLOW_TUNNEL

    if _MLFLOW_SERVER_PROCESS is not None or _MLFLOW_TUNNEL is not None:
        if (
            _MLFLOW_SERVER_PROCESS is not None
            and _MLFLOW_SERVER_PROCESS.poll() is None
            and _MLFLOW_TUNNEL is not None
        ):
            return "http://127.0.0.1:5000", _MLFLOW_TUNNEL.public_url
        raise RuntimeError(
            "An earlier MLflow/Ngrok startup did not complete cleanly. "
            "Restart the Colab runtime before trying again."
        )

    ngrok_token = os.environ.get("NGROK_AUTHTOKEN")
    if not ngrok_token:
        raise ValueError(
            "Add NGROK_AUTHTOKEN to Colab Secrets before starting MLflow."
        )
    tunnel_auth = os.environ.get("MLFLOW_TUNNEL_AUTH")
    auth_user, auth_separator, auth_password = (tunnel_auth or "").partition(":")
    if not auth_separator or not auth_user or not auth_password:
        raise ValueError(
            "Add MLFLOW_TUNNEL_AUTH as 'username:password' to Colab Secrets "
            "to protect the public MLflow UI."
        )

    from pyngrok import conf, ngrok

    tracking_dir = ROOT / "mlruns" / "colab"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = tracking_dir / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = "http://127.0.0.1:5000"
    backend_store_uri = f"sqlite:///{(tracking_dir / 'mlflow.db').as_posix()}"
    try:
        pyngrok_config = conf.PyngrokConfig(auth_token=ngrok_token)
        _MLFLOW_TUNNEL = ngrok.connect(
            "5000",
            auth=tunnel_auth,
            pyngrok_config=pyngrok_config,
        )
    except Exception as error:
        raise RuntimeError("Could not create the authenticated MLflow tunnel.") from error

    allowed_hosts = ",".join(
        (
            "127.0.0.1:5000",
            "localhost:5000",
            urlsplit(_MLFLOW_TUNNEL.public_url).netloc,
        )
    )
    try:
        _MLFLOW_SERVER_PROCESS = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "mlflow",
                "server",
                "--host",
                "127.0.0.1",
                "--port",
                "5000",
                "--workers",
                "1",
                "--backend-store-uri",
                backend_store_uri,
                "--artifacts-destination",
                str(artifact_dir.resolve()),
                "--allowed-hosts",
                allowed_hosts,
            ]
        )

        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if _MLFLOW_SERVER_PROCESS.poll() is not None:
                raise RuntimeError(
                    "The MLflow tracking server exited before becoming ready "
                    f"(exit code {_MLFLOW_SERVER_PROCESS.returncode})."
                )
            try:
                with urlopen(f"{tracking_uri}/health", timeout=1):
                    break
            except (URLError, TimeoutError):
                time.sleep(1)
        else:
            raise TimeoutError("The MLflow tracking server did not become ready.")
    except Exception:
        if (
            _MLFLOW_SERVER_PROCESS is not None
            and _MLFLOW_SERVER_PROCESS.poll() is None
        ):
            _MLFLOW_SERVER_PROCESS.terminate()
            _MLFLOW_SERVER_PROCESS.wait()
        _MLFLOW_SERVER_PROCESS = None
        ngrok.disconnect(_MLFLOW_TUNNEL.public_url)
        _MLFLOW_TUNNEL = None
        raise

    print(f"MLflow UI (requires the configured login): {_MLFLOW_TUNNEL.public_url}")
    print(f"MLflow tracking URI (inside Colab): {tracking_uri}")
    return tracking_uri, _MLFLOW_TUNNEL.public_url


def run_training(overrides=None):
    resume_from = os.environ.get("RESUME_FROM")
    default_checkpoint_dir = (
        Path(resume_from).parent
        if resume_from and "CHECKPOINT_DIR" not in os.environ
        else ROOT / "models" / "mst_prefixlm"
    )
    params = {
        "d_model": 128, # 256
        "n_heads": 4,
        "n_layers": 2, 
        "max_len": 128,
        "ffn_dim": 512, # 1024
        "dropout": 0.1, 
        "batch_size": 32,
        "learning_rate": 0.001,
        "n_epochs": 1000,
        "seed": 42, 
        "n_train": 100000, # 100000
        "n_test": 20000, # 20000
        "n_val": 2500, # 2500
        "k_msts": 3, # 3
        "num_workers": None,
        "checkpoint_artifact_every": 10,
        "generation_eval_every": 5,
        "generation_eval_samples": 128, 
        "interpretability_capture_every": 10, # Capture activations every N epochs for interpretability analysis
        "interpretability_examples": 8, # Number of examples to capture for interpretability analysis
        "test_generation_samples": 256,
        "early_stopping_patience": None,
        "resample_train_each_epoch": True,
        "dataset_dir": os.environ.get(
            "DATASET_DIR",
            str(ROOT / "graphs" / "datasets" / "data_100k_20k_2500"),
        ),
        "checkpoint_dir": os.environ.get(
            "CHECKPOINT_DIR", str(default_checkpoint_dir)
        ),
    }
    if overrides:
        params.update(overrides)
    if params["n_epochs"] < 1:
        raise ValueError("n_epochs must be positive.")
    if params["early_stopping_patience"] is not None and (
        params["early_stopping_patience"] < 1
    ):
        raise ValueError("early_stopping_patience must be positive or None.")
    
    seed = int(params["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = _resolve_device(os.environ.get("TRAIN_DEVICE", "auto"))
    if params["num_workers"] is None:
        params["num_workers"] = 2 if device.type == "cuda" else 0
    params["device"] = str(device)
    if device.type == "cuda":
        params["gpu_name"] = torch.cuda.get_device_name(device)
    print(f"Device: {device}")

    
    """
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    elif _is_colab_runtime():
        tracking_uri, _ = _start_colab_mlflow_tunnel()
        mlflow.set_tracking_uri(tracking_uri)
    else:
        tracking_uri = (ROOT / "mlruns").resolve().as_uri()
        mlflow.set_tracking_uri(tracking_uri)
    """
    
    MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
    tracking_uri = MLFLOW_TRACKING_URI
    subprocess.Popen(["mlflow", "ui", "--backend-store-uri", MLFLOW_TRACKING_URI, "--port", "5000"])
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    print(f"MLflow tracking URI: {tracking_uri}")
    mlflow.set_experiment("PrefixLM_MST_1000_epochs")
    print(f"Mlflow experiment set")
    print("Enter your authtoken, which can be copied from https://dashboard.ngrok.com/auth")
    conf.get_default().auth_token = getpass.getpass()
    # Expose the MLflow UI on port 5000
    port = 5000
    public_url = ngrok.connect(port).public_url
    print(f' * ngrok tunnel "{public_url}" -> "http://127.0.0.1:{port}"')

    dataset_dir = Path(params["dataset_dir"])
    train_path = dataset_dir / "train.npz"
    val_path = dataset_dir / "val.npz"
    test_path = dataset_dir / "test.npz"
    meta_path = dataset_dir / "meta.json"
    for path in (train_path, val_path, test_path, meta_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required dataset file not found: {path}")

    dataset_train = GraphDataset(
        path=train_path,
        seed=seed,
        resample_each_epoch=params["resample_train_each_epoch"],
        k=params["k_msts"],
    )
    dataset_val = GraphDataset(path=val_path, seed=seed + 1, resample_each_epoch=False, k=params["k_msts"])
    dataset_test = GraphDataset(path=test_path, seed=seed + 2, resample_each_epoch=False, k=params["k_msts"])
    params["actual_train_examples"] = len(dataset_train)
    params["actual_validation_examples"] = len(dataset_val)
    params["actual_test_examples"] = len(dataset_test)
    print(f"Dataset sizes - Train: {len(dataset_train)}, Validation: {len(dataset_val)}, Test: {len(dataset_test)}")
    loader_generator = torch.Generator().manual_seed(seed)
    loader_options = {
        "batch_size": params["batch_size"],
        "collate_fn": collate_fn,
        "num_workers": params["num_workers"],
        "pin_memory": device.type == "cuda",
    }
    dataloader_train = torch.utils.data.DataLoader(
        dataset_train,
        shuffle=True,
        generator=loader_generator,
        **loader_options,
    )
    evaluation_loader_options = {
        **loader_options,
        "num_workers": 0,
    }
    dataloader_val = torch.utils.data.DataLoader(
        dataset_val, shuffle=False, **evaluation_loader_options
    )
    dataloader_test = torch.utils.data.DataLoader(
        dataset_test, shuffle=False, **evaluation_loader_options
    )
    print(f"Dataloaders created - Train: {len(dataloader_train)}, Validation: {len(dataloader_val)}, Test: {len(dataloader_test)}")
    print(f"Model parameters: {params}")
    model = PrefixLMTransformer(
        vocab_size=len(ALPHABET),
        d_model=params["d_model"],
        n_heads=params["n_heads"],
        n_layers=params["n_layers"],
        max_len=params["max_len"],
        ffn_dim=params["ffn_dim"],
        dropout=params["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["learning_rate"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=10
    )
    criterion = nn.CrossEntropyLoss()
    checkpoint_dir = Path(params["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    print("mlflow start_run")
    with mlflow.start_run(
        run_name="PrefixLM_Transformer_MST",
        log_system_metrics=True,
    ):
        mlflow.log_params(params)
        mlflow.set_tags(
            {
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "mlflow_version": mlflow.__version__,
                "python_version": os.sys.version.split()[0],
                "platform": platform.platform(),
                "cuda_runtime_version": torch.version.cuda or "unavailable",
                "device": str(device),
                "resumed_from_checkpoint": str(resume_from is not None).lower(),
            }
        )
        mlflow.log_param("train_dataset_sha256", _sha256(train_path))
        mlflow.log_param("validation_dataset_sha256", _sha256(val_path))
        mlflow.log_param("test_dataset_sha256", _sha256(test_path))
        mlflow.log_artifact(str(meta_path), artifact_path="dataset")

        model = train_n_epochs(
            model,
            optimizer,
            criterion,
            dataloader_train=dataloader_train,
            dataloader_eval=dataloader_val,
            device=device,
            n_epochs=params["n_epochs"],
            path_save_model=checkpoint_dir,
            scheduler=scheduler,
            resume_from=resume_from,
            checkpoint_artifact_every=params["checkpoint_artifact_every"],
            generation_eval_every=params["generation_eval_every"],
            generation_eval_samples=params["generation_eval_samples"],
            interpretability_capture_every=params[
                "interpretability_capture_every"
            ],
            interpretability_examples=params["interpretability_examples"],
            early_stopping_patience=params["early_stopping_patience"],
        )

        test_loss, test_accuracy, test_f1, _ = evaluate(
            model, criterion, dataloader_test, device
        )
        generation_metrics, generation_records = evaluate_generated_msts(
            model,
            dataloader_test,
            device,
            max_examples=params["test_generation_samples"],
        )
        test_metrics = {
            "test_loss": test_loss,
            "test_token_accuracy": test_accuracy,
            "test_token_f1": test_f1,
            "test_valid_tree_rate": generation_metrics["valid_tree_rate"],
            "test_optimal_tree_rate": generation_metrics["optimal_tree_rate"],
            "test_exact_sequence_rate": generation_metrics["exact_sequence_rate"],
            "test_matches_any_mst_rate": generation_metrics[
                "matches_any_mst_rate"
            ],
        }
        for group_name in ("by_node_count", "by_edge_count"):
            for group, group_metrics in generation_metrics[group_name].items():
                for metric_name, value in group_metrics.items():
                    if metric_name != "examples":
                        test_metrics[
                            f"test_{group_name}_{group}_{metric_name}"
                        ] = value
        mlflow.log_metrics(test_metrics, step=params["n_epochs"])
        test_report_path = checkpoint_dir / "test_generation.json"
        with test_report_path.open("w", encoding="utf-8") as report_file:
            json.dump(generation_records, report_file, indent=2)
        mlflow.log_artifact(str(test_report_path), artifact_path="test_evaluation")

        sample = collate_fn([dataset_test[0]])
        separator_positions = (sample == SEP_ID).nonzero(as_tuple=False)
        if separator_positions.shape[0] != 1:
            raise ValueError("The model input example must contain exactly one <sep>.")
        prefix_len = torch.tensor(
            [separator_positions[0, 1].item() + 1], dtype=torch.long
        )
        padding_mask = sample != PAD_ID
        signature = ModelSignature(
            inputs=Schema(
                [
                    TensorSpec(
                        np.dtype("int64"),
                        shape=(-1, -1),
                        name="input_ids",
                    ),
                    TensorSpec(
                        np.dtype("int64"),
                        shape=(-1,),
                        name="prefix_len",
                    ),
                    TensorSpec(
                        np.dtype("bool"),
                        shape=(-1, -1),
                        name="padding_mask",
                    ),
                ]
            ),
            outputs=Schema(
                [
                    TensorSpec(
                        np.dtype("float32"),
                        shape=(-1, -1, len(ALPHABET)),
                        name="logits",
                    )
                ]
            ),
        )
        mlflow.pytorch.log_model(
            model,
            name="PrefixLMTransformer",
            signature=signature,
            input_example=(
                sample.numpy(),
                prefix_len.numpy(),
                padding_mask.numpy(),
            ),
            params=params,
        )
    return model


if __name__ == "__main__":
    run_training()
