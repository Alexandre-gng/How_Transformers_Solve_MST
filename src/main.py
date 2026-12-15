import hashlib
import json
import math
import os
import platform
import random
import sys
from pathlib import Path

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
from transformer.MSTAccuracyPlots import (
    log_edge_presence_heatmap,
    log_mst_accuracy_plots,
)


ROOT = Path(__file__).resolve().parent.parent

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


def _configure_mlflow(checkpoint_tracking_uri=None):
    """Use a supplied tracking server, or a local SQLite database by default."""
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        tracking_dir = os.environ.get("MLFLOW_DIR")
        if tracking_dir:
            tracking_dir = Path(tracking_dir).expanduser()
        elif checkpoint_tracking_uri:
            tracking_uri = checkpoint_tracking_uri
        elif (
            "COLAB_RELEASE_TAG" in os.environ
            or "google.colab" in sys.modules
        ):
            drive_root = Path("/content/drive/MyDrive")
            if not drive_root.is_dir():
                raise RuntimeError(
                    "Mount Google Drive in Colab before starting training."
                )
            tracking_dir = drive_root / "mlflow"
        else:
            tracking_dir = ROOT / "mlruns"

        if tracking_uri is None:
            tracking_dir.mkdir(parents=True, exist_ok=True)
            database_path = (tracking_dir / "mlflow.db").resolve()
            # Use an absolute SQLite path so Colab writes the database to Drive.
            tracking_uri = f"sqlite:///{database_path.as_posix()}"
            print(f"MLflow database: {database_path}")

    mlflow.set_tracking_uri(tracking_uri)
    print(f"MLflow tracking URI: {tracking_uri}")
    return tracking_uri

    print(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")

def run_training(params=None, path_model=None):
    parameter_overrides = params
    print(f"Root directory: {ROOT}")
    resume_from = path_model or os.environ.get("RESUME_FROM")
    default_checkpoint_dir = (
        Path(resume_from).parent
        if resume_from and "CHECKPOINT_DIR" not in os.environ
        else ROOT / "models" / "mst_prefixlm"
    )
    print(f"Default checkpoint directory: {default_checkpoint_dir}")
    params = {
        "d_model": 128, # 256
        "n_heads": 4,
        "n_layers": 2,
        "max_len": 128,
        "ffn_dim": 512, # 1024
        "dropout": 0, 
        "batch_size": 32,
        "learning_rate": 5e-4,
        "weight_decay": 1e-3,
        "n_epochs": 1000,
        "seed": 42, 
        "n_train": 100000, # 100000
        "n_test": 20000, # 20000
        "n_val": 0, # 2500
        "k_msts": 3, # 3
        "num_workers": None, # Automatically determined based on device type if None
        "checkpoint_artifact_every": 10,
        "generation_eval_every": 5,
        "generation_eval_samples": 128, # The number of samples to evaluate during generation evaluation
        "interpretability_capture_every": 10, # Capture activations every N epochs for interpretability analysis
        "interpretability_examples": 8, # Number of examples to capture for interpretability analysis
        "test_generation_samples": 256,
        "early_stopping_patience": None,
        "resample_train_each_epoch": True,
        "dataset_dir": os.environ.get(
            "DATASET_DIR",
            str(ROOT / "graphs" / "datasets" / "data_3_to_7_nodes"),
        ),
        "checkpoint_dir": os.environ.get(
            "CHECKPOINT_DIR", str(default_checkpoint_dir)
        ),
    }
    if parameter_overrides:
        params.update(parameter_overrides)

    model_weights = None
    checkpoint_path = None
    checkpoint_tracking_uri = None
    if resume_from is not None:
        checkpoint_path = Path(resume_from).expanduser()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint_path}"
            )
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if not isinstance(checkpoint, dict):
            raise ValueError("The model checkpoint must contain a state dictionary.")

        checkpoint_tracking_uri = checkpoint.get("mlflow_tracking_uri")
        if checkpoint_tracking_uri is not None and (
            not isinstance(checkpoint_tracking_uri, str)
            or not checkpoint_tracking_uri.strip()
        ):
            raise ValueError(
                "The checkpoint MLflow tracking URI must be a non-empty string."
            )

        saved_params = checkpoint.get("params")
        if isinstance(saved_params, dict):
            params.update(saved_params)
            if parameter_overrides:
                params.update(parameter_overrides)

        model_config = checkpoint.get("model_config")
        if isinstance(model_config, dict):
            if model_config.get("vocab_size", len(ALPHABET)) != len(ALPHABET):
                raise ValueError("The checkpoint vocabulary does not match.")
            for checkpoint_key, parameter_key in (
                ("model_dim", "d_model"),
                ("n_heads", "n_heads"),
                ("n_layers", "n_layers"),
                ("max_len", "max_len"),
                ("ffn_dim", "ffn_dim"),
                ("dropout", "dropout"),
            ):
                if checkpoint_key in model_config:
                    params[parameter_key] = model_config[checkpoint_key]

        if "format_version" in checkpoint:
            if checkpoint["format_version"] != 1:
                raise ValueError("Unsupported model checkpoint format.")
            resume_from = checkpoint_path
        else:
            model_weights = checkpoint.get(
                "model_state_dict", checkpoint.get("state_dict")
            )
            if model_weights is None and checkpoint and all(
                isinstance(value, torch.Tensor)
                for value in checkpoint.values()
            ):
                model_weights = checkpoint
            if model_weights is None:
                raise ValueError(
                    "The checkpoint does not contain model weights."
                )
            resume_from = None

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
    worker_override = os.environ.get("TRAIN_NUM_WORKERS")
    if worker_override is not None:
        params["num_workers"] = int(worker_override)
    elif params["num_workers"] is None:
        params["num_workers"] = 2 if device.type == "cuda" else 0
    if params["num_workers"] < 0:
        raise ValueError("num_workers must be non-negative.")
    params["device"] = str(device)
    if device.type == "cuda":
        params["gpu_name"] = torch.cuda.get_device_name(device)
    print(
        f"Device: {device}; training DataLoader workers: "
        f"{params['num_workers']}",
        flush=True,
    )

    # In Colab, tracking uses the local server while its SQLite DB lives on Drive.
    tracking_uri = _configure_mlflow(checkpoint_tracking_uri)
    mlflow.set_experiment("PrefixLM_MST_1000_epochs")
    print("MLflow experiment set.")

    dataset_dir = Path(params["dataset_dir"])
    train_path = dataset_dir / "train.npz"
    val_path = dataset_dir / "val.npz" if params["n_val"] > 0 else None
    test_path = dataset_dir / "test.npz"
    meta_path = dataset_dir / "meta.json"

    dataset_train = GraphDataset(
        path=train_path,
        seed=seed,
        resample_each_epoch=params["resample_train_each_epoch"],
        k=params["k_msts"],
    )
    dataset_test = GraphDataset(path=test_path, seed=seed + 2, resample_each_epoch=False, k=params["k_msts"])
    dataset_val = GraphDataset(path=val_path, seed=seed + 1, resample_each_epoch=False, k=params["k_msts"]) if params["n_val"] > 0 else None
    params["actual_train_examples"] = len(dataset_train)
    params["actual_validation_examples"] = len(dataset_val) if dataset_val is not None else 0
    params["actual_test_examples"] = len(dataset_test)
    print(
        f"Dataset sizes - Train: {len(dataset_train)}, "
        f"Validation: {len(dataset_val) if dataset_val is not None else 0}, "
        f"Test: {len(dataset_test)}"
    )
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
    ) if dataset_val is not None else None
    dataloader_test = torch.utils.data.DataLoader(
        dataset_test, shuffle=False, **evaluation_loader_options
    )
    print(
        f"Dataloaders created - Train: {len(dataloader_train)}, "
        f"Validation: {len(dataloader_val) if dataloader_val is not None else 0}, Test: {len(dataloader_test)}",
        flush=True,
    )
    print(f"Model parameters: {params}")
    print(f"Moving model to {device}...", flush=True)
    model = PrefixLMTransformer(
        vocab_size=len(ALPHABET),
        d_model=params["d_model"],
        n_heads=params["n_heads"],
        n_layers=params["n_layers"],
        max_len=params["max_len"],
        ffn_dim=params["ffn_dim"],
        dropout=params["dropout"],
    )
    model = model.to(device)
    if model_weights is not None:
        model.load_state_dict(model_weights)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    print(f"Model placement completed on {device}.", flush=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["learning_rate"], betas=(0.9, 0.99), weight_decay=params["weight_decay"]
    )
    steps_per_epoch = len(dataloader_train)
    total_steps = params["n_epochs"] * steps_per_epoch
    warmup = steps_per_epoch

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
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
                "python_version": sys.version.split()[0],
                "platform": platform.platform(),
                "cuda_runtime_version": torch.version.cuda or "unavailable",
                "device": str(device),
                "resumed_from_checkpoint": str(
                    checkpoint_path is not None
                ).lower(),
            }
        )
        mlflow.log_param("train_dataset_sha256", _sha256(train_path))
        if val_path is not None:
            mlflow.log_param("validation_dataset_sha256", _sha256(val_path))
        mlflow.log_param("test_dataset_sha256", _sha256(test_path))
        mlflow.log_artifact(str(meta_path), artifact_path="dataset")

        model = train_n_epochs(
            model,
            optimizer,
            criterion,
            params=params,
            dataloader_train=dataloader_train,
            dataloader_eval=(
                dataloader_val if dataloader_val is not None else dataloader_test
            ),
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
            mlflow_tracking_uri=tracking_uri,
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
            "test_generated_edge_presence_rate": generation_metrics[
                "existing_edge_rate"
            ],
            "test_perfect_tree_accuracy": generation_metrics[
                "optimal_tree_rate"
            ],
            # Share of generated trees that are valid spanning trees of the input graph.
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
        for node_count, node_metrics in generation_metrics[
            "by_node_count"
        ].items():
            test_metrics[
                f"test_perfect_tree_accuracy_nodes_{node_count}"
            ] = node_metrics["optimal_tree_rate"]
        mlflow.log_metrics(test_metrics, step=params["n_epochs"])
        log_mst_accuracy_plots(
            generation_records,
            artifact_path="test_evaluation/plots",
        )
        log_edge_presence_heatmap(
            generation_records,
            artifact_path="test_evaluation/plots",
        )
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
        model.to("cpu")
        try:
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
        finally:
            model.to(device)
    return model


if __name__ == "__main__":
    run_training()
