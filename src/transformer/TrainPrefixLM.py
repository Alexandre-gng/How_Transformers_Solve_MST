import json
import os
import random
import time
from itertools import chain
from pathlib import Path

import mlflow
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.nn.utils.rnn import pad_sequence

from dataset.GraphDataset import ALPHABET
from raw_graphs_processing.selection import kruskal
from transformer.PrefixLM import PAD_ID, SEP_ID


def _split_mst_candidates(tokens, node_count):
    """
    Split the MST target tokens into candidate trees based on the number of nodes in the graph.
    """
    if node_count < 1:
        raise ValueError("The graph must contain at least one node.")
    if "<eos>" in tokens:
        tokens = tokens[: tokens.index("<eos>")]

    candidate_length = 2 * (node_count - 1)
    if candidate_length == 0:
        if tokens:
            raise ValueError("A one-node graph cannot have MST edge tokens.")
        return [[]]
    if not tokens or len(tokens) % candidate_length:
        raise ValueError("MST target tokens do not contain complete candidate trees.")

    candidates = [
        tokens[index : index + candidate_length]
        for index in range(0, len(tokens), candidate_length)
    ]
    if any(not all(token.isdecimal() for token in candidate) for candidate in candidates):
        raise ValueError("MST candidates must contain only node tokens.")
    return candidates


def _mst_signature(tokens, node_count):
    """
    Compute the signature - a unique identifier - of an MST from its edge tokens.
    """
    if len(tokens) != 2 * (node_count - 1):
        return None
    if not all(token.isdecimal() for token in tokens):
        return None

    edges = []
    for index in range(0, len(tokens), 2):
        first, second = int(tokens[index]), int(tokens[index + 1])
        if first == second or first >= node_count or second >= node_count:
            return None
        edges.append(tuple(sorted((first, second))))
    if len(set(edges)) != node_count - 1:
        return None
    return tuple(sorted(edges))


def _select_target_mst(generated_tokens, candidates, node_count):
    """
    Select the target MST from the candidates that matches the generated MST's signature.
    """
    generated_signature = _mst_signature(generated_tokens, node_count)
    if generated_signature is not None:
        for candidate in candidates:
            if _mst_signature(candidate, node_count) == generated_signature:
                return candidate
    return random.choice(candidates)


def _greedy_generate_batch(model, prefixes, max_length):
    """
    Generate a batch of sequences using a greedy approach, where the next token is selected based on the highest probability at each step.
    """
    if not prefixes:
        return []
    if any(prefix.numel() != prefixes[0].numel() for prefix in prefixes):
        raise ValueError("Prefixes in a generation batch must have equal lengths.")

    was_training = model.training
    model.eval()
    suffixes = [[] for _ in prefixes]
    sequences = torch.stack(prefixes)
    prefix_len = prefixes[0].numel()
    finished = torch.zeros(len(prefixes), dtype=torch.bool, device=sequences.device)
    eos_id = ALPHABET.index("<eos>")

    try:
        with torch.no_grad():
            for _ in range(max_length):
                logits = model(sequences, prefix_len, sequences != PAD_ID)
                next_tokens = logits[:, -1, :].argmax(dim=-1)
                for index, token_id in enumerate(next_tokens.tolist()):
                    if not finished[index] and token_id != eos_id:
                        suffixes[index].append(ALPHABET[token_id])

                finished |= next_tokens == eos_id
                if finished.all():
                    break
                next_tokens = next_tokens.masked_fill(finished, PAD_ID)
                sequences = torch.cat((sequences, next_tokens.unsqueeze(1)), dim=1)
    finally:
        model.train(was_training)

    return suffixes


def _batch_loss(model, criterion, batch):
    examples = []
    for row in batch.detach().cpu().tolist():
        token_ids = [int(token_id) for token_id in row if token_id != PAD_ID]
        tokens = [ALPHABET[token_id] for token_id in token_ids]
        separator = tokens.index("<sep>")
        prefix_tokens = tokens[: separator + 1]
        _, _, _, node_count = _decode_graph_tokens(prefix_tokens)
        candidates = _split_mst_candidates(tokens[separator + 1 :], node_count)
        prefix_ids = torch.tensor(
            token_ids[: separator + 1], dtype=torch.long, device=batch.device
        )
        examples.append(
            {
                "prefix_ids": prefix_ids,
                "candidates": candidates,
                "node_count": node_count,
            }
        )

    generation_groups = {}
    for index, example in enumerate(examples):
        candidate_width = 2 * (example["node_count"] - 1)
        group_key = (example["prefix_ids"].numel(), candidate_width + 1)
        generation_groups.setdefault(group_key, []).append(index)

    generated_by_index = {}
    for (_, max_length), indices in generation_groups.items():
        prefixes = [examples[index]["prefix_ids"] for index in indices]
        generated = _greedy_generate_batch(model, prefixes, max_length)
        generated_by_index.update(zip(indices, generated))

    selected_sequences = []
    eos_id = ALPHABET.index("<eos>")
    for index, example in enumerate(examples):
        candidate = _select_target_mst(
            generated_by_index[index],
            example["candidates"],
            example["node_count"],
        )
        selected_ids = example["prefix_ids"].tolist()
        selected_ids.extend(ALPHABET.index(token) for token in candidate)
        selected_ids.append(eos_id)
        selected_sequences.append(
            torch.tensor(selected_ids, dtype=torch.long, device=batch.device)
        )

    selected_batch = pad_sequence(
        selected_sequences, batch_first=True, padding_value=PAD_ID
    )
    inputs = selected_batch[:, :-1]
    targets = selected_batch[:, 1:]
    padding_mask = inputs != PAD_ID
    separator_positions = (inputs == SEP_ID).nonzero(as_tuple=False)
    if separator_positions.shape[0] != inputs.shape[0]:
        raise ValueError("Every sequence in a batch must contain a <sep> token.")

    prefix_len = separator_positions[:, 1] + 1
    outputs = model(inputs, prefix_len, padding_mask)

    positions = torch.arange(inputs.shape[1], device=batch.device)
    causal_targets = positions.unsqueeze(0) >= (prefix_len - 1).unsqueeze(1)
    valid_targets = causal_targets & (targets != PAD_ID)
    if not valid_targets.any():
        raise ValueError("The batch does not contain any causal target token.")

    return criterion(outputs[valid_targets], targets[valid_targets]), outputs, targets, valid_targets


def evaluate(model, criterion, dataloader, device):
    """
    Evaluate the model on a given dataloader.

    Args:
        model (torch.nn.Module): The model to evaluate.
        criterion (torch.nn.Module): The loss function.
        dataloader (torch.utils.data.DataLoader): The dataloader for evaluation.
        device (torch.device): The device to run the evaluation on.

    Returns:
        tuple: A tuple containing the average loss, accuracy, F1 score, and token accuracy.
    """
    model.to(device)
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    all_targets = []
    all_predictions = []
    nb_batch = 0
    with torch.no_grad():
        for batch in dataloader:
            nb_batch += 1
            print(f"Batch #{nb_batch} / {len(dataloader)}", flush=True)
            batch = batch.to(
                device, non_blocking=torch.device(device).type == "cuda"
            )
            loss, outputs, targets, valid_targets = _batch_loss(
                model, criterion, batch
            )
            token_count = int(valid_targets.sum().item())
            total_loss += loss.item() * token_count
            total_tokens += token_count

            predictions = outputs.argmax(dim=-1)
            all_targets.append(targets[valid_targets].cpu())
            all_predictions.append(predictions[valid_targets].cpu())

    if total_tokens == 0:
        raise ValueError("Cannot evaluate an empty dataloader.")

    targets = torch.cat(all_targets).numpy()
    predictions = torch.cat(all_predictions).numpy()
    accuracy = accuracy_score(targets, predictions)
    f1 = f1_score(targets, predictions, average="macro", zero_division=0)
    return total_loss / total_tokens, accuracy, f1, accuracy


def train_1_epoch(
    model,
    optimizer,
    criterion,
    dataloader,
    device,
    return_stats=False,
    scheduler=None,
):
    print(f"train_1_epoch: moving model to {device}...", flush=True)
    model.to(device)
    is_cuda = torch.device(device).type == "cuda"
    if is_cuda:
        torch.cuda.synchronize(device)
    print(f"train_1_epoch: model is ready on {device}.", flush=True)
    model.train()
    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    started_at = time.perf_counter()
    if is_cuda:
        total_loss = torch.zeros((), dtype=torch.float64, device=device)
        total_tokens = torch.zeros((), dtype=torch.long, device=device)
        total_correct = torch.zeros((), dtype=torch.long, device=device)
    else:
        total_loss = 0.0
        total_tokens = 0
        total_correct = 0
    gradient_norms = []
    number_of_batches = len(dataloader)
    print(
        f"Training on {number_of_batches} batches "
        f"({len(dataloader.dataset)} graphs).",
        flush=True,
    )
    print("Starting the training DataLoader iterator...", flush=True)
    dataloader_iterator = iter(dataloader)
    print("DataLoader iterator started.", flush=True)
    print("Waiting for the first training batch...", flush=True)
    first_batch_started = time.perf_counter()
    try:
        first_batch = next(dataloader_iterator)
    except StopIteration as error:
        raise ValueError("Cannot train on an empty dataloader.") from error
    print(
        "First training batch received in "
        f"{time.perf_counter() - first_batch_started:.2f}s.",
        flush=True,
    )
    first_batch_compute_started = time.perf_counter()

    for batch_number, batch in enumerate(
        chain((first_batch,), dataloader_iterator), start=1
    ):
        if batch_number == 1 or batch_number % 100 == 0:
            print(
                f"Processing training batch {batch_number}/{number_of_batches}...",
                flush=True,
            )
        batch = batch.to(device, non_blocking=is_cuda)
        optimizer.zero_grad(set_to_none=True)
        loss, outputs, targets, valid_targets = _batch_loss(
            model, criterion, batch
        )
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=float("inf")
        )
        optimizer.step()
        if scheduler is not None and not isinstance(
            scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau
        ):
            scheduler.step()
        if batch_number == 1:
            print(
                "First training batch completed in "
                f"{time.perf_counter() - first_batch_compute_started:.2f}s.",
                flush=True,
            )

        if is_cuda:
            token_count = valid_targets.sum()
            total_loss += loss.detach().to(torch.float64) * token_count
            total_tokens += token_count
            total_correct += (
                (outputs.argmax(dim=-1) == targets) & valid_targets
            ).sum()
            gradient_norms.append(gradient_norm.detach())
        else:
            token_count = int(valid_targets.sum().item())
            total_loss += loss.item() * token_count
            total_tokens += token_count
            total_correct += int(
                ((outputs.argmax(dim=-1) == targets) & valid_targets).sum().item()
            )
            gradient_norms.append(float(gradient_norm.item()))

    if is_cuda:
        torch.cuda.synchronize(device)
        if not gradient_norms:
            raise ValueError("Cannot train on an empty dataloader.")
        metric_values = torch.stack(
            (
                total_loss,
                total_tokens.to(torch.float64),
                total_correct.to(torch.float64),
                torch.stack(gradient_norms).mean().to(torch.float64),
            )
        ).cpu().tolist()
        (
            total_loss_value,
            total_tokens_value,
            total_correct_value,
            gradient_norm_value,
        ) = metric_values
        total_tokens_value = int(total_tokens_value)
        total_correct_value = int(total_correct_value)
    else:
        total_loss_value = total_loss
        total_tokens_value = total_tokens
        total_correct_value = total_correct
        gradient_norm_value = float(np.mean(gradient_norms))

    if total_tokens_value == 0:
        raise ValueError("Cannot train on an empty dataloader.")

    elapsed_seconds = time.perf_counter() - started_at
    stats = {
        "token_accuracy": total_correct_value / total_tokens_value,
        "gradient_norm": gradient_norm_value,
        "elapsed_seconds": elapsed_seconds,
        "tokens": total_tokens_value,
        "tokens_per_second": total_tokens_value / max(elapsed_seconds, 1e-12),
    }
    if is_cuda:
        stats["peak_cuda_memory_mb"] = (
            torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        )
    average_loss = total_loss_value / total_tokens_value
    if return_stats:
        return model, average_loss, stats
    return model, average_loss


def _checkpoint_state(
    params,
    model,
    optimizer,
    epoch,
    best_validation_loss,
    scheduler,
    train_dataloader,
    mlflow_tracking_uri=None,
):
    state = {
        "format_version": 1,
        "mlflow_tracking_uri": mlflow_tracking_uri,
        "params": params,
        "epoch": epoch,
        "best_validation_loss": best_validation_loss,
        "model_config": {
            "model_dim": model.model_dim,
            "n_heads": model.n_heads,
            "n_layers": model.n_layers,
            "ffn_dim": model.ffn_dim,
            "vocab_size": model.vocab_size,
            "max_len": model.max_len,
            "dropout": model.dropout_rate,
        },
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
    }
    generator = getattr(train_dataloader, "generator", None)
    state["dataloader_rng_state"] = generator.get_state() if generator else None
    return state


def save_checkpoint(
    path,
    model,
    params,
    optimizer,
    epoch,
    best_validation_loss,
    scheduler=None,
    train_dataloader=None,
    mlflow_tracking_uri=None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(
        _checkpoint_state(
            params,
            model,
            optimizer,
            epoch,
            best_validation_loss,
            scheduler,
            train_dataloader,
            mlflow_tracking_uri,
        ),
        temporary_path,
    )
    os.replace(temporary_path, path)
    return path


def load_checkpoint(
    path,
    model,
    optimizer,
    device,
    scheduler=None,
    train_dataloader=None,
):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("format_version") != 1:
        raise ValueError(
            "This is not a resumable training checkpoint; start a new run instead."
        )
    expected_config = {
        "model_dim": model.model_dim,
        "n_heads": model.n_heads,
        "n_layers": model.n_layers,
        "ffn_dim": model.ffn_dim,
        "vocab_size": model.vocab_size,
        "max_len": model.max_len,
        "dropout": model.dropout_rate,
    }
    if checkpoint["model_config"] != expected_config:
        raise ValueError("The checkpoint model configuration does not match.")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler and checkpoint["scheduler_state_dict"] is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    random.setstate(checkpoint["python_rng_state"])
    np.random.set_state(checkpoint["numpy_rng_state"])
    torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    cuda_rng_state = checkpoint["cuda_rng_state"]
    if cuda_rng_state is not None and torch.cuda.is_available():
        if len(cuda_rng_state) != torch.cuda.device_count():
            raise RuntimeError(
                "The checkpoint CUDA device count differs from the current runtime."
            )
        torch.cuda.set_rng_state_all(cuda_rng_state)

    generator = getattr(train_dataloader, "generator", None)
    dataloader_rng_state = checkpoint["dataloader_rng_state"]
    if generator is not None and dataloader_rng_state is not None:
        generator.set_state(dataloader_rng_state)

    return checkpoint["epoch"], checkpoint["best_validation_loss"]


def _decode_graph_tokens(tokens):
    separator = tokens.index("<sep>")
    prefix_tokens = tokens[:separator]
    edge_tokens = prefix_tokens[1:]
    if not edge_tokens or len(edge_tokens) % 3 != 0:
        raise ValueError("The graph prefix must contain complete edge triples.")

    edges = []
    weights = []
    for index in range(0, len(edge_tokens), 3):
        first = int(edge_tokens[index])
        second = int(edge_tokens[index + 1])
        weight_token = edge_tokens[index + 2]
        if not weight_token.startswith("<w") or not weight_token.endswith(">"):
            raise ValueError("An edge weight token is malformed.")
        edges.append((first, second))
        weights.append(int(weight_token[2:-1]))

    node_count = max(max(edge) for edge in edges) + 1
    return separator, edges, weights, node_count


def _is_spanning_tree(predicted_tokens, edges, weights, node_count):
    if len(predicted_tokens) != 2 * (node_count - 1):
        return False, None
    if not all(token.isdecimal() for token in predicted_tokens):
        return False, None

    predicted_edges = []
    for index in range(0, len(predicted_tokens), 2):
        first, second = int(predicted_tokens[index]), int(predicted_tokens[index + 1])
        if first == second or first >= node_count or second >= node_count:
            return False, None
        predicted_edges.append(tuple(sorted((first, second))))

    if len(set(predicted_edges)) != node_count - 1:
        return False, None
    edge_weights = {
        tuple(sorted(edge)): weight for edge, weight in zip(edges, weights)
    }
    if any(edge not in edge_weights for edge in predicted_edges):
        return False, None

    parents = list(range(node_count))

    def find(vertex):
        while parents[vertex] != vertex:
            parents[vertex] = parents[parents[vertex]]
            vertex = parents[vertex]
        return vertex

    for first, second in predicted_edges:
        first_root, second_root = find(first), find(second)
        if first_root == second_root:
            return False, None
        parents[first_root] = second_root

    if len({find(vertex) for vertex in range(node_count)}) != 1:
        return False, None
    return True, sum(edge_weights[edge] for edge in predicted_edges)


def _count_predicted_edges_in_graph(predicted_tokens, edges):
    graph_edges = {tuple(sorted(edge)) for edge in edges}
    generated_edge_count = (len(predicted_tokens) + 1) // 2
    existing_edge_count = 0

    for index in range(0, len(predicted_tokens), 2):
        if index + 1 >= len(predicted_tokens):
            continue
        first, second = predicted_tokens[index : index + 2]
        if not first.isdecimal() or not second.isdecimal():
            continue
        edge = tuple(sorted((int(first), int(second))))
        existing_edge_count += edge in graph_edges

    return existing_edge_count, generated_edge_count


def _contains_cycle(predicted_tokens, node_count):
    parents = list(range(node_count))

    def find(vertex):
        while parents[vertex] != vertex:
            parents[vertex] = parents[parents[vertex]]
            vertex = parents[vertex]
        return vertex

    for index in range(0, len(predicted_tokens) - 1, 2):
        first_token, second_token = predicted_tokens[index : index + 2]
        if not first_token.isdecimal() or not second_token.isdecimal():
            continue
        first, second = int(first_token), int(second_token)
        if first >= node_count or second >= node_count:
            continue
        first_root, second_root = find(first), find(second)
        if first_root == second_root:
            return True
        parents[first_root] = second_root
    return False


def evaluate_generated_msts(model, dataloader, device, max_examples=128):
    """
    Evaluate the model's ability to generate minimum spanning trees (MSTs) from graph inputs.
    
    Args:
        model (torch.nn.Module): The trained model to evaluate.
        dataloader (torch.utils.data.DataLoader): DataLoader providing graph input sequences.
        device (torch.device): Device to run the evaluation on (CPU or GPU).
        max_examples (int): Maximum number of examples to evaluate. Default is 128.
        
    Returns:
        dict: A dictionary containing evaluation metrics, including overall rates and grouped rates by node and edge counts.
        list: A list of records for each evaluated example, containing input tokens, target tokens, predicted tokens, and evaluation results.

    """
    if max_examples < 1:
        raise ValueError("max_examples must be positive.")
    model.to(device)
    model.eval()
    records = []

    for batch in dataloader:
        for row in batch:
            tokens = [ALPHABET[int(token)] for token in row.tolist()]
            if "<sep>" not in tokens:
                raise ValueError("Every evaluation example must contain <sep>.")
            separator, edges, weights, node_count = _decode_graph_tokens(tokens)
            prefix = tokens[: separator + 1]
            _, predicted_tokens = generate(
                model,
                prefix,
                max_length=2 * (node_count - 1) + 1,
                device=device,
            )
            valid, predicted_weight = _is_spanning_tree(
                predicted_tokens, edges, weights, node_count
            )
            existing_predicted_edges, generated_edges = (
                _count_predicted_edges_in_graph(predicted_tokens, edges)
            )
            _, optimal_weight = kruskal(
                node_count, np.asarray(edges), np.asarray(weights), seed=0, k=1
            )
            target_msts = _split_mst_candidates(
                tokens[separator + 1 :], node_count
            )
            target_tokens = target_msts[0]
            predicted_signature = _mst_signature(predicted_tokens, node_count)
            matches_any_mst = predicted_signature is not None and any(
                _mst_signature(target_mst, node_count) == predicted_signature
                for target_mst in target_msts
            )

            records.append(
                {
                    "input_tokens": prefix,
                    "target_tokens": target_tokens,
                    "target_msts": target_msts,
                    "predicted_tokens": predicted_tokens,
                    "node_count": node_count,
                    "edge_count": len(edges),
                    "existing_predicted_edges": existing_predicted_edges,
                    "generated_edges": generated_edges,
                    "valid_tree": valid,
                    "predicted_weight": predicted_weight,
                    "optimal_weight": optimal_weight,
                    "optimal_tree": valid and predicted_weight == optimal_weight,
                    "relative_weight_gap_percent": (
                        100 * (predicted_weight - optimal_weight) / optimal_weight
                        if valid and optimal_weight > 0
                        else None
                    ),
                    "has_cycle": _contains_cycle(
                        predicted_tokens, node_count
                    ),
                    "correct_length": len(predicted_tokens)
                    == 2 * (node_count - 1),
                    "exact_sequence": predicted_tokens in target_msts,
                    "matches_any_mst": matches_any_mst,
                }
            )
            if len(records) == max_examples:
                break
        if len(records) == max_examples:
            break

    if not records:
        raise ValueError("Cannot evaluate generated MSTs on an empty dataloader.")

    def rates(group_records):
        group_count = len(group_records)
        generated_outputs = [
            record for record in group_records if record["predicted_tokens"]
        ]
        weight_gaps = [
            record["relative_weight_gap_percent"]
            for record in group_records
            if record["relative_weight_gap_percent"] is not None
        ]
        metrics = {
            "examples": group_count,
            "valid_tree_rate": sum(
                record["valid_tree"] for record in group_records
            )
            / group_count,
            "optimal_tree_rate": sum(
                record["optimal_tree"] for record in group_records
            )
            / group_count,
            "exact_sequence_rate": sum(
                record["exact_sequence"] for record in group_records
            )
            / group_count,
            "matches_any_mst_rate": sum(
                record["matches_any_mst"] for record in group_records
            )
            / group_count,
            "existing_edge_rate": sum(
                record["existing_predicted_edges"] for record in group_records
            )
            / max(
                sum(record["generated_edges"] for record in group_records), 1
            ),
            "correct_length_percent": 100
            * sum(record["correct_length"] for record in group_records)
            / group_count,
        }
        if generated_outputs:
            metrics["cycle_rate"] = sum(
                record["has_cycle"] for record in generated_outputs
            ) / len(generated_outputs)
        if weight_gaps:
            metrics["mean_relative_weight_gap_percent"] = (
                sum(weight_gaps) / len(weight_gaps)
            )
        return metrics

    def grouped_rates(group_field):
        groups = {}
        for record in records:
            groups.setdefault(str(record[group_field]), []).append(record)
        return {key: rates(group_records) for key, group_records in groups.items()}

    count = len(records)
    return {
        "examples": count,
        **rates(records),
        "by_node_count": grouped_rates("node_count"),
        "by_edge_count": grouped_rates("edge_count"),
    }, records


def capture_interpretability(
    model, dataloader, device, output_dir, epoch, max_examples=8
):
    if max_examples < 1:
        raise ValueError("max_examples must be positive.")
    model.to(device)
    model.eval()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    examples = []

    with torch.no_grad():
        for batch in dataloader:
            for row in batch:
                tokens = [ALPHABET[int(token)] for token in row.tolist()]
                separator, _, _, node_count = _decode_graph_tokens(tokens)
                sequence_end = (
                    tokens.index("<eos>") + 1
                    if "<eos>" in tokens
                    else len(tokens)
                )
                input_tokens = tokens[:sequence_end]
                input_ids = torch.tensor(
                    [ALPHABET.index(token) for token in input_tokens],
                    dtype=torch.long,
                    device=device,
                ).unsqueeze(0)
                prefix_len = torch.tensor(
                    [separator + 1], dtype=torch.long, device=device
                )
                padding_mask = input_ids != PAD_ID
                logits, trace = model(
                    input_ids,
                    prefix_len,
                    padding_mask,
                    return_intermediates=True,
                )

                sample_index = len(examples)
                _, generated_tokens = generate(
                    model,
                    input_tokens[: separator + 1],
                    max_length=2 * (node_count - 1) + 1,
                    device=device,
                )
                generated_input_tokens = (
                    input_tokens[: separator + 1] + generated_tokens
                )
                generated_input_ids = torch.tensor(
                    [
                        [ALPHABET.index(token) for token in generated_input_tokens]
                    ],
                    dtype=torch.long,
                    device=device,
                )
                generated_logits, generated_trace = model(
                    generated_input_ids,
                    prefix_len,
                    generated_input_ids != PAD_ID,
                    return_intermediates=True,
                )

                examples.append(
                    {
                        "tokens": input_tokens,
                        "generated_tokens": generated_tokens,
                    }
                )
                for variant, variant_logits, variant_trace in (
                    ("", logits, trace),
                    ("_generated", generated_logits, generated_trace),
                ):
                    arrays[
                        f"sample_{sample_index}{variant}_logits"
                    ] = variant_logits[0].cpu().numpy()
                    arrays[
                        f"sample_{sample_index}{variant}_hidden"
                    ] = variant_trace["hidden"][0].cpu().numpy()
                    for layer_index in range(model.n_layers):
                        for name in (
                            "attention",
                            "attention_output",
                            "residual_after_attention",
                            "mlp_activation",
                            "mlp_output",
                            "residual_stream",
                        ):
                            arrays[
                                f"sample_{sample_index}{variant}_{name}_layer_{layer_index}"
                            ] = variant_trace[name][layer_index][0].cpu().numpy()
                if len(examples) == max_examples:
                    break
            if len(examples) == max_examples:
                break

    if not examples:
        raise ValueError("Cannot capture interpretability data from an empty loader.")

    prefix = f"interpretability_epoch_{epoch:04d}"
    arrays_path = output_dir / f"{prefix}.npz"
    manifest_path = output_dir / f"{prefix}.json"
    np.savez_compressed(arrays_path, **arrays)
    with manifest_path.open("w", encoding="utf-8") as manifest_file:
        json.dump(examples, manifest_file, indent=2)
    return arrays_path, manifest_path


def train_n_epochs(
    model,
    optimizer,
    criterion,
    params,
    dataloader_train,
    dataloader_eval,
    device,
    n_epochs,
    path_save_model,
    scheduler=None,
    resume_from=None,
    checkpoint_artifact_every=10,
    generation_eval_every=5,
    generation_eval_samples=128,
    interpretability_capture_every=10,
    interpretability_examples=8,
    early_stopping_patience=None,
    mlflow_tracking_uri=None,
):
    if n_epochs < 1:
        raise ValueError("n_epochs must be positive.")
    if checkpoint_artifact_every < 1:
        raise ValueError("checkpoint_artifact_every must be positive.")
    if generation_eval_every < 0:
        raise ValueError("generation_eval_every cannot be negative.")
    if interpretability_capture_every < 0:
        raise ValueError("interpretability_capture_every cannot be negative.")
    if early_stopping_patience is not None and early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be positive or None.")
    model.to(device)
    checkpoint_dir = Path(path_save_model)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    if resume_from is not None:
        start_epoch, best_validation_loss = load_checkpoint(
            resume_from,
            model,
            optimizer,
            device,
            scheduler=scheduler,
            train_dataloader=dataloader_train,
        )

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Nombre de paramètres du modèle : {parameter_count:,}", flush=True)

    for epoch in range(start_epoch, n_epochs):
        print(f"Starting epoch {epoch + 1}/{n_epochs}...", flush=True)
        dataset = getattr(dataloader_train, "dataset", None)
        if hasattr(dataset, "set_epoch"):
            print(f"Remapping dataset for epoch {epoch + 1}...", flush=True)
            dataset.set_epoch(epoch)
            print(
                f"Remapping complete for epoch {epoch + 1}. "
                "train_1_epoch starts",
                flush=True,
            )

        _, train_loss, train_stats = train_1_epoch(
            model,
            optimizer,
            criterion,
            dataloader_train,
            device,
            return_stats=True,
            scheduler=scheduler,
        )
        print(
            f"Epoch {epoch + 1}/{n_epochs} "
            f"train_loss={train_loss:.4f} "
            f"train_token_accuracy={train_stats['token_accuracy']:.4f} "
            f"tokens_per_second={train_stats['tokens_per_second']:.1f}"
        )
        eval_loss, eval_accuracy, eval_f1, _ = evaluate(
            model, criterion, dataloader_eval, device
        )
        print(
            f"Epoch {epoch + 1}/{n_epochs} "
            f"eval_loss={eval_loss:.4f} "
            f"eval_token_accuracy={eval_accuracy:.4f} "
            f"eval_token_f1={eval_f1:.4f}"
        )
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(eval_loss)

        completed_epoch = epoch + 1
        improved = eval_loss < best_validation_loss
        if improved:
            best_validation_loss = eval_loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        last_path = save_checkpoint(
            checkpoint_dir / "last.pt",
            model,
            params,
            optimizer,
            completed_epoch,
            best_validation_loss,
            scheduler=scheduler,
            train_dataloader=dataloader_train,
            mlflow_tracking_uri=mlflow_tracking_uri,
        )
        if improved:
            best_path = save_checkpoint(
                checkpoint_dir / "best.pt",
                model,
                params,
                optimizer,
                completed_epoch,
                best_validation_loss,
                scheduler=scheduler,
                train_dataloader=dataloader_train,
                mlflow_tracking_uri=mlflow_tracking_uri,
            )

        learning_rate = optimizer.param_groups[0]["lr"]
        metrics = {
            "train_loss": train_loss,
            "train_token_accuracy": train_stats["token_accuracy"],
            "train_gradient_norm": train_stats["gradient_norm"],
            "train_epoch_seconds": train_stats["elapsed_seconds"],
            "train_tokens_per_second": train_stats["tokens_per_second"],
            "learning_rate": learning_rate,
            "eval_loss": eval_loss,
            "eval_token_accuracy": eval_accuracy,
            "eval_token_f1": eval_f1,
        }
        if "peak_cuda_memory_mb" in train_stats:
            metrics["train_peak_cuda_memory_mb"] = train_stats[
                "peak_cuda_memory_mb"
            ]
        active_run = mlflow.active_run()
        if active_run is not None:
            mlflow.log_metrics(metrics, step=completed_epoch)
            if improved:
                mlflow.log_artifact(str(best_path), artifact_path="checkpoints")

        print(
            f"Epoch {completed_epoch}/{n_epochs} "
            f"train_loss={train_loss:.4f} eval_loss={eval_loss:.4f} "
            f"eval_token_accuracy={eval_accuracy:.4f} "
            f"eval_token_f1={eval_f1:.4f} "
            f"tokens_per_second={train_stats['tokens_per_second']:.1f}"
        )

        generation_metrics, records = evaluate_generated_msts(
            model,
            dataloader_eval,
            device,
            max_examples=generation_eval_samples,
        )
        epoch_generation_metrics = {}
        if "mean_relative_weight_gap_percent" in generation_metrics:
            epoch_generation_metrics[
                "eval_mean_relative_weight_gap_percent"
            ] = generation_metrics["mean_relative_weight_gap_percent"]
        if "cycle_rate" in generation_metrics:
            epoch_generation_metrics["eval_cycle_rate"] = generation_metrics[
                "cycle_rate"
            ]
        epoch_generation_metrics["eval_correct_length_percent"] = (
            generation_metrics["correct_length_percent"]
        )
        if active_run is not None:
            mlflow.log_metrics(epoch_generation_metrics, step=completed_epoch)

        if generation_eval_every and completed_epoch % generation_eval_every == 0:
            flat_generation_metrics = {
                f"eval_{name}": value
                for name, value in generation_metrics.items()
                if isinstance(value, (int, float))
                and name != "examples"
                and name
                not in {
                    "correct_length_percent",
                    "cycle_rate",
                    "mean_relative_weight_gap_percent",
                }
            }
            flat_generation_metrics["eval_perfect_tree_accuracy"] = (
                generation_metrics["optimal_tree_rate"]
            )
            for group_name in ("by_node_count", "by_edge_count"):
                for group, group_metrics in generation_metrics[group_name].items():
                    for metric_name, value in group_metrics.items():
                        if metric_name != "examples":
                            flat_generation_metrics[
                                f"eval_{group_name}_{group}_{metric_name}"
                            ] = value
            for node_count, node_metrics in generation_metrics[
                "by_node_count"
            ].items():
                flat_generation_metrics[
                    f"eval_perfect_tree_accuracy_nodes_{node_count}"
                ] = node_metrics["optimal_tree_rate"]
            if active_run is not None:
                mlflow.log_metrics(flat_generation_metrics, step=completed_epoch)
            report_path = checkpoint_dir / f"generation_eval_epoch_{completed_epoch}.json"
            with report_path.open("w", encoding="utf-8") as report_file:
                json.dump(records, report_file, indent=2)
            if active_run is not None:
                mlflow.log_artifact(str(report_path), artifact_path="generation_eval")

        if interpretability_capture_every and (
            improved or completed_epoch % interpretability_capture_every == 0
        ):
            arrays_path, manifest_path = capture_interpretability(
                model,
                dataloader_eval,
                device,
                checkpoint_dir / "interpretability",
                completed_epoch,
                max_examples=interpretability_examples,
            )
            if active_run is not None:
                mlflow.log_artifact(
                    str(arrays_path), artifact_path="interpretability"
                )
                mlflow.log_artifact(
                    str(manifest_path), artifact_path="interpretability"
                )

        if active_run is not None and completed_epoch % checkpoint_artifact_every == 0:
            mlflow.log_artifact(str(last_path), artifact_path="checkpoints")

        if (
            early_stopping_patience is not None
            and epochs_without_improvement >= early_stopping_patience
        ):
            print(
                f"Early stopping after {completed_epoch} epochs; "
                f"best validation loss={best_validation_loss:.4f}"
            )
            break

    best_path = checkpoint_dir / "best.pt"
    if not best_path.is_file():
        raise RuntimeError("Training finished without producing a best checkpoint.")
    best_checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    if mlflow.active_run() is not None:
        mlflow.log_artifact(str(checkpoint_dir / "last.pt"), artifact_path="checkpoints")
    return model


def tokens_to_indices(sequence, alphabet):
    return [alphabet.index(token) for token in sequence]


def generate(model, input_sequence, max_length=20, device=torch.device("cpu")):
    model.eval()
    input_ids = tokens_to_indices(input_sequence, ALPHABET)
    try:
        sep_position = input_ids.index(SEP_ID)
    except ValueError as exc:
        raise ValueError("Input sequence must contain a <sep> token.") from exc

    prefix_ids = input_ids[: sep_position + 1]
    input_tensor = torch.tensor(
        prefix_ids, dtype=torch.long, device=device
    ).unsqueeze(0)
    prefix_len = sep_position + 1
    eos_id = ALPHABET.index("<eos>")
    generated_suffix = []

    with torch.no_grad():
        for _ in range(max_length):
            padding_mask = input_tensor != PAD_ID
            outputs = model(input_tensor, prefix_len, padding_mask)
            next_token = outputs[:, -1, :].argmax(dim=-1).item()
            if next_token == eos_id:
                break
            generated_suffix.append(next_token)
            input_tensor = torch.cat(
                [
                    input_tensor,
                    torch.tensor([[next_token]], dtype=torch.long, device=device),
                ],
                dim=1,
            )

    converted_suffix = [ALPHABET[idx] for idx in generated_suffix]
    return generated_suffix, converted_suffix
