from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow


def log_mst_accuracy_plots(records, artifact_path, output_dir=None):
    """
    Plot and log accuracy of predicted MSTs against the number of nodes and edges in the graphs.
    
    Args:
        records (list of dict): A list of evaluation records, each containing 'node_count',
            'edge_count', and 'optimal_tree' keys.
        artifact_path (str): The path in the MLflow artifact store where the plots will be
            logged.
        output_dir (str or Path, optional): If provided, the plots will also be saved to this
            directory. If the directory does not exist, it will be created.
    
    Returns:
        None
    """
    if not records:
        raise ValueError("Cannot create accuracy plots without evaluation records.")

    by_node_count = defaultdict(list)
    by_node_and_edge_count = defaultdict(lambda: defaultdict(list))
    for record in records:
        node_count = record["node_count"]
        edge_count = record["edge_count"]
        is_accurate = record["optimal_tree"]
        by_node_count[node_count].append(is_accurate)
        by_node_and_edge_count[node_count][edge_count].append(is_accurate)

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    figures = {}
    node_counts = sorted(by_node_count)
    node_accuracies = [
        100 * sum(by_node_count[node_count]) / len(by_node_count[node_count])
        for node_count in node_counts
    ]
    figure, axis = plt.subplots()
    axis.plot(node_counts, node_accuracies, marker="o")
    axis.set(
        xlabel="Number of nodes",
        ylabel="Accuracy (% optimal MSTs)",
        title="Optimal MST accuracy by number of nodes",
        ylim=(0, 100),
    )
    axis.set_xticks(node_counts)
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figures["accuracy_by_node_count.png"] = figure

    for node_count in node_counts:
        edge_counts = sorted(by_node_and_edge_count[node_count])
        edge_accuracies = [
            100
            * sum(by_node_and_edge_count[node_count][edge_count])
            / len(by_node_and_edge_count[node_count][edge_count])
            for edge_count in edge_counts
        ]
        figure, axis = plt.subplots()
        axis.plot(edge_counts, edge_accuracies, marker="o")
        axis.set(
            xlabel="Number of edges",
            ylabel="Accuracy (% optimal MSTs)",
            title=f"Optimal MST accuracy by number of edges ({node_count} nodes)",
            ylim=(0, 100),
        )
        axis.set_xticks(edge_counts)
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        figures[f"accuracy_by_edge_count_{node_count}_nodes.png"] = figure

    try:
        for filename, figure in figures.items():
            if output_dir is not None:
                figure.savefig(output_dir / filename)
            mlflow.log_figure(figure, f"{artifact_path}/{filename}")
    finally:
        for figure in figures.values():
            plt.close(figure)

    if output_dir is not None:
        print(f"Accuracy plots saved to {output_dir}")
