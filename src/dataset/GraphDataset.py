import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

import numpy as np

from raw_graphs_processing.selection import sample_instance

# [0, 9] nodes - <bos> beggining of sequence, <eos> end of sequence, 20 * <wk> edge with a value k, <sep> beginning of the correct output
ALPHABET = [ "<pad>", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", 
            "<bos>", "<eos>", 
            "<w1>", "<w2>", "<w3>", "<w4>", "<w5>", "<w6>", "<w7>", "<w8>", "<w9>", "<w10>", 
            "<w11>", "<w12>", "<w13>", "<w14>", "<w15>", "<w16>", "<w17>", "<w18>", "<w19>", "<w20>", 
            "<sep>"] # <sep> beginning of the correct output

PAD_ID = ALPHABET.index("<pad>")


def collate_fn(batch):
    """Convert token sequences to ids and pad them to the batch's longest sequence."""
    sequences = [
        torch.tensor([ALPHABET.index(token) for token in tokens], dtype=torch.long)
        for tokens in batch
    ]
    return pad_sequence(sequences, batch_first=True, padding_value=PAD_ID)


# Example of usage (probably not a correct tree):
# <bos> 0 1 <w7> 1 2 <w3> 2 3 <w17> 3 4 <w2> 2 4 <w10> <sep> 0 1 2 3 4 3 2 <eos>



class GraphDataset(Dataset):
    """
    Dataset class for handling graph data. Each graph is represented as a dictionary containing nodes, edges, and weights.

    Initialized using a path to a npz file containing a list of graphs. The dataset can be used with PyTorch's DataLoader for batching and shuffling.
    """

    def __init__(self, path, seed=0, max_len=150, resample_each_epoch=False, k=5):
        """
        Initialize the GraphDataset.

        Args:
            path (str): Path to the npz file containing the graph data.
            seed (int): Seed for random number generation.
            max_len (int): Maximum length of the tokenized sequences.
            resample_each_epoch (bool): Whether to resample the dataset each epoch.
            k (int): The number of samples to draw from each graph.
        """
        with np.load(path, allow_pickle=True) as data:
            self.bits = data['bits']
            self.n = data['n']
            self.m = data['m']
        self.seed_value = int(seed)
        self.seed = np.random.default_rng(seed)
        self.epoch = 0
        if k < 1:
            raise ValueError("k must be positive.")
        self.k = int(k)
        self.resample_each_epoch = resample_each_epoch
        if self.resample_each_epoch:
            self.edges = self.weights = self.msts = self.w_stars = None
        else:
            self.edges, self.weights, self.msts, self.w_stars = self.remap(
                k=self.k,
                seed=self.seed
            )

    def __getitem__(self, idx):
        if self.resample_each_epoch:
            rng = np.random.default_rng([self.seed_value, self.epoch, int(idx)])
            edges, weights, msts, _ = sample_instance(
                bits=self.bits[idx], n=int(self.n[idx]), seed=rng, k=self.k
            )
        else:
            edges, weights, msts = (
                self.edges[idx],
                self.weights[idx],
                self.msts[idx],
            )
        return self.tokenization(edges, weights, msts)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def tokenization(self, edges, weights, msts, alphabet = ALPHABET):
        """
        Take a graph (edges, weights, msts) and produce a token list based on the alphabet.
        Args:
            edges (list of tuples): List of edges in the graph.
            weights (list): List of weights for each edge.
            msts (list): List of nodes in the minimum spanning tree.
            alphabet (list): List of tokens representing the vocabulary.
        Returns:
            list: Tokenized representation of the graph, edges in a croissant manner. Ex: (0,1) (0,2), (1, 0), (1, 3), (2, 0), (2, 3), (3, 1), (3, 2)
        """
        tokens = ["<bos>"]
        idx=0
        for edge in edges:
            tokens.append(str(edge[0]))
            tokens.append(str(edge[1]))
            tokens.append(f"<w{weights[idx]}>" if weights[idx] > 0 else "<w0>")
            idx += 1
        tokens.append("<sep>")
        tokens.extend([str(node) for msts in msts for vertex in msts for node in vertex])
        tokens.append("<eos>")
        
        return tokens

    def remap(self, seed, k=5):
        """
        Remap of the graphs in the dataset: Nodes index switched + Weights changed.

        Args:
            seed (int): Seed for random number generation to ensure reproducibility.
            k (int): Maximum number of distinct MSTs to return.
        """
        edges, weights, msts, w_stars = [], [], [], []
        for i in range(len(self.bits)):
            edge, weight, mst, w_star = sample_instance(bits=self.bits[i], n=self.n[i], seed=self.seed, k=k)
            edges.append(edge)
            weights.append(weight)
            msts.append(mst)
            w_stars.append(w_star)
        self.edges, self.weights, self.msts, self.w_stars = edges, weights, msts, w_stars
        return edges, weights, msts, w_stars

    def show_graph(self, idx):
        """
        Display the graph at the specified index, using networkx and matplotlib to visualize 
        the graph structure, edges, weights, and minimum spanning tree.

        Args:
            idx (int): Index of the graph to display.
        """
        import networkx as nx
        import matplotlib.pyplot as plt

        G = nx.Graph()
        edges, weights, msts, _ = self._get_instance(idx)
        G.add_edges_from(edges)
        pos = nx.spring_layout(G)
        edge_labels = {(u, v): w for (u, v), w in zip(edges, weights)}
        mst_edges = set(tuple(sorted(edge)) for mst in msts for edge in mst)

        plt.figure(figsize=(8, 6))
        nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=500, font_size=16)
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
        nx.draw_networkx_edges(G, pos, edgelist=mst_edges, edge_color='r', width=2)
        plt.title(f"Graph {idx} with MST highlighted in red")
        plt.show()

    def __get_edges__(self, idx):
        PAIRS = [(i, j) for i in range(10) for j in range(i + 1, 10)]
        edges = [PAIRS[k] for k in range(len(PAIRS)) if self.bits[idx] & (1 << k)]
        return edges

    def _get_instance(self, idx):
        """
        Get the instance at the specified index.

        Args:
            idx (int): Index of the instance to retrieve.

        Returns:
            tuple: A tuple containing the edges, weights, MSTs, and optimal weights.
        """
        if self.resample_each_epoch:
            rng = np.random.default_rng([self.seed_value, self.epoch, int(idx)])
            return sample_instance(
                bits=self.bits[idx], n=int(self.n[idx]), seed=rng, k=self.k
            )
        return self.edges[idx], self.weights[idx], self.msts[idx], self.w_stars[idx]

    def __len__(self):
        return len(self.bits)