"""
Construction du dataset de STRUCTURES de graphes (sans poids) pour l'étude du MST.

Entrée  : fichiers nauty graph6 (.g6), un par nombre de nœuds n (graphes connexes
          non isomorphes, ex. graph3c.g6 ... graph10c.g6).
Sortie  : un .npz par split (train / test [/ val]) + un meta.json.

Format de stockage (très compact, ~10 octets par graphe) :
    bits : uint64  masque des arêtes. Le bit k vaut 1 si la k-ième paire existe,
                   dans l'ordre graph6 : (0,1),(0,2),(1,2),(0,3),(1,3),(2,3),...
                   Cet ordre est un préfixe de celui de n=10, donc une seule table
                   de paires (PAIRS) sert pour tous les n.
    n    : uint8   nombre de nœuds
    m    : uint8   nombre d'arêtes
Les poids ne sont PAS stockés : ils sont tirés à chaque passage (voir sample_instance).

Méthode de sélection :
  1. Dans chaque cellule (n, m), les structures sont mélangées (graine fixe) puis
     réparties en pools disjoints : test (et val) mis de côté d'abord, train = reste.
     Les cellules minuscules (ex. clique) vont donc au train seulement.
  2. Pour chaque split, le quota est réparti entre les n au prorata de n, puis entre
     les cellules e = m-(n-1) de façon uniforme (cellule 'arbre' e=0 limitée à ~2 %),
     avec plafond = taille du pool. Le surplus des cellules saturées est redistribué
     (water-filling). Les cellules rares sont donc gardées en entier.

Usage :
    python build_mst_dataset.py all    --files graph3c.g6 ... graph10c.g6 --out data/
    python build_mst_dataset.py single --file graph10c.g6 --n-train 300000 --n-test 150000 --out data10/
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

MAX_N = 10
PAIRS = np.array([(i, j) for j in range(1, MAX_N) for i in range(j)], dtype=np.uint8)  # (45, 2)
N_PAIRS = len(PAIRS)
CHUNK = 200_000


# --------------------------------------------------------------------------- #
# 1. Lecture des fichiers graph6 (vectorisée)
# --------------------------------------------------------------------------- #
def load_g6(path):
    """Lit un fichier .g6 (un seul n, longueur de ligne fixe). Retourne (n, bits, m)."""
    raw = np.fromfile(path, dtype=np.uint8)
    if raw[:10].tobytes() == b">>graph6<<":
        raw = raw[10:]
    raw = raw[raw != 13]                       # tolère les fins de ligne CRLF
    if raw[-1] != 10:
        raw = np.append(raw, np.uint8(10))
    n = int(raw[0]) - 63
    if not 2 <= n <= MAX_N:
        raise ValueError(f"{path}: n={n} hors de [2, {MAX_N}]")
    nbits = n * (n - 1) // 2
    nchars = (nbits + 5) // 6
    L = 1 + nchars + 1
    if raw.size % L:
        raise ValueError(f"{path}: taille incompatible avec des lignes de {L} octets "
                         f"(fichier multi-n ou format inattendu ?)")
    arr = raw.reshape(-1, L)
    if not (arr[:, 0] == 63 + n).all() or not (arr[:, -1] == 10).all():
        raise ValueError(f"{path}: toutes les lignes doivent avoir le même n et finir par \\n")

    shifts6 = np.arange(5, -1, -1, dtype=np.uint8)
    shifts = np.arange(nbits, dtype=np.uint64)
    bits_out = np.empty(len(arr), dtype=np.uint64)
    m_out = np.empty(len(arr), dtype=np.uint8)
    for s in range(0, len(arr), CHUNK):
        chars = arr[s:s + CHUNK, 1:1 + nchars]
        if chars.min() < 63 or chars.max() > 126:
            raise ValueError(f"{path}: caractères graph6 invalides")
        v = chars - 63
        b = ((v[:, :, None] >> shifts6) & 1).reshape(len(v), -1)[:, :nbits]
        bits_out[s:s + CHUNK] = (b.astype(np.uint64) << shifts).sum(axis=1, dtype=np.uint64)
        m_out[s:s + CHUNK] = b.sum(axis=1)
    return n, bits_out, m_out


# --------------------------------------------------------------------------- #
# 2. Allocation with caping (water-filling)
# --------------------------------------------------------------------------- #
def water_fill(total, caps, weights):
    """Répartit `total` unités au prorata de `weights`, sans dépasser `caps`.
    Le surplus des éléments saturés est redistribué aux autres. Retourne des entiers."""
    caps = np.asarray(caps, dtype=float)
    w = np.asarray(weights, dtype=float)
    total = min(float(total), caps.sum())
    alloc = np.zeros(len(caps))
    active = (caps > 0) & (w > 0)
    remaining = total
    while remaining > 1e-9 and active.any():
        share = remaining * w * active / (w * active).sum()
        room = caps - alloc
        over = active & (share >= room)
        if not over.any():
            alloc[active] += share[active]
            break
        alloc[over] += room[over]
        remaining -= room[over].sum()
        active &= ~over
    base = np.floor(alloc + 1e-9).astype(np.int64)
    rem = int(round(total)) - int(base.sum())
    for i in np.argsort(-(alloc - base)):
        if rem <= 0:
            break
        if base[i] < caps[i]:
            base[i] += 1
            rem -= 1
    return base


def cell_weights(ncells, tree_share):
    """Poids uniforme sur e = 1..emax ; la cellule e = 0 (arbres) reçoit ~tree_share."""
    w = np.ones(ncells)
    if ncells > 1:
        w[0] = tree_share / (1 - tree_share) * (ncells - 1)
    return w


# --------------------------------------------------------------------------- #
# 3. Construction du dataset
# --------------------------------------------------------------------------- #
def build_dataset(paths, n_train=1_000_000, n_test=500_000, n_val=0,
                  out_dir="data", seed=0, tree_share=0.02,
                  test_pool_frac=0.20, val_pool_frac=0.10):
    """
    Complete pipeline to build a dataset of graph structures from graph6 files.

    Args:
        paths (list of str): List of paths to graph6 files, one per n.
        n_train (int): Number of training samples. If > max available, will be capped.
        n_test (int): Number of test samples. If > max available, will be capped.
        n_val (int): Number of validation samples. If > max available, will be capped.
        out_dir (str): Output directory for the dataset.
        seed (int): Random seed for reproducibility.
        tree_share (float): Share of trees in the dataset.
        test_pool_frac (float): Fraction of test pool to use.
        val_pool_frac (float): Fraction of validation pool to use.
    """
    quotas = {"test": n_test, "val": n_val, "train": n_train}
    pool_frac = {"test": test_pool_frac, "val": val_pool_frac if n_val > 0 else 0.0}

    # --- chargement + découpe en pools disjoints par cellule (n, m) ---
    data = {}      # n -> (bits, m)
    pools = {}     # (split, n, m) -> indices
    for p in paths:
        n, bits, m = load_g6(p)
        if n in data:
            raise ValueError(f"deux fichiers pour n={n}")
        data[n] = (bits, m)
        order = np.argsort(m, kind="stable")
        ms = m[order]
        for mm in range(n - 1, n * (n - 1) // 2 + 1):
            lo, hi = np.searchsorted(ms, mm), np.searchsorted(ms, mm, side="right")
            if hi == lo:
                continue
            idx = order[lo:hi].copy()
            np.random.default_rng([seed, n, mm]).shuffle(idx)   # indépendant de l'ordre des fichiers
            k_test = int(len(idx) * pool_frac["test"])
            k_val = int(len(idx) * pool_frac["val"])
            pools[("test", n, mm)] = idx[:k_test]
            pools[("val", n, mm)] = idx[k_test:k_test + k_val]
            pools[("train", n, mm)] = idx[k_test + k_val:]
    ns = sorted(data)

    # --- allocation et sélection par split ---
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"seed": seed, "tree_share": tree_share, "files": [str(p) for p in paths],
            "pool_frac": pool_frac, "splits": {}}
    for split, quota in quotas.items():
        if quota <= 0:
            continue
        # a) quota réparti entre les n au prorata de n, plafonné par la taille des pools
        cap_n = [sum(len(pools.get((split, n, mm), ())) for mm in range(n - 1, n * (n - 1) // 2 + 1))
                 for n in ns]
        if sum(cap_n) < quota:
            print(f"[warn] split {split}: seulement {sum(cap_n)} structures disponibles (< {quota})")
        budget_n = water_fill(quota, cap_n, ns)

        sel_bits, sel_n, sel_m, counts = [], [], [], {}
        for n, bud in zip(ns, budget_n):
            ms_range = list(range(n - 1, n * (n - 1) // 2 + 1))
            caps = [len(pools.get((split, n, mm), ())) for mm in ms_range]
            alloc = water_fill(bud, caps, cell_weights(len(ms_range), tree_share))
            bits_all, _ = data[n]
            for mm, k in zip(ms_range, alloc):
                if k == 0:
                    continue
                idx = pools[(split, n, mm)][:k]       # pool déjà mélangé
                sel_bits.append(bits_all[idx])
                sel_n.append(np.full(k, n, np.uint8))
                sel_m.append(np.full(k, mm, np.uint8))
                counts[f"{n},{mm}"] = int(k)

        bits = np.concatenate(sel_bits)
        nn = np.concatenate(sel_n)
        mm_ = np.concatenate(sel_m)
        perm = np.random.default_rng([seed, 999, len(split)]).permutation(len(bits))
        np.savez_compressed(out_dir / f"{split}.npz", bits=bits[perm], n=nn[perm], m=mm_[perm])
        meta["splits"][split] = {"total": int(len(bits)),
                                 "per_n": {str(n): int(b) for n, b in zip(ns, budget_n)},
                                 "per_cell(n,m)": counts}
        print(f"{split}: {len(bits)} structures -> {out_dir / (split + '.npz')}")

    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def build_from_file(path, n_train, n_test, out_dir="data_single", **kw):
    """Même pipeline sur UN SEUL fichier .g6 (donc un seul n)."""
    return build_dataset([path], n_train=n_train, n_test=n_test, out_dir=out_dir, **kw)


# --------------------------------------------------------------------------- #
# 4. Utilisation : chargement, décodage, Kruskal
# --------------------------------------------------------------------------- #
def load_split(path):
    z = np.load(path)
    return z["bits"], z["n"], z["m"]


def edges_from_bits(bits):
    """
    Bits uint64 -> edges (n_edges, 2) uint8. 
    => Les arêtes sont triées dans l'ordre canonique graph6.
    """
    edges = [tuple(edge) for k, edge in enumerate(PAIRS)
             if bits & (np.uint64(1) << np.uint64(k))]
    return edges

def count_msts_kirchhoff(bits, n, m, weights):
    """Compte exactement les arbres couvrants de poids minimum.

    Les arêtes sont traitées par groupes de poids égal. Pour chaque groupe,
    Kirchhoff est appliqué au multigraphe obtenu après contraction des
    composantes reliées par des arêtes de poids strictement inférieur.
    """
    n = int(n)
    m = int(m)
    if not 1 <= n <= MAX_N:
        raise ValueError(f"n doit être compris entre 1 et {MAX_N}")
    max_edges = n * (n - 1) // 2
    if not 0 <= m <= max_edges:
        raise ValueError(f"m doit être compris entre 0 et {max_edges}")

    edges = edges_from_bits(bits)
    if len(edges) != m or np.any(edges >= n):
        raise ValueError("bits et m ne décrivent pas les mêmes arêtes pour ce n")
    weights = np.asarray(weights)
    if weights.ndim != 1 or len(weights) != m:
        raise ValueError("weights doit contenir exactement m valeurs")
    if n == 1:
        return 1
    if m < n - 1:
        return 0

    parent = list(range(n))

    def find(vertex):
        while parent[vertex] != vertex:
            parent[vertex] = parent[parent[vertex]]
            vertex = parent[vertex]
        return vertex

    def union(first, second):
        first, second = find(first), find(second)
        if first != second:
            parent[first] = second

    def spanning_tree_count(vertex_count, group_edges):
        if vertex_count <= 1:
            return 1
        laplacian = [[0] * vertex_count for _ in range(vertex_count)]
        for first, second in group_edges:
            laplacian[first][first] += 1
            laplacian[second][second] += 1
            laplacian[first][second] -= 1
            laplacian[second][first] -= 1

        minor = [row[:-1] for row in laplacian[:-1]]
        previous_pivot = 1
        for column in range(vertex_count - 1):
            pivot = next(
                (row for row in range(column, vertex_count - 1)
                 if minor[row][column] != 0),
                None,
            )
            if pivot is None:
                return 0
            if pivot != column:
                minor[column], minor[pivot] = minor[pivot], minor[column]
            pivot_value = minor[column][column]
            for row in range(column + 1, vertex_count - 1):
                for col in range(column + 1, vertex_count - 1):
                    minor[row][col] = (
                        minor[row][col] * pivot_value
                        - minor[row][column] * minor[column][col]
                    ) // previous_pivot
            previous_pivot = pivot_value
        return abs(minor[-1][-1])

    total = 1
    for weight in np.unique(weights):
        group = np.flatnonzero(weights == weight)
        contracted = {}
        auxiliary_edges = []
        for edge_index in group:
            first, second = (find(int(vertex)) for vertex in edges[edge_index])
            if first == second:
                continue
            contracted.setdefault(first, len(contracted))
            contracted.setdefault(second, len(contracted))
            auxiliary_edges.append((contracted[first], contracted[second]))

        if auxiliary_edges:
            component_parent = list(range(len(contracted)))

            def component_find(vertex):
                while component_parent[vertex] != vertex:
                    component_parent[vertex] = component_parent[component_parent[vertex]]
                    vertex = component_parent[vertex]
                return vertex

            for first, second in auxiliary_edges:
                first, second = component_find(first), component_find(second)
                if first != second:
                    component_parent[first] = second

            components = {}
            for vertex in range(len(contracted)):
                components.setdefault(component_find(vertex), []).append(vertex)
            for vertices in components.values():
                vertex_set = set(vertices)
                local_edges = [
                    (first, second)
                    for first, second in auxiliary_edges
                    if first in vertex_set and second in vertex_set
                ]
                remap = {vertex: index for index, vertex in enumerate(vertices)}
                total *= spanning_tree_count(
                    len(vertices),
                    [(remap[first], remap[second]) for first, second in local_edges],
                )

        for edge_index in group:
            union(int(edges[edge_index, 0]), int(edges[edge_index, 1]))

    if len({find(vertex) for vertex in range(n)}) != 1:
        return 0
    return total


def batch_edges(bits):
    """Batch (B,) uint64 -> edges (B, 45, 2) uint8 (arêtes en tête) et mask (B, 45) bool."""
    bits = np.asarray(bits, dtype=np.uint64)
    present = ((bits[:, None] >> np.arange(N_PAIRS, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    order = np.argsort(~present, axis=1, kind="stable")
    return PAIRS[order], np.take_along_axis(present, order, axis=1)


def sort_canonical_edges(edges):
    """
    Sort edges in canonical order (graph6 order).
    Args:
        edges (np.ndarray): Array of shape (m, 2) representing the edges of the graph.
    Returns:
        np.ndarray: Array of shape (m, 2) with edges sorted in canonical order.
    """
    edges = np.sort(edges, axis=1)
    edges = edges[np.lexsort((edges[:, 1], edges[:, 0]))]   # ordre canonique graph6
    return edges


def kruskal(n, edges, weights, seed, k=1):
    """Kruskal, en retournant au plus ``k`` MST distincts.

    If k > 1, the algorithm enumerates all possible MSTs of minimum weight, up to k. The edges are processed in groups of equal weights, and a recursive enumeration is performed to explore all combinations that yield valid MSTs.
    If k == 1, the algorithm simply returns the first MST found, which is guaranteed to be of minimum weight due to the properties of Kruskal's algorithm.    
    
    Args:
        n (int): Number of nodes in the graph.
        edges (np.ndarray): Array of shape (m, 2) representing the edges of the graph.
        weights (np.ndarray): Array of shape (m,) representing the weights of the edges.
        seed (int): Random seed for reproducibility.
        k (int): Maximum number of distinct MSTs to return.
    Returns:
        tuple: An array of shape (number of MSTs, n - 1, 2), containing up to
            k distinct MSTs, and the total weight of the MSTs.
    """
    
    if k < 1:
        raise ValueError("k doit être supérieur ou égal à 1")

    edges = np.asarray(edges, dtype=np.int64)
    weights = np.asarray(weights)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError("edges doit être un tableau de forme (m, 2)")
    if weights.ndim != 1 or len(weights) != len(edges):
        raise ValueError("weights doit contenir un poids par arête")
    if n < 1:
        raise ValueError("n doit être supérieur ou égal à 1")

    rng = np.random.default_rng(seed)
    key = rng.random(len(weights)) if seed is not None else np.arange(len(weights))
    order = np.lexsort((key, weights))

    def find(parent, x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(parent, edge_index):
        first = find(parent, int(edges[edge_index, 0]))
        second = find(parent, int(edges[edge_index, 1]))
        if first == second:
            return False
        parent[first] = second
        return True

    # The usual Kruskal pass is both sufficient and preferable when only one
    # MST is requested. In particular, it cannot lose a valid tree while
    # enumerating equal-weight edge combinations.
    if k == 1:
        parent = list(range(n))
        selected = []
        for edge_index in order:
            if union(parent, int(edge_index)):
                selected.append(int(edge_index))
                if len(selected) == n - 1:
                    break
        if len(selected) != n - 1:
            return np.empty((0, n - 1, 2), dtype=np.int64), 0

        selected_edges = sort_canonical_edges(edges[selected])
        total = int(np.sum(weights[selected]))
        return selected_edges[np.newaxis, ...], total

    groups = []
    start = 0

    while start < len(order):
        end = start + 1
        while end < len(order) and weights[order[end]] == weights[order[start]]:
            end += 1
        groups.append(order[start:end])
        start = end

    states = [(list(range(n)), [])]
    for group in groups:
        next_states = []
        for parent, selected in states:
            rank_parent = parent.copy()
            rank = sum(union(rank_parent, int(edge)) for edge in group)
            group_edges = list(group)
            if rng is not None:
                rng.shuffle(group_edges)

            def enumerate_group(position, current_parent, current_selected):
                if len(next_states) >= k:
                    return
                if position == len(group_edges):
                    if len(current_selected) - len(selected) == rank:
                        next_states.append((current_parent, current_selected))
                    return
                group_selected = len(current_selected) - len(selected)
                if group_selected + len(group_edges) - position < rank:
                    return

                edge = group_edges[position]
                included_parent = current_parent.copy()
                if union(included_parent, int(edge)):
                    enumerate_group(
                        position + 1,
                        included_parent,
                        current_selected + [int(edge)],
                    )
                enumerate_group(position + 1, current_parent, current_selected)

            enumerate_group(0, parent, selected)
        states = next_states

    msts = []
    # Sort the selected edges of each MST in a canonical order and collect them until we have k distinct MSTs or exhaust the states.
    for parent, selected in states:
        if len(selected) != n - 1:
            continue
        chosen = np.asarray(selected, dtype=np.int64)
        ends = np.sort(edges[chosen], axis=1)
        msts.append(sort_canonical_edges(ends))
        if len(msts) == k:
            break

    total = int(np.sum(weights[states[0][1]])) if msts else 0
    return np.asarray(msts, dtype=np.int64).reshape((-1, n - 1, 2)), total


def sample_instance(bits, n, seed, w_max=20, k=1):
    """Instance d'entraînement à partir d'une structure : remap complet + poids frais.
    Retourne edges (m,2), weights (m,), jusqu'à k MST distincts et le poids
    optimal W*. Le tableau des MST a la forme (nb_mst, n-1, 2).
    """
    edges = edges_from_bits(bits)
    edges = seed.permutation(n)[edges]                       # relabellisation des nœuds
    flip = seed.random(len(edges)) < 0.5
    edges[flip] = edges[flip][:, ::-1]                      # ordre des extrémités
    edges = sort_canonical_edges(edges)
    weights = seed.integers(1, w_max + 1, size=len(edges))
    msts, w_star = kruskal(n, edges, weights, seed, k=k)
    return edges, weights, msts, w_star


# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", default="data")
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--n-train", type=int, default=1_000_000)
    common.add_argument("--n-test", type=int, default=500_000)
    common.add_argument("--n-val", type=int, default=0)
    a = sub.add_parser("all", parents=[common])
    a.add_argument("--files", nargs="+", required=True)
    s = sub.add_parser("single", parents=[common])
    s.add_argument("--file", required=True)
    args = ap.parse_args()
    files = args.files if args.cmd == "all" else [args.file]
    build_dataset(files, n_train=args.n_train, n_test=args.n_test, n_val=args.n_val,
                  out_dir=args.out, seed=args.seed)