from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_interaction_matrix(matrix_path: Path, sheet_name: Optional[str] = None):
    if matrix_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(matrix_path, sheet_name=sheet_name if sheet_name is not None else 0)
    elif matrix_path.suffix.lower() == ".csv":
        df = pd.read_csv(matrix_path)
    else:
        raise ValueError(f"Unsupported interaction matrix type: {matrix_path.suffix}")
    target_ids = df.iloc[:, 0].astype(str).tolist()
    drug_ids = [str(c) for c in df.columns[1:]]
    y = df.iloc[:, 1:].to_numpy(dtype=np.int64)
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("Interaction matrix must contain only 0/1 values.")
    return drug_ids, target_ids, y


def load_drug_structure_groups(standardized_smiles_path: Path, drug_ids: List[str]) -> np.ndarray:
    
    if not standardized_smiles_path.exists():
        raise FileNotFoundError(
            f"Standardized SMILES file not found: {standardized_smiles_path}. "
            "Pass the matching drug_feature_cache/drug_smiles_standardized.csv with --standardized-smiles."
        )
    frame = pd.read_csv(standardized_smiles_path, dtype={"drug_id": str, "smiles_model": str})
    required = {"drug_id", "smiles_model"}
    missing_columns = required - set(frame.columns)
    if missing_columns:
        raise ValueError(f"{standardized_smiles_path} is missing columns: {sorted(missing_columns)}")
    if frame["drug_id"].duplicated().any():
        duplicated = frame.loc[frame["drug_id"].duplicated(), "drug_id"].astype(str).tolist()
        raise ValueError(f"Duplicate drug IDs in standardized SMILES table: {duplicated[:10]}")
    frame["drug_id"] = frame["drug_id"].astype(str)
    if frame["smiles_model"].isna().any() or (frame["smiles_model"].str.len() == 0).any():
        raise ValueError("Standardized SMILES table contains missing/empty smiles_model values.")

    smiles_by_id = frame.set_index("drug_id")["smiles_model"].to_dict()
    missing_ids = [drug_id for drug_id in drug_ids if drug_id not in smiles_by_id]
    if missing_ids:
        raise ValueError(
            f"Standardized SMILES table does not cover all interaction-matrix drugs; "
            f"missing {len(missing_ids)} IDs, e.g. {missing_ids[:10]}"
        )
    smiles_to_group: Dict[str, int] = {}
    group_ids = []
    for drug_id in drug_ids:
        smiles = str(smiles_by_id[drug_id])
        if smiles not in smiles_to_group:
            smiles_to_group[smiles] = len(smiles_to_group)
        group_ids.append(smiles_to_group[smiles])
    return np.asarray(group_ids, dtype=np.int64)


def merge_duplicate_drug_rows(
    drug_ids: List[str], y_matrix: np.ndarray, drug_group_ids: np.ndarray
) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray, List[Dict[str, object]]]:
    
    group_to_rows: Dict[int, List[int]] = {}
    for row_idx, group_id in enumerate(np.asarray(drug_group_ids, dtype=np.int64)):
        group_to_rows.setdefault(int(group_id), []).append(row_idx)

    representative_indices: List[int] = []
    original_to_merged = np.empty(len(drug_ids), dtype=np.int64)
    merged_ids: List[str] = []
    aliases: List[Dict[str, object]] = []
    merged_labels = []
    for merged_idx, rows in enumerate(group_to_rows.values()):
        reference = y_matrix[:, rows[0]]
        for row_idx in rows[1:]:
            if not np.array_equal(reference, y_matrix[:, row_idx]):
                raise ValueError(
                    "Cannot merge standardized-identical drug IDs with conflicting interaction labels: "
                    f"{[drug_ids[i] for i in rows]}"
                )
        representative_indices.append(rows[0])
        original_to_merged[rows] = merged_idx
        merged_ids.append(drug_ids[rows[0]])
        merged_labels.append(reference)
        if len(rows) > 1:
            aliases.append({"canonical_drug_id": drug_ids[rows[0]], "merged_drug_ids": [drug_ids[i] for i in rows]})

    return (
        merged_ids,
        np.stack(merged_labels, axis=1).astype(y_matrix.dtype, copy=False),
        np.asarray(representative_indices, dtype=np.int64),
        original_to_merged,
        aliases,
    )


def expand_equivalent_drug_pairs(
    pairs: set[tuple[int, int]], drug_group_ids: Optional[np.ndarray]
) -> set[tuple[int, int]]:
    
    if not pairs or drug_group_ids is None:
        return set(pairs)
    members: Dict[int, List[int]] = {}
    for drug_idx, group_id in enumerate(np.asarray(drug_group_ids, dtype=np.int64)):
        members.setdefault(int(group_id), []).append(int(drug_idx))
    expanded = set(pairs)
    for drug_idx, target_idx in pairs:
        expanded.update((alias_idx, int(target_idx)) for alias_idx in members[int(drug_group_ids[int(drug_idx)])])
    return expanded


def pairs_to_set(pairs_dt: np.ndarray) -> set[tuple[int, int]]:
    return set((int(d), int(t)) for d, t in pairs_dt)


def all_zero_pairs_dt(y_matrix: np.ndarray) -> np.ndarray:
    
    z = np.argwhere(y_matrix == 0)
    return z[:, [1, 0]].astype(np.int64)


def positive_pairs_dt(y_matrix: np.ndarray) -> np.ndarray:
    p = np.argwhere(y_matrix == 1)
    return p[:, [1, 0]].astype(np.int64)


def make_train_label_matrix(n_drugs: int, n_targets: int, train_pos_dt: np.ndarray) -> np.ndarray:
    
    m = np.zeros((n_targets, n_drugs), dtype=np.float32)
    if len(train_pos_dt) > 0:
        m[train_pos_dt[:, 1], train_pos_dt[:, 0]] = 1.0
    return m


def load_graph_cache(graph_dir: Path, device: torch.device):
    drug_x_np = np.load(graph_dir / "drug_all_features.npy").astype(np.float32)
    target_x_np = np.load(graph_dir / "target_all_features.npy").astype(np.float32)
    drug_edge_np = np.load(graph_dir / "drug_edge_index_bidir.npy").astype(np.int64)
    target_edge_np = np.load(graph_dir / "target_edge_index_bidir.npy").astype(np.int64)
    drug_dist = np.load(graph_dir / "drug_distance_matrix.npy").astype(np.float32) if (graph_dir / "drug_distance_matrix.npy").exists() else None
    target_dist = np.load(graph_dir / "target_distance_matrix.npy").astype(np.float32) if (graph_dir / "target_distance_matrix.npy").exists() else None
    drug_edge_weight_np = edge_weights_from_distance(drug_dist, drug_edge_np)
    target_edge_weight_np = edge_weights_from_distance(target_dist, target_edge_np)

    drug_x = torch.tensor(drug_x_np, dtype=torch.float32, device=device)
    target_x = torch.tensor(target_x_np, dtype=torch.float32, device=device)
    drug_edge = torch.tensor(drug_edge_np, dtype=torch.long, device=device)
    target_edge = torch.tensor(target_edge_np, dtype=torch.long, device=device)
    drug_edge_weight = torch.tensor(drug_edge_weight_np, dtype=torch.float32, device=device)
    target_edge_weight = torch.tensor(target_edge_weight_np, dtype=torch.float32, device=device)

    manifest_path = graph_dir / "similarity_graph_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    return drug_x, target_x, drug_edge, target_edge, drug_edge_weight, target_edge_weight, manifest


def load_distance_matrices(graph_dir: Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    drug_path = graph_dir / "drug_distance_matrix.npy"
    target_path = graph_dir / "target_distance_matrix.npy"
    drug_dist = np.load(drug_path).astype(np.float32) if drug_path.exists() else None
    target_dist = np.load(target_path).astype(np.float32) if target_path.exists() else None
    return drug_dist, target_dist


def distance_to_similarity(dist: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if dist is None:
        return None
    d = dist.copy().astype(np.float32)
    finite = d[np.isfinite(d)]
    if finite.size == 0:
        return None
    scale = float(np.median(finite[finite > 0])) if np.any(finite > 0) else 1.0
    scale = max(scale, 1e-6)
    sim = np.exp(-(d ** 2) / (2.0 * scale ** 2)).astype(np.float32)
    np.fill_diagonal(sim, 0.0)
    return sim


def edge_weights_from_distance(dist: Optional[np.ndarray], edge_index: np.ndarray) -> np.ndarray:
    if edge_index.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if dist is None:
        return np.ones((edge_index.shape[1],), dtype=np.float32)
    sim = distance_to_similarity(dist)
    if sim is None:
        return np.ones((edge_index.shape[1],), dtype=np.float32)
    src = edge_index[0].astype(np.int64)
    dst = edge_index[1].astype(np.int64)
    weights = sim[src, dst].astype(np.float32)
    return np.clip(weights, 1e-6, None).astype(np.float32)


def collapse_drug_graph(
    drug_x: torch.Tensor,
    drug_edge: torch.Tensor,
    representative_indices: np.ndarray,
    original_to_merged: np.ndarray,
    drug_dist: Optional[np.ndarray],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[np.ndarray]]:
    
    representatives = np.asarray(representative_indices, dtype=np.int64)
    merged_dist = drug_dist[np.ix_(representatives, representatives)] if drug_dist is not None else None
    original_edges = drug_edge.detach().cpu().numpy().astype(np.int64)
    merged_edges = original_to_merged[original_edges]
    keep = merged_edges[0] != merged_edges[1]
    if np.any(keep):
        merged_edges = np.unique(merged_edges[:, keep].T, axis=0).T.astype(np.int64)
    else:
        merged_edges = np.empty((2, 0), dtype=np.int64)
    weights = edge_weights_from_distance(merged_dist, merged_edges)
    device = drug_x.device
    return (
        drug_x[torch.as_tensor(representatives, dtype=torch.long, device=device)],
        torch.as_tensor(merged_edges, dtype=torch.long, device=device),
        torch.as_tensor(weights, dtype=torch.float32, device=device),
        merged_dist,
    )






def topk_sim(sim: Optional[np.ndarray], k: int) -> Optional[np.ndarray]:
    if sim is None:
        return None
    k = min(k, sim.shape[1] - 1)
    if k <= 0:
        return None
    idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    weights = np.take_along_axis(sim, idx, axis=1)
    order = np.argsort(-weights, axis=1)
    return np.take_along_axis(idx, order, axis=1)


def sample_negatives(
    zero_pairs: np.ndarray,
    n: int,
    rng: np.random.Generator,
    exclude_pairs: Optional[set[tuple[int, int]]] = None,
    drug_group_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    if exclude_pairs:
        excluded = expand_equivalent_drug_pairs(exclude_pairs, drug_group_ids)
        mask = np.array([(int(d), int(t)) not in excluded for d, t in zero_pairs], dtype=bool)
        candidates = zero_pairs[mask]
    else:
        candidates = zero_pairs
    if len(candidates) == 0:
        raise ValueError("No negative candidates available after exclusion.")
    n = min(n, len(candidates))

    idx = rng.choice(len(candidates), size=n, replace=False)
    return candidates[idx]


def sample_ranking_negatives(
    pos_pairs: np.ndarray,
    zero_pairs: np.ndarray,
    rng: np.random.Generator,
    exclude_pairs: Optional[set[tuple[int, int]]] = None,
    same_drug_fraction: float = 0.35,
    same_target_fraction: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    
    if exclude_pairs:
        mask = np.array([(int(d), int(t)) not in exclude_pairs for d, t in zero_pairs], dtype=bool)
        candidates = zero_pairs[mask]
    else:
        candidates = zero_pairs
    if len(pos_pairs) == 0 or len(candidates) == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty((0, 2), dtype=np.int64)

    by_drug: Dict[int, List[int]] = {}
    by_target: Dict[int, List[int]] = {}
    for i, (d, t) in enumerate(candidates):
        by_drug.setdefault(int(d), []).append(i)
        by_target.setdefault(int(t), []).append(i)

    pos_out: List[np.ndarray] = []
    neg_out: List[np.ndarray] = []
    same_drug_fraction = float(np.clip(same_drug_fraction, 0.0, 1.0))
    same_target_fraction = float(np.clip(same_target_fraction, 0.0, 1.0))
    if same_drug_fraction + same_target_fraction > 1.0:
        scale = 1.0 / max(same_drug_fraction + same_target_fraction, 1e-8)
        same_drug_fraction *= scale
        same_target_fraction *= scale

    for pair in np.asarray(pos_pairs, dtype=np.int64):
        d, t = int(pair[0]), int(pair[1])
        r = float(rng.random())
        group: Optional[List[int]]
        if r < same_drug_fraction:
            group = by_drug.get(d)
        elif r < same_drug_fraction + same_target_fraction:
            group = by_target.get(t)
        else:
            group = None
        if group:
            neg_idx = int(group[int(rng.integers(0, len(group)))])
        else:
            neg_idx = int(rng.integers(0, len(candidates)))
        pos_out.append(pair)
        neg_out.append(candidates[neg_idx])

    return np.asarray(pos_out, dtype=np.int64), np.asarray(neg_out, dtype=np.int64)






def make_random_positive_splits(
    pos_pairs: np.ndarray,
    n_splits: int,
    seed: int,
    drug_group_ids: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    
    if drug_group_ids is None:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = [
            (pos_pairs[train_idx].copy(), pos_pairs[test_idx].copy())
            for train_idx, test_idx in splitter.split(pos_pairs)
        ]
        return splits

    rng = np.random.default_rng(seed)
    pair_groups: Dict[Tuple[int, int], List[int]] = {}
    for idx, (drug_idx, target_idx) in enumerate(np.asarray(pos_pairs, dtype=np.int64)):
        key = (int(drug_group_ids[int(drug_idx)]), int(target_idx))
        pair_groups.setdefault(key, []).append(idx)
    blocks = list(pair_groups.values())
    random_order = rng.permutation(len(blocks))
    
    
    random_order = sorted(random_order, key=lambda i: (-len(blocks[int(i)]), rng.random()))
    fold_indices: List[List[int]] = [[] for _ in range(n_splits)]
    for block_idx in random_order:
        smallest = min(map(len, fold_indices))
        choices = [fold for fold, rows in enumerate(fold_indices) if len(rows) == smallest]
        fold = int(rng.choice(choices))
        fold_indices[fold].extend(blocks[int(block_idx)])
    all_indices = np.arange(len(pos_pairs), dtype=np.int64)
    splits = []
    for fold_rows in fold_indices:
        test_idx = np.asarray(fold_rows, dtype=np.int64)
        train_mask = np.ones(len(pos_pairs), dtype=bool)
        train_mask[test_idx] = False
        splits.append((pos_pairs[all_indices[train_mask]].copy(), pos_pairs[test_idx].copy()))
    return splits


def make_degree_stratified_positive_splits(
    pos_pairs: np.ndarray,
    y_matrix: np.ndarray,
    n_splits: int,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    
    drug_degree = y_matrix.sum(axis=0).astype(np.int64)
    target_degree = y_matrix.sum(axis=1).astype(np.int64)

    def degree_bin(degree: int) -> int:
        if degree <= 1:
            return 0
        if degree == 2:
            return 1
        return 2

    strata = np.asarray([
        degree_bin(int(drug_degree[int(d)])) * 3
        + degree_bin(int(target_degree[int(t)]))
        for d, t in pos_pairs
    ], dtype=np.int64)
    _, stratum_counts = np.unique(strata, return_counts=True)
    if len(stratum_counts) == 0 or int(stratum_counts.min()) < int(n_splits):
        return make_random_positive_splits(pos_pairs, n_splits, seed)

    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = [
        (pos_pairs[train_idx].copy(), pos_pairs[test_idx].copy())
        for train_idx, test_idx in splitter.split(pos_pairs, strata)
    ]
    fold_summaries = []
    for _, test_pos in splits:
        fold_summaries.append({
            "n": int(len(test_pos)),
            "drug_deg1": int(np.sum(drug_degree[test_pos[:, 0]] == 1)),
            "target_deg1": int(np.sum(target_degree[test_pos[:, 1]] == 1)),
        })
    return splits


def make_warm_positive_splits(
    pos_pairs: np.ndarray,
    y_matrix: np.ndarray,
    n_splits: int,
    seed: int,
    min_drug_degree: int = 2,
    min_target_degree: int = 2,
    name: str = "warm",
) -> List[Tuple[np.ndarray, np.ndarray]]:
    
    rng = np.random.default_rng(seed)
    drug_deg = y_matrix.sum(axis=0).astype(int)
    target_deg = y_matrix.sum(axis=1).astype(int)
    eligible = np.array([
        i for i, (d, t) in enumerate(pos_pairs)
        if drug_deg[int(d)] >= min_drug_degree and target_deg[int(t)] >= min_target_degree
    ], dtype=np.int64)
    if len(eligible) < n_splits:
        if min_drug_degree > 2 or min_target_degree > 2:
            return make_warm_positive_splits(pos_pairs, y_matrix, n_splits, seed, 2, 2, "warm")
        return make_random_positive_splits(pos_pairs, n_splits, seed)

    
    
    difficulty = []
    for idx in eligible:
        d, t = map(int, pos_pairs[int(idx)])
        difficulty.append((min(drug_deg[d], target_deg[t]), drug_deg[d] + target_deg[t], rng.random(), int(idx)))
    difficulty.sort(key=lambda x: (x[0], x[1], x[2]))
    eligible_sorted = [x[3] for x in difficulty]

    fold_tests: List[List[int]] = [[] for _ in range(n_splits)]
    fold_drug_counts: List[Dict[int, int]] = [dict() for _ in range(n_splits)]
    fold_target_counts: List[Dict[int, int]] = [dict() for _ in range(n_splits)]

    
    
    for idx in eligible_sorted:
        d, t = map(int, pos_pairs[int(idx)])
        for f in sorted(range(n_splits), key=lambda k: (len(fold_tests[k]), fold_drug_counts[k].get(d, 0), fold_target_counts[k].get(t, 0))):
            dc = fold_drug_counts[f].get(d, 0)
            tc = fold_target_counts[f].get(t, 0)
            if dc + 1 < drug_deg[d] and tc + 1 < target_deg[t]:
                fold_tests[f].append(int(idx))
                fold_drug_counts[f][d] = dc + 1
                fold_target_counts[f][t] = tc + 1
                break
        

    splits: List[Tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(len(pos_pairs), dtype=np.int64)
    for f in range(n_splits):
        test_idx = np.array(fold_tests[f], dtype=np.int64)
        if len(test_idx) == 0:
            raise RuntimeError(f"{name} split produced an empty fold. Use --split-mode warm or random.")
        mask = np.ones(len(pos_pairs), dtype=bool)
        mask[test_idx] = False
        train_idx = all_idx[mask]
        splits.append((pos_pairs[train_idx].copy(), pos_pairs[test_idx].copy()))
    return splits


def make_positive_splits(
    pos_pairs: np.ndarray,
    y_matrix: np.ndarray,
    n_splits: int,
    seed: int,
    split_mode: str,
    core_min_drug_degree: int = 2,
    core_min_target_degree: int = 3,
    drug_group_ids: Optional[np.ndarray] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if split_mode == "random":
        return make_random_positive_splits(pos_pairs, n_splits, seed, drug_group_ids)
    if split_mode == "degree_stratified":
        return make_degree_stratified_positive_splits(pos_pairs, y_matrix, n_splits, seed)
    if split_mode == "warm":
        return make_warm_positive_splits(pos_pairs, y_matrix, n_splits, seed, 2, 2, "warm")
    if split_mode == "warm_core":
        return make_warm_positive_splits(
            pos_pairs, y_matrix, n_splits, seed,
            core_min_drug_degree, core_min_target_degree, "warm-core"
        )
    raise ValueError(f"Unknown split_mode: {split_mode}")


def split_validation_positives(
    train_pos: np.ndarray,
    val_fraction: float,
    rng: np.random.Generator,
    split_mode: str = "warm",
    drug_group_ids: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    n = len(train_pos)
    n_val = max(1, int(round(n * val_fraction)))
    if split_mode == "random" or n < 20:
        if drug_group_ids is not None:
            blocks_by_key: Dict[Tuple[int, int], List[int]] = {}
            for idx, (drug_idx, target_idx) in enumerate(np.asarray(train_pos, dtype=np.int64)):
                key = (int(drug_group_ids[int(drug_idx)]), int(target_idx))
                blocks_by_key.setdefault(key, []).append(idx)
            blocks = list(blocks_by_key.values())
            order = rng.permutation(len(blocks))
            val_idx: List[int] = []
            for block_idx in order:
                if len(val_idx) >= n_val:
                    break
                val_idx.extend(blocks[int(block_idx)])
            val_mask = np.zeros(n, dtype=bool)
            val_mask[np.asarray(val_idx, dtype=np.int64)] = True
            return train_pos[~val_mask].copy(), train_pos[val_mask].copy()
        order = rng.permutation(n)
        val_idx = order[:n_val]
        train_idx = order[n_val:]
        return train_pos[train_idx].copy(), train_pos[val_idx].copy()
    if split_mode != "warm":
        raise ValueError(f"Unknown inner validation split_mode: {split_mode}")

    
    
    
    drug_deg: Dict[int, int] = {}
    target_deg: Dict[int, int] = {}
    for d, t in train_pos:
        drug_deg[int(d)] = drug_deg.get(int(d), 0) + 1
        target_deg[int(t)] = target_deg.get(int(t), 0) + 1

    candidates = [
        i for i, (d, t) in enumerate(train_pos)
        if drug_deg[int(d)] >= 2 and target_deg[int(t)] >= 2
    ]
    rng.shuffle(candidates)
    val_idx: List[int] = []
    held_d: Dict[int, int] = {}
    held_t: Dict[int, int] = {}
    for i in candidates:
        d, t = map(int, train_pos[int(i)])
        if len(val_idx) >= n_val:
            break
        if held_d.get(d, 0) + 1 < drug_deg[d] and held_t.get(t, 0) + 1 < target_deg[t]:
            val_idx.append(int(i))
            held_d[d] = held_d.get(d, 0) + 1
            held_t[t] = held_t.get(t, 0) + 1

    if len(val_idx) < max(1, n_val // 2):
        
        order = rng.permutation(n)
        val_idx = order[:n_val].tolist()

    val_mask = np.zeros(n, dtype=bool)
    val_mask[np.array(val_idx, dtype=np.int64)] = True
    return train_pos[~val_mask].copy(), train_pos[val_mask].copy()


def split_selection_and_calibration_pairs(
    val_pos: np.ndarray,
    val_neg: np.ndarray,
    calibration_fraction: float,
    calibration_min_positives: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    val_pos = np.asarray(val_pos, dtype=np.int64)
    val_neg = np.asarray(val_neg, dtype=np.int64)
    if len(val_pos) < 2 or len(val_neg) < 2:
        raise ValueError("At least two validation positives and negatives are required for calibration splitting.")
    if not (0.0 < float(calibration_fraction) < 1.0):
        raise ValueError("calibration_fraction must be in (0, 1).")

    n_calibration = max(
        int(calibration_min_positives),
        int(round(len(val_pos) * float(calibration_fraction))),
    )
    
    n_calibration = min(n_calibration, len(val_pos) - 1, len(val_neg) - 1)
    if n_calibration < 1:
        raise ValueError("Calibration split leaves no selection pair. Reduce calibration_min_positives or calibration_fraction.")

    pos_order = rng.permutation(len(val_pos))
    neg_order = rng.permutation(len(val_neg))
    calibration_pos = val_pos[pos_order[:n_calibration]].copy()
    selection_pos = val_pos[pos_order[n_calibration:]].copy()
    calibration_neg = val_neg[neg_order[:n_calibration]].copy()
    selection_neg = val_neg[neg_order[n_calibration:]].copy()
    if len(selection_pos) == 0 or len(selection_neg) == 0:
        raise ValueError("Calibration split produced an empty selection set.")
    return selection_pos, calibration_pos, selection_neg, calibration_neg


def cold_start_stats(train_pos: np.ndarray, test_pos: np.ndarray) -> Dict[str, float]:
    train_drugs = set(map(int, train_pos[:, 0]))
    train_targets = set(map(int, train_pos[:, 1]))
    cold_d = np.array([int(d) not in train_drugs for d in test_pos[:, 0]], dtype=bool)
    cold_t = np.array([int(t) not in train_targets for t in test_pos[:, 1]], dtype=bool)
    either = cold_d | cold_t
    return {
        "ColdDrugPosRate": float(cold_d.mean()) if len(cold_d) else 0.0,
        "ColdTargetPosRate": float(cold_t.mean()) if len(cold_t) else 0.0,
        "ColdEitherPosRate": float(either.mean()) if len(either) else 0.0,
    }


def cap_pairs_per_drug(pairs_dt: np.ndarray, max_per_drug: int, rng: np.random.Generator) -> np.ndarray:
    
    if pairs_dt is None or len(pairs_dt) == 0 or max_per_drug <= 0:
        return pairs_dt
    grouped: Dict[int, List[np.ndarray]] = {}
    for pair in np.asarray(pairs_dt, dtype=np.int64):
        grouped.setdefault(int(pair[0]), []).append(pair)
    kept: List[np.ndarray] = []
    for items in grouped.values():
        arr = np.asarray(items, dtype=np.int64)
        if len(arr) > max_per_drug:
            idx = rng.choice(len(arr), size=max_per_drug, replace=False)
            arr = arr[idx]
        kept.extend(arr)
    if not kept:
        return pairs_dt
    out = np.asarray(kept, dtype=np.int64)
    rng.shuffle(out)
    return out


def make_cyclic_edge_blocks(
    positive_edges_dt: np.ndarray,
    n_blocks: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    
    edges = np.asarray(positive_edges_dt, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2 or len(edges) == 0:
        raise ValueError("positive_edges_dt must be a non-empty [n, 2] array.")
    n_blocks = int(n_blocks)
    if n_blocks < 2:
        raise ValueError("Cyclic edge masking requires at least two blocks.")
    n_blocks = min(n_blocks, len(edges))
    shuffled = edges[rng.permutation(len(edges))]
    return [np.asarray(block, dtype=np.int64) for block in np.array_split(shuffled, n_blocks)]


def complement_edge_block(
    all_edges_dt: np.ndarray,
    heldout_edges_dt: np.ndarray,
) -> np.ndarray:
    
    heldout = pairs_to_set(heldout_edges_dt)
    kept = np.asarray(
        [edge for edge in np.asarray(all_edges_dt, dtype=np.int64) if (int(edge[0]), int(edge[1])) not in heldout],
        dtype=np.int64,
    )
    if kept.ndim != 2 or kept.shape[1] != 2:
        return np.empty((0, 2), dtype=np.int64)
    return kept


def degree_protected_dropedge(
    edges_dt: np.ndarray,
    n_drugs: int,
    n_targets: int,
    drop_probability: float,
    rng: np.random.Generator,
) -> np.ndarray:
    
    edges = np.asarray(edges_dt, dtype=np.int64)
    p = float(np.clip(drop_probability, 0.0, 0.95))
    if len(edges) == 0 or p <= 0:
        return edges.copy()

    drug_degree = np.bincount(edges[:, 0], minlength=n_drugs)
    target_degree = np.bincount(edges[:, 1], minlength=n_targets)
    droppable = (drug_degree[edges[:, 0]] > 1) & (target_degree[edges[:, 1]] > 1)
    random_drop = rng.random(len(edges)) < p
    keep = ~(droppable & random_drop)
    kept = edges[keep]
    return kept if len(kept) > 0 else edges.copy()



def build_cross_candidate_pairs(
    train_pos_dt: np.ndarray,
    train_y_td: np.ndarray,
    drug_sim: Optional[np.ndarray],
    target_sim: Optional[np.ndarray],
    sim_top_k: int = 3,
    max_candidates_per_node: int = 20,
) -> np.ndarray:
    
    n_targets, n_drugs = train_y_td.shape
    sim_top_k = max(0, int(sim_top_k))
    max_candidates_per_node = max(1, int(max_candidates_per_node))

    pairs: set[tuple[int, int]] = set()
    known_by_drug = [np.where(train_y_td[:, d] > 0)[0].astype(int) for d in range(n_drugs)]
    known_by_target = [np.where(train_y_td[t, :] > 0)[0].astype(int) for t in range(n_targets)]

    
    for d, t in train_pos_dt:
        pairs.add((int(d), int(t)))

    
    if drug_sim is not None and sim_top_k > 0:
        d_neigh = topk_sim(drug_sim, sim_top_k)
        if d_neigh is not None:
            for d in range(n_drugs):
                for sd in d_neigh[d]:
                    for t in known_by_drug[int(sd)]:
                        pairs.add((int(d), int(t)))

    
    if target_sim is not None and sim_top_k > 0:
        t_neigh = topk_sim(target_sim, sim_top_k)
        if t_neigh is not None:
            for t in range(n_targets):
                for st in t_neigh[t]:
                    for d in known_by_target[int(st)]:
                        pairs.add((int(d), int(t)))

    if not pairs:
        pairs = pairs_to_set(train_pos_dt)

    
    
    
    train_pos_set = pairs_to_set(train_pos_dt)

    def pair_score(d: int, t: int) -> float:
        score = 10.0 if (int(d), int(t)) in train_pos_set else 0.0
        known_drugs = known_by_target[int(t)]
        if drug_sim is not None and known_drugs.size:
            score += float(np.max(drug_sim[int(d), known_drugs]))
        known_targets = known_by_drug[int(d)]
        if target_sim is not None and known_targets.size:
            score += float(np.max(target_sim[int(t), known_targets]))
        return score

    def prune_by_axis(pair_set: set[tuple[int, int]], axis: int) -> set[tuple[int, int]]:
        grouped: Dict[int, List[Tuple[int, int]]] = {}
        for d, t in pair_set:
            key = int(d) if axis == 0 else int(t)
            grouped.setdefault(key, []).append((int(d), int(t)))
        kept: set[tuple[int, int]] = set()
        for items in grouped.values():
            unique_items = sorted(set(items), key=lambda item: pair_score(item[0], item[1]), reverse=True)
            known_items = [item for item in unique_items if item in train_pos_set]
            rest = [item for item in unique_items if item not in train_pos_set]
            keep = known_items + rest[: max(0, max_candidates_per_node - len(known_items))]
            kept.update(keep)
        return kept

    pruned = prune_by_axis(pairs, axis=0)
    pruned = prune_by_axis(pruned, axis=1)

    out = np.asarray(sorted(pruned), dtype=np.int64)
    if out.ndim != 2 or out.shape[1] != 2 or len(out) == 0:
        out = train_pos_dt.astype(np.int64)
    return out


def make_cross_context_tensors(
    candidate_pairs: np.ndarray,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {
        "candidate_pairs": torch.tensor(candidate_pairs, dtype=torch.long, device=device),
    }






class WeightedGraphBlock(nn.Module):
    

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.self_lin = nn.Linear(dim, dim)
        self.neigh_lin = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim * 2, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        if edge_index.numel() == 0:
            return x
        src, dst = edge_index[0], edge_index[1]
        if edge_weight is None:
            edge_weight = torch.ones(src.numel(), dtype=x.dtype, device=x.device)
        else:
            edge_weight = edge_weight.to(dtype=x.dtype, device=x.device).clamp_min(1e-8)
        agg = torch.zeros_like(x)
        agg.index_add_(0, dst, x[src] * edge_weight.unsqueeze(-1))
        deg = torch.zeros(x.shape[0], 1, dtype=x.dtype, device=x.device)
        deg.index_add_(0, dst, edge_weight.unsqueeze(-1))
        agg = agg / deg.clamp_min(1e-8)
        h = self.self_lin(x) + self.neigh_lin(agg)
        h = F.gelu(h)
        h = F.dropout(h, p=self.dropout, training=self.training)
        g = torch.sigmoid(self.gate(torch.cat([x, agg], dim=-1)))
        return self.norm(x + g * h)


class EntityEncoder(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int, dropout: float, graph_layers: int) -> None:
        super().__init__()
        self.project = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        self.graph_layers = nn.ModuleList([WeightedGraphBlock(embed_dim, dropout) for _ in range(graph_layers)])

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.project(x)
        for layer in self.graph_layers:
            h = layer(h, edge_index, edge_weight)
        return h


class DynamicCrossGraphBlock(nn.Module):
    

    def __init__(self, dim: int, dropout: float, top_k: int = 5, temperature: float = 0.7) -> None:
        super().__init__()
        self.top_k = int(top_k)
        self.temperature = float(max(temperature, 1e-4))
        selector_dim = dim * 4 + 1  
        self.selector = nn.Sequential(
            nn.LayerNorm(selector_dim),
            nn.Linear(selector_dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        self.t_to_d = nn.Linear(dim, dim)
        self.d_to_t = nn.Linear(dim, dim)
        self.d_gate = nn.Linear(dim * 2, dim)
        self.t_gate = nn.Linear(dim * 2, dim)
        self.d_norm = nn.LayerNorm(dim)
        self.t_norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def _candidate_scores(self, drug_z: torch.Tensor, target_z: torch.Tensor, context: Dict[str, torch.Tensor]):
        pairs = context["candidate_pairs"]
        d_idx = pairs[:, 0]
        t_idx = pairs[:, 1]
        d = drug_z[d_idx]
        t = target_z[t_idx]
        cos = F.cosine_similarity(d, t, dim=-1, eps=1e-8).unsqueeze(-1)
        selector_in = torch.cat([d, t, d * t, torch.abs(d - t), cos], dim=-1)
        score = self.selector(selector_in).squeeze(-1)
        return score, d_idx, t_idx

    def forward(self, drug_z: torch.Tensor, target_z: torch.Tensor, context: Optional[Dict[str, torch.Tensor]]):
        if context is None or "candidate_pairs" not in context or context["candidate_pairs"].numel() == 0:
            return drug_z, target_z

        scores, d_idx, t_idx = self._candidate_scores(drug_z, target_z, context)
        d_cross = torch.zeros_like(drug_z)
        t_cross = torch.zeros_like(target_z)

        unique_d = torch.unique(d_idx).detach().cpu().tolist()
        for d_value in unique_d:
            idx = torch.nonzero(d_idx == int(d_value), as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            k = min(self.top_k, int(idx.numel()))
            top_local = torch.topk(scores[idx], k=k, largest=True).indices
            top_idx = idx[top_local]
            weights = F.softmax(scores[top_idx] / self.temperature, dim=0)
            msg = self.t_to_d(target_z[t_idx[top_idx]])
            d_cross[int(d_value)] = torch.sum(weights.unsqueeze(-1) * msg, dim=0)

        unique_t = torch.unique(t_idx).detach().cpu().tolist()
        for t_value in unique_t:
            idx = torch.nonzero(t_idx == int(t_value), as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            k = min(self.top_k, int(idx.numel()))
            top_local = torch.topk(scores[idx], k=k, largest=True).indices
            top_idx = idx[top_local]
            weights = F.softmax(scores[top_idx] / self.temperature, dim=0)
            msg = self.d_to_t(drug_z[d_idx[top_idx]])
            t_cross[int(t_value)] = torch.sum(weights.unsqueeze(-1) * msg, dim=0)

        d_msg = F.dropout(F.gelu(d_cross), p=self.dropout, training=self.training)
        t_msg = F.dropout(F.gelu(t_cross), p=self.dropout, training=self.training)
        d_gate = torch.sigmoid(self.d_gate(torch.cat([drug_z, d_cross], dim=-1)))
        t_gate = torch.sigmoid(self.t_gate(torch.cat([target_z, t_cross], dim=-1)))
        drug_out = self.d_norm(drug_z + d_gate * d_msg)
        target_out = self.t_norm(target_z + t_gate * t_msg)
        return drug_out, target_out


class InteractionGATBlock(nn.Module):
    

    def __init__(self, dim: int, dropout: float, heads: int = 2) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("Interaction embedding dimension must be divisible by attention heads.")
        self.heads = int(heads)
        self.head_dim = dim // self.heads
        self.drug_self = nn.Linear(dim, dim)
        self.target_self = nn.Linear(dim, dim)
        self.drug_query = nn.Linear(dim, dim, bias=False)
        self.target_key_for_drug = nn.Linear(dim, dim, bias=False)
        self.target_value_for_drug = nn.Linear(dim, dim, bias=False)
        self.target_query = nn.Linear(dim, dim, bias=False)
        self.drug_key_for_target = nn.Linear(dim, dim, bias=False)
        self.drug_value_for_target = nn.Linear(dim, dim, bias=False)
        self.drug_norm = nn.LayerNorm(dim)
        self.target_norm = nn.LayerNorm(dim)
        self.drug_context_norm = nn.LayerNorm(dim)
        self.target_context_norm = nn.LayerNorm(dim)
        self.drug_blend_logit = nn.Parameter(torch.tensor(-1.3862944))
        self.target_blend_logit = nn.Parameter(torch.tensor(-1.3862944))
        self.dropout = float(dropout)

    @staticmethod
    def _segment_attention(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        query_index: torch.Tensor,
        source_index: torch.Tensor,
        destination_index: torch.Tensor,
        n_destination: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        heads = query.shape[1]
        head_dim = query.shape[2]
        aggregated = value.new_zeros((n_destination, heads, head_dim))
        degree = value.new_zeros((n_destination, 1))
        if source_index.numel() == 0:
            return aggregated.reshape(n_destination, heads * head_dim), degree

        scores = (
            query[query_index] * key[source_index]
        ).sum(dim=-1) / float(max(1, head_dim)) ** 0.5
        scores = F.leaky_relu(scores, negative_slope=0.2)
        weights = torch.zeros_like(scores)
        for node_id in torch.unique(destination_index).detach().cpu().tolist():
            edge_ids = torch.nonzero(destination_index == int(node_id), as_tuple=False).view(-1)
            weights[edge_ids] = F.softmax(scores[edge_ids], dim=0)
        weighted_value = value[source_index] * weights.unsqueeze(-1)
        aggregated.index_add_(0, destination_index, weighted_value)
        degree.index_add_(
            0,
            destination_index,
            torch.ones((source_index.numel(), 1), dtype=value.dtype, device=value.device),
        )
        return aggregated.reshape(n_destination, heads * head_dim), degree

    def forward(
        self,
        drug_z: torch.Tensor,
        target_z: torch.Tensor,
        observed_edges_dt: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if observed_edges_dt is None or observed_edges_dt.numel() == 0:
            return drug_z, target_z, torch.zeros_like(drug_z), torch.zeros_like(target_z)

        d_idx = observed_edges_dt[:, 0]
        t_idx = observed_edges_dt[:, 1]
        drug_query = self.drug_query(drug_z).view(drug_z.shape[0], self.heads, self.head_dim)
        target_key = self.target_key_for_drug(target_z).view(target_z.shape[0], self.heads, self.head_dim)
        target_value = self.target_value_for_drug(target_z).view(target_z.shape[0], self.heads, self.head_dim)
        target_query = self.target_query(target_z).view(target_z.shape[0], self.heads, self.head_dim)
        drug_key = self.drug_key_for_target(drug_z).view(drug_z.shape[0], self.heads, self.head_dim)
        drug_value = self.drug_value_for_target(drug_z).view(drug_z.shape[0], self.heads, self.head_dim)

        drug_context_raw, drug_degree = self._segment_attention(
            drug_query,
            target_key,
            target_value,
            query_index=d_idx,
            source_index=t_idx,
            destination_index=d_idx,
            n_destination=drug_z.shape[0],
        )
        target_context_raw, target_degree = self._segment_attention(
            target_query,
            drug_key,
            drug_value,
            query_index=t_idx,
            source_index=d_idx,
            destination_index=t_idx,
            n_destination=target_z.shape[0],
        )
        drug_context = torch.where(
            drug_degree > 0,
            self.drug_context_norm(drug_context_raw),
            torch.zeros_like(drug_context_raw),
        )
        target_context = torch.where(
            target_degree > 0,
            self.target_context_norm(target_context_raw),
            torch.zeros_like(target_context_raw),
        )
        drug_update = F.gelu(self.drug_self(drug_z) + drug_context)
        target_update = F.gelu(self.target_self(target_z) + target_context)
        drug_update = F.dropout(drug_update, p=self.dropout, training=self.training)
        target_update = F.dropout(target_update, p=self.dropout, training=self.training)

        drug_candidate = self.drug_norm(drug_z + drug_update)
        target_candidate = self.target_norm(target_z + target_update)
        drug_blend = torch.sigmoid(self.drug_blend_logit)
        target_blend = torch.sigmoid(self.target_blend_logit)
        drug_mixed = drug_z + drug_blend * (drug_candidate - drug_z)
        target_mixed = target_z + target_blend * (target_candidate - target_z)
        drug_out = torch.where(drug_degree > 0, drug_mixed, drug_z)
        target_out = torch.where(target_degree > 0, target_mixed, target_z)
        return drug_out, target_out, drug_context, target_context


class SparseDTIModel(nn.Module):
    def __init__(
        self,
        drug_dim: int,
        target_dim: int,
        embed_dim: int = 48,
        dropout: float = 0.40,
        graph_layers: int = 1,
        use_dcba: bool = True,
        cross_layers: int = 1,
        cross_top_k: int = 5,
        cross_temperature: float = 0.7,
        proto_dim: int = 32,
        dti_dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.drug_encoder = EntityEncoder(drug_dim, embed_dim, dropout, graph_layers)
        self.target_encoder = EntityEncoder(target_dim, embed_dim, dropout, graph_layers)
        self.use_dcba = bool(use_dcba)
        self.cross_layers = nn.ModuleList([
            DynamicCrossGraphBlock(embed_dim, dropout, top_k=cross_top_k, temperature=cross_temperature)
            for _ in range(max(0, int(cross_layers)))
        ])
        self.interaction_gat = InteractionGATBlock(embed_dim, dti_dropout, heads=2)

        
        
        self.pair_dim = embed_dim * 9 + 3
        
        
        
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.pair_dim),
            nn.Linear(self.pair_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, 1),
        )
        self.proto_dim = int(max(2, proto_dim))
        self.proto_head = nn.Sequential(
            nn.LayerNorm(self.pair_dim),
            nn.Linear(self.pair_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, self.proto_dim),
        )
        self.proto_pos: Optional[torch.Tensor] = None

    def encode_similarity(
        self,
        drug_x,
        drug_edge,
        target_x,
        target_edge,
        drug_edge_weight=None,
        target_edge_weight=None,
    ):
        d = self.drug_encoder(drug_x, drug_edge, drug_edge_weight)
        t = self.target_encoder(target_x, target_edge, target_edge_weight)
        return d, t

    def encode_stages(
        self,
        drug_x,
        drug_edge,
        target_x,
        target_edge,
        cross_context=None,
        dti_edges_dt=None,
        drug_edge_weight=None,
        target_edge_weight=None,
    ):
        drug_base, target_base = self.encode_similarity(
            drug_x,
            drug_edge,
            target_x,
            target_edge,
            drug_edge_weight=drug_edge_weight,
            target_edge_weight=target_edge_weight,
        )
        drug_pre, target_pre = drug_base, target_base
        if self.use_dcba and cross_context is not None:
            for layer in self.cross_layers:
                drug_pre, target_pre = layer(drug_pre, target_pre, cross_context)
        drug_post, target_post, drug_context, target_context = self.interaction_gat(
            drug_pre,
            target_pre,
            dti_edges_dt,
        )
        return drug_post, target_post, drug_context, target_context

    def pair_features_from_embeddings(
        self,
        drug_z,
        target_z,
        pairs_dt,
        drug_context=None,
        target_context=None,
    ):
        if drug_context is None:
            drug_context = torch.zeros_like(drug_z)
        if target_context is None:
            target_context = torch.zeros_like(target_z)
        d = drug_z[pairs_dt[:, 0]]
        t = target_z[pairs_dt[:, 1]]
        m_d = drug_context[pairs_dt[:, 0]]
        m_t = target_context[pairs_dt[:, 1]]
        cos_dt = F.cosine_similarity(d, t, dim=-1, eps=1e-8).unsqueeze(-1)
        cos_mdt = F.cosine_similarity(m_d, t, dim=-1, eps=1e-8).unsqueeze(-1)
        cos_dmt = F.cosine_similarity(d, m_t, dim=-1, eps=1e-8).unsqueeze(-1)
        return torch.cat([
            d,
            t,
            m_d,
            m_t,
            d * t,
            m_d * t,
            d * m_t,
            torch.abs(m_d - t),
            torch.abs(d - m_t),
            cos_dt,
            cos_mdt,
            cos_dmt,
        ], dim=-1)

    def set_prototypes(self, proto_pos: Optional[torch.Tensor]) -> None:
        self.proto_pos = None if proto_pos is None else proto_pos.detach()

    def prototype_embeddings(self, pair_features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proto_head(pair_features), p=2, dim=-1, eps=1e-8)

    @staticmethod
    def _chunk_prototypes(features: torch.Tensor, k: int) -> Optional[torch.Tensor]:
        if features is None or features.numel() == 0:
            return None
        k_eff = min(max(1, int(k)), int(features.shape[0]))
        features = F.normalize(features, p=2, dim=-1, eps=1e-8)
        
        
        order = torch.argsort(features[:, 0])
        chunks = torch.chunk(features[order], k_eff, dim=0)
        protos = [F.normalize(chunk.mean(dim=0), p=2, dim=0, eps=1e-8) for chunk in chunks if chunk.numel() > 0]
        return F.normalize(torch.stack(protos, dim=0), p=2, dim=-1, eps=1e-8) if protos else None

    def update_prototypes_from_embeddings(
        self,
        drug_z: torch.Tensor,
        target_z: torch.Tensor,
        pos_pairs_np: np.ndarray,
        pos_k: int,
        momentum: float = 0.95,
        drug_context: Optional[torch.Tensor] = None,
        target_context: Optional[torch.Tensor] = None,
    ) -> None:
        if pos_pairs_np is None or len(pos_pairs_np) == 0:
            return
        device = drug_z.device
        was_training = self.proto_head.training
        with torch.no_grad():
            self.proto_head.eval()
            try:
                pos_pairs_t = torch.tensor(pos_pairs_np, dtype=torch.long, device=device)
                z_pos_pair = self.pair_features_from_embeddings(
                    drug_z,
                    target_z,
                    pos_pairs_t,
                    drug_context=drug_context,
                    target_context=target_context,
                )
                z_pos = self.prototype_embeddings(z_pos_pair)
                new_pos = self._chunk_prototypes(z_pos, pos_k)
                if new_pos is None:
                    return
                if self.proto_pos is None or self.proto_pos.shape != new_pos.shape:
                    self.proto_pos = new_pos.detach()
                else:
                    m = float(np.clip(momentum, 0.0, 0.999))
                    old = self.proto_pos.to(device=device, dtype=new_pos.dtype)
                    self.proto_pos = F.normalize(m * old + (1.0 - m) * new_pos, p=2, dim=-1, eps=1e-8).detach()
            finally:
                self.proto_head.train(was_training)

    def prototype_distances(self, pair_features: torch.Tensor) -> torch.Tensor:
        if self.proto_pos is None:
            return pair_features.new_zeros(pair_features.shape[0])
        z = self.prototype_embeddings(pair_features)
        proto_pos = self.proto_pos.to(device=pair_features.device, dtype=pair_features.dtype)
        return torch.cdist(z, proto_pos, p=2).pow(2).min(dim=1).values

    def prototype_contrastive_loss(
        self,
        pair_features: torch.Tensor,
        labels: torch.Tensor,
        margin: float = 0.5,
        neg_weight: float = 0.25,
    ) -> torch.Tensor:
        if self.proto_pos is None:
            return pair_features.new_tensor(0.0)
        d_pos = self.prototype_distances(pair_features)
        labels = labels.float()
        pos_loss = d_pos * labels
        neg_loss = F.relu(float(margin) - d_pos).pow(2) * (1.0 - labels)
        neg_weight_t = pair_features.new_tensor(float(max(0.0, neg_weight)))
        denom = labels.sum() + neg_weight_t * (1.0 - labels).sum()
        return (pos_loss.sum() + neg_weight_t * neg_loss.sum()) / denom.clamp_min(1.0)

    def logits_from_pair_features(self, pair_features: torch.Tensor) -> torch.Tensor:
        return self.classifier(pair_features).squeeze(-1)

    def probabilities_from_pair_features(self, pair_features: torch.Tensor) -> torch.Tensor:
        
        return torch.sigmoid(self.logits_from_pair_features(pair_features))

    def logits_from_embeddings(
        self,
        drug_z,
        target_z,
        pairs_dt,
        drug_context=None,
        target_context=None,
    ):
        joint_representation = self.pair_features_from_embeddings(
            drug_z,
            target_z,
            pairs_dt,
            drug_context=drug_context,
            target_context=target_context,
        )
        return self.logits_from_pair_features(joint_representation)

    def forward(
        self,
        drug_x,
        drug_edge,
        target_x,
        target_edge,
        pairs_dt,
        dti_edges_dt=None,
        cross_context=None,
        drug_edge_weight=None,
        target_edge_weight=None,
    ):
        d, t, d_context, t_context = self.encode_stages(
            drug_x,
            drug_edge,
            target_x,
            target_edge,
            cross_context,
            dti_edges_dt=dti_edges_dt,
            drug_edge_weight=drug_edge_weight,
            target_edge_weight=target_edge_weight,
        )
        return self.logits_from_embeddings(
            d,
            t,
            pairs_dt,
            drug_context=d_context,
            target_context=t_context,
        )

    def predict_proba(
        self,
        drug_x,
        drug_edge,
        target_x,
        target_edge,
        pairs_dt,
        dti_edges_dt=None,
        cross_context=None,
        drug_edge_weight=None,
        target_edge_weight=None,
    ) -> torch.Tensor:
        
        logits = self.forward(
            drug_x,
            drug_edge,
            target_x,
            target_edge,
            pairs_dt,
            dti_edges_dt=dti_edges_dt,
            cross_context=cross_context,
            drug_edge_weight=drug_edge_weight,
            target_edge_weight=target_edge_weight,
        )
        return torch.sigmoid(logits)






def safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else float("nan")


def safe_aupr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else float("nan")


def metric_dict(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_score >= threshold).astype(np.int64)
    return {
        "AUC": safe_auc(y_true, y_score),
        "AUPR": safe_aupr(y_true, y_score),
        "ACC": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-score": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def best_threshold(
    y_true: np.ndarray,
    y_score: np.ndarray,
    objective: str = "aupr",
    min_precision: float = 0.55,
    max_recall: float = 0.95,
    max_pred_positive_rate: float = 0.75,
    min_quantile: float = 0.05,
) -> float:
    
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=np.float32)
    qs = np.linspace(max(0.001, float(min_quantile)), 0.995, 240)
    thresholds = np.unique(np.quantile(y_score, qs))
    if thresholds.size == 0:
        return 0.5

    def score_for_objective(pred: np.ndarray) -> float:
        if objective in {"f1", "aupr", "constrained_f1"}:
            return f1_score(y_true, pred, zero_division=0)
        raise ValueError(objective)

    best_t = float(np.median(y_score))
    best_tuple = (-1e18, -1e18, -1e18)
    candidates_found = False

    
    for t in thresholds:
        pred = y_score >= t
        pos_rate = float(pred.mean())
        if pos_rate <= 1e-12:
            continue
        p = float(precision_score(y_true, pred, zero_division=0))
        r = float(recall_score(y_true, pred, zero_division=0))
        if p + 1e-12 < float(min_precision):
            continue
        if r > float(max_recall) + 1e-12:
            continue
        if pos_rate > float(max_pred_positive_rate) + 1e-12:
            continue
        val = score_for_objective(pred)
        
        cand = (float(val), p, -abs(pos_rate - 0.50))
        if cand > best_tuple:
            best_tuple = cand
            best_t = float(t)
            candidates_found = True

    if candidates_found:
        return best_t

    
    
    best_tuple = (-1e18, -1e18, -1e18)
    for t in thresholds:
        pred = y_score >= t
        pos_rate = float(pred.mean())
        if pos_rate <= 1e-12 or pos_rate > float(max_pred_positive_rate) + 1e-12:
            continue
        p = float(precision_score(y_true, pred, zero_division=0))
        r = float(recall_score(y_true, pred, zero_division=0))
        val = score_for_objective(pred)
        cand = (float(val), p, -max(0.0, r - 0.95))
        if cand > best_tuple:
            best_tuple = cand
            best_t = float(t)
    return best_t


def transfer_threshold_between_models(
    source_reference_scores: np.ndarray,
    destination_reference_scores: np.ndarray,
    source_threshold: float,
) -> Tuple[float, float]:
    
    source = np.asarray(source_reference_scores, dtype=np.float64).reshape(-1)
    destination = np.asarray(destination_reference_scores, dtype=np.float64).reshape(-1)
    if len(source) == 0 or len(source) != len(destination):
        raise ValueError("Threshold transfer requires equally sized, non-empty reference scores.")
    if not np.all(np.isfinite(source)) or not np.all(np.isfinite(destination)):
        raise ValueError("Threshold transfer reference scores must be finite.")
    below = float(np.sum(source < float(source_threshold)))
    equal = float(np.sum(source == float(source_threshold)))
    quantile = (below + 0.5 * equal) / float(len(source))
    quantile = float(
        np.clip(quantile, 1.0 / (2.0 * len(source)), 1.0 - 1.0 / (2.0 * len(source)))
    )
    return float(np.quantile(destination, quantile)), quantile


def threshold_kwargs_from_args(args: argparse.Namespace) -> Dict[str, float]:
    return {
        "min_precision": float(args.threshold_min_precision),
        "max_recall": float(args.threshold_max_recall),
        "max_pred_positive_rate": float(args.threshold_max_pred_positive_rate),
        "min_quantile": float(args.threshold_min_quantile),
    }


def evaluate(
    model: SparseDTIModel,
    graph_tensors,
    pairs_dt: np.ndarray,
    labels: np.ndarray,
    train_pos_edges_t: torch.Tensor,
    device: torch.device,
    threshold: Optional[float] = None,
    threshold_objective: str = "constrained_f1",
    threshold_kwargs: Optional[Dict[str, float]] = None,
    cross_context: Optional[Dict[str, torch.Tensor]] = None,
):
    drug_x, target_x, drug_edge, target_edge, drug_edge_weight, target_edge_weight = graph_tensors
    model.eval()
    pairs_t = torch.tensor(pairs_dt, dtype=torch.long, device=device)
    with torch.no_grad():
        probabilities = model.predict_proba(
            drug_x, drug_edge, target_x, target_edge,
            pairs_t, train_pos_edges_t, cross_context=cross_context,
            drug_edge_weight=drug_edge_weight, target_edge_weight=target_edge_weight,
        )
        scores = probabilities.detach().cpu().numpy().astype(np.float32)
    if threshold is None:
        threshold = best_threshold(labels, scores, threshold_objective, **(threshold_kwargs or {}))
    return metric_dict(labels, scores, threshold), scores, float(threshold)



def predict_neural_raw_scores(
    model: SparseDTIModel,
    graph_tensors,
    pairs_dt: np.ndarray,
    train_pos_edges_t: torch.Tensor,
    device: torch.device,
    cross_context: Optional[Dict[str, torch.Tensor]] = None,
) -> np.ndarray:
    drug_x, target_x, drug_edge, target_edge, drug_edge_weight, target_edge_weight = graph_tensors
    model.eval()
    pairs_t = torch.tensor(pairs_dt, dtype=torch.long, device=device)
    with torch.no_grad():
        probabilities = model.predict_proba(
            drug_x, drug_edge, target_x, target_edge,
            pairs_t, train_pos_edges_t, cross_context=cross_context,
            drug_edge_weight=drug_edge_weight, target_edge_weight=target_edge_weight,
        )
        return probabilities.detach().cpu().numpy().astype(np.float32)

def pairwise_ranking_loss(pos_logits: torch.Tensor, neg_logits: torch.Tensor, margin: float = 0.5) -> torch.Tensor:
    if pos_logits.numel() == 0 or neg_logits.numel() == 0:
        return pos_logits.new_tensor(0.0)
    return F.softplus(float(margin) - (pos_logits - neg_logits)).mean()


def train_cyclic_mask_block(
    model: SparseDTIModel,
    all_train_pos: np.ndarray,
    supervision_pos: np.ndarray,
    zero_pairs: np.ndarray,
    negative_exclude: set[tuple[int, int]],
    graph_tensors,
    drug_sim: Optional[np.ndarray],
    target_sim: Optional[np.ndarray],
    args: argparse.Namespace,
    rng: np.random.Generator,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    negative_ratio: float,
    proto_active: bool,
) -> Dict[str, float]:
    
    n_drugs = graph_tensors[0].shape[0]
    n_targets = graph_tensors[1].shape[0]
    message_pos = complement_edge_block(all_train_pos, supervision_pos)
    if pairs_to_set(supervision_pos) & pairs_to_set(message_pos):
        raise RuntimeError("Leakage audit failed: supervised and propagated positives overlap.")

    message_y_td = make_train_label_matrix(n_drugs, n_targets, message_pos)
    update_candidate_pairs = build_cross_candidate_pairs(
        message_pos,
        message_y_td,
        drug_sim,
        target_sim,
        sim_top_k=args.cross_sim_top_k,
        max_candidates_per_node=args.cross_max_candidates_per_node,
    )
    update_cross_context = make_cross_context_tensors(update_candidate_pairs, device)
    propagation_pos = degree_protected_dropedge(
        message_pos,
        n_drugs,
        n_targets,
        args.dti_edge_dropout,
        rng,
    )
    propagation_edges_t = torch.tensor(propagation_pos, dtype=torch.long, device=device)

    n_train_neg = max(1, int(round(len(supervision_pos) * float(negative_ratio))))
    train_neg = sample_negatives(
        zero_pairs,
        n_train_neg,
        rng,
        exclude_pairs=negative_exclude,
    )
    train_pairs = np.vstack([supervision_pos, train_neg]).astype(np.int64)
    train_labels = np.concatenate([
        np.ones(len(supervision_pos), dtype=np.float32),
        np.zeros(len(train_neg), dtype=np.float32),
    ])
    order = rng.permutation(len(train_labels))
    train_pairs = train_pairs[order]
    train_labels = train_labels[order]
    train_pairs_t = torch.tensor(train_pairs, dtype=torch.long, device=device)
    train_labels_t = torch.tensor(train_labels, dtype=torch.float32, device=device)

    drug_x, target_x, drug_edge, target_edge, drug_edge_weight, target_edge_weight = graph_tensors
    model.train()
    optimizer.zero_grad()
    drug_z, target_z, drug_context, target_context = model.encode_stages(
        drug_x,
        drug_edge,
        target_x,
        target_edge,
        cross_context=update_cross_context,
        dti_edges_dt=propagation_edges_t,
        drug_edge_weight=drug_edge_weight,
        target_edge_weight=target_edge_weight,
    )

    if proto_active:
        proto_pos_update = cap_pairs_per_drug(
            supervision_pos,
            args.proto_max_pairs_per_drug,
            rng,
        )
        model.update_prototypes_from_embeddings(
            drug_z,
            target_z,
            proto_pos_update,
            pos_k=args.proto_pos_k,
            momentum=args.proto_momentum,
            drug_context=drug_context,
            target_context=target_context,
        )

    train_pair_features = model.pair_features_from_embeddings(
        drug_z,
        target_z,
        train_pairs_t,
        drug_context=drug_context,
        target_context=target_context,
    )
    logits = model.logits_from_pair_features(train_pair_features)
    loss = F.binary_cross_entropy_with_logits(logits, train_labels_t)

    if args.ranking_loss_weight > 0:
        rank_pos_np, rank_neg_np = sample_ranking_negatives(
            supervision_pos,
            zero_pairs,
            rng,
            exclude_pairs=negative_exclude,
            same_drug_fraction=args.ranking_same_drug_fraction,
            same_target_fraction=args.ranking_same_target_fraction,
        )
        if len(rank_pos_np) > 0:
            rank_pos_t = torch.tensor(rank_pos_np, dtype=torch.long, device=device)
            rank_neg_t = torch.tensor(rank_neg_np, dtype=torch.long, device=device)
            rank_pos_features = model.pair_features_from_embeddings(
                drug_z,
                target_z,
                rank_pos_t,
                drug_context=drug_context,
                target_context=target_context,
            )
            rank_neg_features = model.pair_features_from_embeddings(
                drug_z,
                target_z,
                rank_neg_t,
                drug_context=drug_context,
                target_context=target_context,
            )
            loss = loss + args.ranking_loss_weight * pairwise_ranking_loss(
                model.logits_from_pair_features(rank_pos_features),
                model.logits_from_pair_features(rank_neg_features),
                margin=args.ranking_margin,
            )

    if proto_active and args.proto_loss_weight > 0:
        loss = loss + args.proto_loss_weight * model.prototype_contrastive_loss(
            train_pair_features,
            train_labels_t,
            margin=args.proto_margin,
            neg_weight=args.proto_neg_loss_weight,
        )
    if args.embedding_l2 > 0:
        loss = loss + args.embedding_l2 * (drug_z.pow(2).mean() + target_z.pow(2).mean())

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
    optimizer.step()
    return {
        "loss": float(loss.detach().cpu()),
        "supervised": float(len(supervision_pos)),
        "message": float(len(message_pos)),
        "propagated": float(len(propagation_pos)),
        "negatives": float(len(train_neg)),
        "candidates": float(len(update_candidate_pairs)),
    }


def refit_with_cyclic_updates(
    model: SparseDTIModel,
    full_train_pos: np.ndarray,
    zero_pairs: np.ndarray,
    heldout_calibration_pos: np.ndarray,
    heldout_test_pos: np.ndarray,
    heldout_val_neg: np.ndarray,
    heldout_test_neg: np.ndarray,
    graph_tensors,
    drug_sim: Optional[np.ndarray],
    target_sim: Optional[np.ndarray],
    args: argparse.Namespace,
    rng: np.random.Generator,
    device: torch.device,
    fold: int,
    phase: str = "refit",
):
    
    n_drugs = graph_tensors[0].shape[0]
    n_targets = graph_tensors[1].shape[0]
    full_train_y_td = make_train_label_matrix(n_drugs, n_targets, full_train_pos)
    full_candidate_pairs = build_cross_candidate_pairs(
        full_train_pos,
        full_train_y_td,
        drug_sim,
        target_sim,
        sim_top_k=args.cross_sim_top_k,
        max_candidates_per_node=args.cross_max_candidates_per_node,
    )
    full_cross_context = make_cross_context_tensors(full_candidate_pairs, device)
    full_train_pos_edges_t = torch.tensor(full_train_pos, dtype=torch.long, device=device)

    refit_exclude = (
        pairs_to_set(full_train_pos)
        | pairs_to_set(heldout_calibration_pos)
        | pairs_to_set(heldout_test_pos)
        | pairs_to_set(heldout_val_neg)
        | pairs_to_set(heldout_test_neg)
    )
    if pairs_to_set(full_train_pos) & pairs_to_set(heldout_test_pos):
        raise RuntimeError("Leakage audit failed: outer-train and outer-test positives overlap.")
    if pairs_to_set(full_train_pos) & pairs_to_set(heldout_calibration_pos):
        raise RuntimeError("Leakage audit failed: refit-train and calibration positives overlap.")

    proto_pos_full = np.empty((0, 2), dtype=np.int64)
    if not args.no_prototypes:
        proto_pos_full = cap_pairs_per_drug(full_train_pos, args.proto_max_pairs_per_drug, rng)
        model.set_prototypes(None)

    refit_lr = float(args.lr) * float(args.refit_lr_scale)
    optimizer = torch.optim.AdamW(model.parameters(), lr=refit_lr, weight_decay=args.weight_decay)
    drug_x, target_x, drug_edge, target_edge, drug_edge_weight, target_edge_weight = graph_tensors
    refit_negative_counts: List[float] = []
    n_mask_blocks = min(int(args.mask_blocks), len(full_train_pos))
    cyclic_blocks: List[np.ndarray] = []

    for refit_update in range(1, int(args.refit_updates) + 1):
        block_index = (refit_update - 1) % n_mask_blocks
        if block_index == 0:
            cyclic_blocks = make_cyclic_edge_blocks(full_train_pos, n_mask_blocks, rng)
        supervision_pos = cyclic_blocks[block_index]
        stats = train_cyclic_mask_block(
            model=model,
            all_train_pos=full_train_pos,
            supervision_pos=supervision_pos,
            zero_pairs=zero_pairs,
            negative_exclude=refit_exclude,
            graph_tensors=graph_tensors,
            drug_sim=drug_sim,
            target_sim=target_sim,
            args=args,
            rng=rng,
            optimizer=optimizer,
            device=device,
            negative_ratio=args.refit_negative_ratio,
            proto_active=not args.no_prototypes,
        )
        refit_negative_counts.append(stats["negatives"])
    if not args.no_prototypes:
        model.eval()
        with torch.no_grad():
            final_drug_z, final_target_z, final_drug_context, final_target_context = model.encode_stages(
                drug_x,
                drug_edge,
                target_x,
                target_edge,
                cross_context=full_cross_context,
                dti_edges_dt=full_train_pos_edges_t,
                drug_edge_weight=drug_edge_weight,
                target_edge_weight=target_edge_weight,
            )
        model.set_prototypes(None)
        model.update_prototypes_from_embeddings(
            final_drug_z,
            final_target_z,
            proto_pos_full,
            pos_k=args.proto_pos_k,
            momentum=0.0,
            drug_context=final_drug_context,
            target_context=final_target_context,
        )

    return (
        full_candidate_pairs,
        full_cross_context,
        full_train_pos_edges_t,
        int(round(float(np.mean(refit_negative_counts)))) if refit_negative_counts else 0,
    )


def train_one_fold(
    fold: int,
    train_pos: np.ndarray,
    test_pos: np.ndarray,
    zero_pairs: np.ndarray,
    graph_tensors,
    drug_sim: Optional[np.ndarray],
    target_sim: Optional[np.ndarray],
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
    drug_group_ids: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    rng = np.random.default_rng(args.seed + fold * 1009)
    n_drugs = graph_tensors[0].shape[0]
    n_targets = graph_tensors[1].shape[0]
    overlap = pairs_to_set(train_pos) & pairs_to_set(test_pos)
    if overlap:
        raise RuntimeError(f"Outer-fold leakage audit failed: {len(overlap)} positive edge(s) are in train and test.")

    
    if len(train_pos) < 10:
        raise ValueError("Too few training positives.")
    train_pos_core, val_pos = split_validation_positives(
        train_pos,
        val_fraction=args.val_fraction,
        rng=rng,
        split_mode=args.inner_split_mode,
        drug_group_ids=drug_group_ids,
    )

    train_y_td = make_train_label_matrix(n_drugs, n_targets, train_pos_core)

    
    exclude_for_val = pairs_to_set(train_pos) | pairs_to_set(test_pos)
    val_neg = sample_negatives(
        zero_pairs,
        len(val_pos),
        rng,
        exclude_pairs=exclude_for_val,
        drug_group_ids=drug_group_ids,
    )
    exclude_for_test = exclude_for_val | pairs_to_set(val_neg)
    test_neg = sample_negatives(
        zero_pairs,
        len(test_pos),
        rng,
        exclude_pairs=exclude_for_test,
        drug_group_ids=drug_group_ids,
    )

    
    
    
    calibration_rng = np.random.default_rng(args.seed + fold * 1009 + 700001)
    selection_pos, calibration_pos, selection_neg, calibration_neg = split_selection_and_calibration_pairs(
        val_pos,
        val_neg,
        calibration_fraction=args.calibration_positive_fraction,
        calibration_min_positives=args.calibration_min_positives,
        rng=calibration_rng,
    )
    
    
    if pairs_to_set(selection_pos) & pairs_to_set(calibration_pos):
        raise RuntimeError("Validation split audit failed: selection/calibration positives overlap.")
    if pairs_to_set(selection_neg) & pairs_to_set(calibration_neg):
        raise RuntimeError("Validation split audit failed: selection/calibration negatives overlap.")
    if pairs_to_set(calibration_pos) & pairs_to_set(train_pos_core):
        raise RuntimeError("Validation split audit failed: calibration positives entered inner training.")
    refit_val_pos = selection_pos.copy()
    calibration_pairs = np.vstack([calibration_pos, calibration_neg]).astype(np.int64)
    calibration_labels = np.concatenate([
        np.ones(len(calibration_pos), dtype=np.int64),
        np.zeros(len(calibration_neg), dtype=np.int64),
    ])
    calibration_order = calibration_rng.permutation(len(calibration_labels))
    calibration_pairs = calibration_pairs[calibration_order]
    calibration_labels = calibration_labels[calibration_order]
    refit_train_pos = np.vstack([train_pos_core, refit_val_pos]).astype(np.int64)

    
    val_pairs = np.vstack([selection_pos, selection_neg]).astype(np.int64)
    val_labels = np.concatenate([
        np.ones(len(selection_pos), dtype=np.int64),
        np.zeros(len(selection_neg), dtype=np.int64),
    ])
    val_order = rng.permutation(len(val_labels))
    val_pairs, val_labels = val_pairs[val_order], val_labels[val_order]

    test_pairs = np.vstack([test_pos, test_neg]).astype(np.int64)
    test_labels = np.concatenate([np.ones(len(test_pos), dtype=np.int64), np.zeros(len(test_neg), dtype=np.int64)])
    test_order = rng.permutation(len(test_labels))
    test_pairs, test_labels = test_pairs[test_order], test_labels[test_order]

    candidate_pairs = build_cross_candidate_pairs(
        train_pos_core,
        train_y_td,
        drug_sim,
        target_sim,
        sim_top_k=args.cross_sim_top_k,
        max_candidates_per_node=args.cross_max_candidates_per_node,
    )
    cross_context = make_cross_context_tensors(candidate_pairs, device)
    proto_mode = "off" if args.no_prototypes else "loss-only"
    model = SparseDTIModel(
        drug_dim=graph_tensors[0].shape[1],
        target_dim=graph_tensors[1].shape[1],
        embed_dim=args.embed_dim,
        dropout=args.dropout,
        graph_layers=args.graph_layers,
        use_dcba=not args.no_dcba,
        cross_layers=args.cross_layers,
        cross_top_k=args.cross_top_k,
        cross_temperature=args.cross_temperature,
        proto_dim=args.proto_dim,
        dti_dropout=args.dti_dropout,
    ).to(device)

    train_pos_edges_t = torch.tensor(train_pos_core, dtype=torch.long, device=device)
    drug_x, target_x, drug_edge, target_edge, drug_edge_weight, target_edge_weight = graph_tensors
    neg_exclude_base = expand_equivalent_drug_pairs(
        pairs_to_set(train_pos)
        | pairs_to_set(test_pos)
        | pairs_to_set(val_pos)
        | pairs_to_set(val_neg)
        | pairs_to_set(test_neg),
        drug_group_ids,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(2, args.patience // 3)
    )

    best_state = None
    best_proto_pos = None
    best_metric = -1e18
    best_val_auc = float("nan")
    best_val_aupr = float("nan")
    best_update = 0
    best_threshold_val = 0.5
    wait = 0

    n_mask_blocks = min(int(args.mask_blocks), len(train_pos_core))
    cyclic_blocks: List[np.ndarray] = []

    for train_update in range(1, args.train_updates + 1):
        block_index = (train_update - 1) % n_mask_blocks
        if block_index == 0:
            cyclic_blocks = make_cyclic_edge_blocks(train_pos_core, n_mask_blocks, rng)
        supervision_pos = cyclic_blocks[block_index]
        proto_active = (
            (not args.no_prototypes)
            and train_update > int(args.proto_warmup_cycles) * n_mask_blocks
        )
        stats = train_cyclic_mask_block(
            model=model,
            all_train_pos=train_pos_core,
            supervision_pos=supervision_pos,
            zero_pairs=zero_pairs,
            negative_exclude=neg_exclude_base,
            graph_tensors=graph_tensors,
            drug_sim=drug_sim,
            target_sim=target_sim,
            args=args,
            rng=rng,
            optimizer=optimizer,
            device=device,
            negative_ratio=args.train_negative_ratio,
            proto_active=proto_active,
        )

        val_metrics, _, val_threshold = evaluate(
            model,
            graph_tensors,
            val_pairs,
            val_labels,
            train_pos_edges_t,
            device,
            threshold=None,
            threshold_objective=args.threshold_objective,
            threshold_kwargs=threshold_kwargs_from_args(args),
            cross_context=cross_context,
        )
        monitor = val_metrics[args.early_metric]
        scheduler.step(monitor)

        if monitor > best_metric + 1e-5:
            best_metric = monitor
            best_val_auc = val_metrics["AUC"]
            best_val_aupr = val_metrics["AUPR"]
            best_update = train_update
            best_threshold_val = val_threshold
            best_state = copy.deepcopy(model.state_dict())
            best_proto_pos = None if model.proto_pos is None else model.proto_pos.detach().cpu().clone()
            wait = 0
        else:
            wait += 1

        if train_update == 1 or train_update % args.log_every == 0:
            print(
                f"  [Fold {fold}] train_update={train_update:03d} "
                f"loss={stats['loss']:.4f} "
                f"val_auc={val_metrics['AUC']:.4f} val_aupr={val_metrics['AUPR']:.4f}"
            )
        if wait >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        model.set_prototypes(None if best_proto_pos is None else best_proto_pos.to(device))

    
    
    
    
    frozen_validation_threshold = float(best_threshold_val)
    refit_applied = bool(args.refit_full_train and int(args.refit_updates) > 0)
    refit_train_neg = int(
        round(len(train_pos_core) * args.train_negative_ratio / max(1, n_mask_blocks))
    )
    calibration_model_threshold = float("nan")
    threshold_transfer_quantile = float("nan")
    threshold_pre_refit_weight = float("nan")
    if refit_applied:
        calibration_model = copy.deepcopy(model)
        calibration_refit_rng = np.random.default_rng()
        calibration_refit_rng.bit_generator.state = copy.deepcopy(rng.bit_generator.state)
        torch_rng_state = torch.get_rng_state()
        cuda_rng_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        (
            _,
            calibration_cross_context,
            calibration_train_edges_t,
            _,
        ) = refit_with_cyclic_updates(
            
            
            model=calibration_model,
            full_train_pos=refit_train_pos,
            zero_pairs=zero_pairs,
            heldout_calibration_pos=calibration_pos,
            heldout_test_pos=test_pos,
            heldout_val_neg=val_neg,
            heldout_test_neg=test_neg,
            graph_tensors=graph_tensors,
            drug_sim=drug_sim,
            target_sim=target_sim,
            args=args,
            rng=calibration_refit_rng,
            device=device,
            fold=fold,
            phase="calibration_refit",
        )
        calibration_scores = predict_neural_raw_scores(
            calibration_model,
            graph_tensors,
            calibration_pairs,
            calibration_train_edges_t,
            device,
            cross_context=calibration_cross_context,
        )
        calibration_model_threshold = best_threshold(
            calibration_labels,
            calibration_scores,
            args.threshold_objective,
            **threshold_kwargs_from_args(args),
        )
        
        
        
        
        
        calibration_reference_scores = predict_neural_raw_scores(
            calibration_model,
            graph_tensors,
            selection_neg,
            calibration_train_edges_t,
            device,
            cross_context=calibration_cross_context,
        )
        del calibration_model
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)

        (
            candidate_pairs,
            cross_context,
            train_pos_edges_t,
            refit_train_neg,
        ) = refit_with_cyclic_updates(
            model=model,
            full_train_pos=train_pos,
            zero_pairs=zero_pairs,
            heldout_calibration_pos=np.empty((0, 2), dtype=np.int64),
            heldout_test_pos=test_pos,
            heldout_val_neg=val_neg,
            heldout_test_neg=test_neg,
            graph_tensors=graph_tensors,
            drug_sim=drug_sim,
            target_sim=target_sim,
            args=args,
            rng=rng,
            device=device,
            fold=fold,
            phase="final_refit",
        )
        final_reference_scores = predict_neural_raw_scores(
            model,
            graph_tensors,
            selection_neg,
            train_pos_edges_t,
            device,
            cross_context=cross_context,
        )
        transferred_threshold, threshold_transfer_quantile = transfer_threshold_between_models(
            calibration_reference_scores,
            final_reference_scores,
            calibration_model_threshold,
        )
        
        
        
        
        
        
        selection_count = int(len(selection_pos) + len(selection_neg))
        calibration_count = int(len(calibration_pairs))
        threshold_pre_refit_weight = float(
            selection_count / max(1, selection_count + calibration_count)
        )
        best_threshold_val = float(
            threshold_pre_refit_weight * frozen_validation_threshold
            + (1.0 - threshold_pre_refit_weight) * transferred_threshold
        )
    neural_val = (
        np.empty((0,), dtype=np.float32)
        if refit_applied
        else predict_neural_raw_scores(
            model, graph_tensors, val_pairs, train_pos_edges_t, device, cross_context=cross_context
        )
    )
    neural_test = predict_neural_raw_scores(
        model, graph_tensors, test_pairs, train_pos_edges_t, device, cross_context=cross_context
    )
    test_scores = neural_test
    if not refit_applied:
        best_threshold_val = best_threshold(
            val_labels,
            neural_val,
            args.threshold_objective,
            **threshold_kwargs_from_args(args),
        )

    test_metrics = metric_dict(test_labels, test_scores, best_threshold_val)
    effective_train_pos = train_pos if refit_applied else train_pos_core
    cold = cold_start_stats(effective_train_pos, test_pos)
    test_metrics.update({
        "Fold": fold,
        "BestTrainUpdate": best_update,
        "BestValAUC": best_val_auc,
        "BestValAUPR": best_val_aupr,
        "Threshold": best_threshold_val,
        "PreRefitThreshold": frozen_validation_threshold,
        "CalibrationModelThreshold": calibration_model_threshold,
        "TransferredThreshold": (
            float(transferred_threshold) if refit_applied else float("nan")
        ),
        "ThresholdPreRefitWeight": threshold_pre_refit_weight,
        "CalibrationReferencePairs": int(len(selection_neg)) if refit_applied else 0,
        "CrossCandidates": int(len(candidate_pairs)),
        "InteractionGATHeads": 2,
        "MaskBlocks": int(args.mask_blocks),
        "DTIEdgeDropout": float(args.dti_edge_dropout),
        "RankingLossWeight": float(args.ranking_loss_weight),
        "RefitFullTrain": int(refit_applied),
        "RefitUpdatesPerModel": int(args.refit_updates) if refit_applied else 0,
        "TotalRefitUpdates": int(args.refit_updates) * 2 if refit_applied else 0,
        "RefitLRScale": float(args.refit_lr_scale) if refit_applied else 0.0,
        "ThresholdTransferQuantile": threshold_transfer_quantile,
        "TrainPos": int(len(effective_train_pos)),
        "TrainNegPerUpdate": int(refit_train_neg),
        "CalibrationModelTrainPos": int(len(refit_train_pos)) if refit_applied else 0,
        "CalibrationPos": int(len(calibration_pos)) if refit_applied else 0,
        "CalibrationNeg": int(len(calibration_neg)) if refit_applied else 0,
        "ValPos": int(len(val_pos)),
        "ValNeg": int(len(val_neg)),
        "SelectionValPos": int(len(selection_pos)),
        "SelectionValNeg": int(len(selection_neg)),
        "TestPos": int(len(test_pos)),
        "TestNeg": int(len(test_neg)),
        **cold,
    })

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "proto_pos": None if model.proto_pos is None else model.proto_pos.detach().cpu(),
            "metrics": test_metrics,
            "args": vars(args),
        },
        output_dir / f"best_fold_{fold}.pt",
    )

    pred_df = pd.DataFrame({
        "fold": fold,
        "drug_index": test_pairs[:, 0],
        "target_index": test_pairs[:, 1],
        "label": test_labels,
        "score": test_scores,
        "pred": (test_scores >= best_threshold_val).astype(int),
        "neural_score": neural_test,
    })
    print(
        f"  [Fold {fold}] TEST AUC={test_metrics['AUC']:.4f} "
        f"AUPR={test_metrics['AUPR']:.4f} cold_any={test_metrics['ColdEitherPosRate']:.3f}"
    )
    return test_metrics, pred_df


def run(args: argparse.Namespace) -> None:
    if int(args.train_updates) <= 0:
        raise ValueError("--train-updates must be > 0.")
    if int(args.refit_updates) < 0:
        raise ValueError("--refit-updates must be >= 0.")
    if int(args.mask_blocks) < 2:
        raise ValueError("--mask-blocks must be >= 2.")
    if not (0.0 <= float(args.dti_edge_dropout) < 1.0):
        raise ValueError("--dti-edge-dropout must be in [0, 1).")
    if not (0.0 <= float(args.dti_dropout) < 1.0):
        raise ValueError("--dti-dropout must be in [0, 1).")
    if int(args.proto_warmup_cycles) < 0:
        raise ValueError("--proto-warmup-cycles must be >= 0.")
    if not (0.0 < float(args.calibration_positive_fraction) < 1.0):
        raise ValueError("--calibration-positive-fraction must be in (0, 1).")
    if int(args.calibration_min_positives) < 1:
        raise ValueError("--calibration-min-positives must be >= 1.")
    if not (0.0 < float(args.refit_lr_scale) <= 1.0):
        raise ValueError("--refit-lr-scale must be in (0, 1].")
    if float(args.refit_negative_ratio) <= 0:
        raise ValueError("--refit-negative-ratio must be > 0.")
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    original_drug_ids, target_ids, original_y_matrix = read_interaction_matrix(
        Path(args.interaction_matrix), args.interaction_sheet
    )
    original_drug_count = len(original_drug_ids)
    drug_group_ids = load_drug_structure_groups(Path(args.standardized_smiles), original_drug_ids)
    drug_ids, y_matrix, representative_indices, original_to_merged, merged_aliases = merge_duplicate_drug_rows(
        original_drug_ids, original_y_matrix, drug_group_ids
    )
    pos_pairs = positive_pairs_dt(y_matrix)
    zero_pairs = all_zero_pairs_dt(y_matrix)
    n_drugs, n_targets = len(drug_ids), len(target_ids)

    drug_x, target_x, drug_edge, target_edge, drug_edge_weight, target_edge_weight, graph_manifest = load_graph_cache(Path(args.graph_dir), device)
    if drug_x.shape[0] != n_drugs or target_x.shape[0] != n_targets:
        raise ValueError(
            f"Graph cache row count mismatch: drug_x={drug_x.shape[0]} vs deduplicated drugs {n_drugs}, "
            f"target_x={target_x.shape[0]} vs {n_targets}."
        )
    node_order_path = Path(args.graph_dir) / "drug_node_order.csv"
    if not node_order_path.exists():
        raise FileNotFoundError(
            f"Missing {node_order_path}; rebuild feature and graph caches after standardized-structure deduplication."
        )
    node_order = pd.read_csv(node_order_path)
    if not {"drug_id", "node_index"}.issubset(node_order.columns):
        raise ValueError(f"{node_order_path} must contain drug_id and node_index columns.")
    cached_drug_ids = node_order.sort_values("node_index")["drug_id"].astype(str).tolist()
    if cached_drug_ids != drug_ids:
        raise ValueError(
            "Drug graph cache must contain exactly one node per standardized structure in interaction-matrix order. "
            "Rerun drug feature extraction and similarity graph construction."
        )
    target_order_path = Path(args.graph_dir) / "target_node_order.csv"
    if not target_order_path.exists():
        raise FileNotFoundError(f"Missing target node-order file: {target_order_path}")
    target_order = pd.read_csv(target_order_path)
    if not {"target_id", "node_index"}.issubset(target_order.columns):
        raise ValueError(f"{target_order_path} must contain target_id and node_index columns.")
    cached_target_ids = target_order.sort_values("node_index")["target_id"].astype(str).tolist()
    if cached_target_ids != target_ids:
        raise ValueError("Target IDs/order in the graph cache do not match the interaction matrix.")
    drug_dist, target_dist = load_distance_matrices(Path(args.graph_dir))
    graph_manifest = dict(graph_manifest)
    graph_manifest["training_drug_graph_dedup_validation"] = {
        "nodes": int(n_drugs),
        "matches_unique_standardized_drug_order": True,
    }
    drug_sim = distance_to_similarity(drug_dist)
    target_sim = distance_to_similarity(target_dist)

    graph_tensors = (drug_x, target_x, drug_edge, target_edge, drug_edge_weight, target_edge_weight)
    folds = make_positive_splits(
        pos_pairs,
        y_matrix,
        args.folds,
        args.seed,
        args.split_mode,
        args.core_min_drug_degree,
        args.core_min_target_degree,
    )
    fold_rows = []
    for fold_idx, (train_pos, test_pos) in enumerate(folds, start=1):
        if pairs_to_set(train_pos) & pairs_to_set(test_pos):
            raise RuntimeError(f"Fold {fold_idx} has positive-edge overlap between train and test.")
        for drug_idx, target_idx in test_pos:
            fold_rows.append({
                "fold": int(fold_idx),
                "drug_id": drug_ids[int(drug_idx)],
                "target_id": target_ids[int(target_idx)],
                "label": 1,
            })
    pd.DataFrame(fold_rows).to_csv(output_dir / "fold_assignments.csv", index=False)

    all_metrics = []
    all_preds = []
    for fold, (train_pos, test_pos) in enumerate(folds, start=1):
        metrics, preds = train_one_fold(
            fold,
            train_pos,
            test_pos,
            zero_pairs,
            graph_tensors,
            drug_sim,
            target_sim,
            args,
            device,
            output_dir,
        )
        all_metrics.append(metrics)
        all_preds.append(preds)

    metrics_df = pd.DataFrame(all_metrics)
    metric_cols = ["AUC", "AUPR", "ACC", "Precision", "Recall", "F1-score"]
    cold_cols = ["ColdDrugPosRate", "ColdTargetPosRate", "ColdEitherPosRate"]
    summary = {"Fold": "mean"}
    for c in metric_cols + cold_cols:
        if c in metrics_df.columns:
            summary[c] = float(metrics_df[c].mean())
            summary[f"{c}_std"] = float(metrics_df[c].std(ddof=1))
    summary_df = pd.concat([metrics_df, pd.DataFrame([summary])], ignore_index=True)
    pred_df = pd.concat(all_preds, ignore_index=True)

    metrics_csv = output_dir / "fivefold_metrics.csv"
    metrics_xlsx = output_dir / "fivefold_metrics.xlsx"
    pred_csv = output_dir / "fold_predictions.csv"
    summary_df.to_csv(metrics_csv, index=False)
    pred_df.to_csv(pred_csv, index=False)
    with pd.ExcelWriter(metrics_xlsx) as writer:
        summary_df.to_excel(writer, sheet_name="metrics", index=False)
        pred_df.to_excel(writer, sheet_name="predictions", index=False)

    manifest = {
        "args": vars(args),
        "device": str(device),
        "n_drugs": n_drugs,
        "n_drugs_before_standardized_merge": int(original_drug_count),
        "n_targets": n_targets,
        "n_positives": int(len(pos_pairs)),
        "standardized_smiles_file": str(Path(args.standardized_smiles)),
        "drug_merge_policy": "exact smiles_model groups deduplicated before feature extraction, graph construction, and random edge splitting; conflicting label vectors raise an error",
        "merged_standardized_drug_aliases": merged_aliases,
        "leakage_audit": {
            "outer_positive_train_test_overlap": 0,
            "test_positive_labels_used_for_gradient_or_message_passing": False,
            "test_positive_edges_reserved_from_negative_sampling": True,
            "entity_features_and_similarity_graph_scope": "all known entities; transductive random-edge protocol, no interaction labels used to extract features",
            "fold_assignments_file": str(output_dir / "fold_assignments.csv"),
        },
        "density": float(y_matrix.mean()),
        "mean_metrics": {c: float(metrics_df[c].mean()) for c in metric_cols if c in metrics_df.columns},
        "std_metrics": {c: float(metrics_df[c].std(ddof=1)) for c in metric_cols if c in metrics_df.columns},
        "graph_manifest": graph_manifest,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sparse-aware m6aDTI ordinary random five-fold training.")
    p.add_argument("--interaction-matrix", default="./Data/Target-Drug 0-1 Interaction Matrix.xlsx")
    p.add_argument("--interaction-sheet", default=None)
    p.add_argument(
        "--standardized-smiles",
        default="./drug_feature_cache/drug_smiles_standardized.csv",
        help="Drug ID to standardized isomeric SMILES mapping used to merge equivalent drug records before splitting.",
    )
    p.add_argument(
        "--graph-dir",
        default="./similarity_graph_cache_no_descriptor",
        help="Similarity graph cache. The default cache is the descriptor-free ablation cache.",
    )
    p.add_argument(
        "--output-dir",
        default="./dti_fivefold_results_dcba_gat_crossfit_refit_no_descriptor_shrunk",
        help="Output directory for the descriptor-free default run.",
    )
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=45)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument(
        "--split-mode",
        choices=["degree_stratified", "warm_core", "warm", "random"],
        default="random",
        help="degree_stratified balances endpoint degree regimes; random is ordinary edge CV; warm/warm_core only test better-supported warm edges.",
    )
    p.add_argument("--core-min-drug-degree", type=int, default=2, help="Used by --split-mode warm_core: minimum global drug degree for a positive edge to be eligible for test.")
    p.add_argument("--core-min-target-degree", type=int, default=3, help="Used by --split-mode warm_core: minimum global target degree for a positive edge to be eligible for test. 3 is recommended for this target-sparse dataset.")
    p.add_argument(
        "--inner-split-mode",
        choices=["warm", "random"],
        default="random",
        help="Validation split strategy inside each fold. Default random matches the random outer test distribution; warm can overestimate validation performance on this sparse dataset.",
    )

    p.add_argument("--embed-dim", type=int, default=48)
    p.add_argument("--graph-layers", type=int, default=1)
    p.add_argument("--mask-blocks", type=int, default=7, help="Number of cyclic positive-edge supervision blocks; 7 masks about 14.3%% per update.")
    p.add_argument("--dti-edge-dropout", type=float, default=0.05, help="Degree-protected DropEdge rate applied after query-edge masking.")
    p.add_argument("--dti-dropout", type=float, default=0.15, help="Feature dropout in the single-layer two-head interaction GAT block.")
    p.add_argument("--dropout", type=float, default=0.40)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument(
        "--train-updates",
        dest="train_updates",
        type=int,
        default=180,
        help="Optimizer updates before early stopping; each update supervises one cyclic mask block.",
    )
    p.add_argument("--patience", type=int, default=30, help="Early-stopping patience measured in train updates.")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument(
        "--refit-full-train",
        dest="refit_full_train",
        action="store_true",
        default=True,
        help="After model selection, fit a cross-fitted calibration model and then refit the final model on all outer-train positives.",
    )
    p.add_argument(
        "--no-refit-full-train",
        dest="refit_full_train",
        action="store_false",
        help="Disable final all-outer-train refit and keep the validation-selected checkpoint.",
    )
    p.add_argument(
        "--refit-updates",
        dest="refit_updates",
        type=int,
        default=56,
        help="Updates per low-LR refit model; cross-fitted calibration trains one auxiliary and one final model.",
    )
    p.add_argument("--refit-lr-scale", type=float, default=0.25)
    p.add_argument("--refit-negative-ratio", type=float, default=1.0)
    p.add_argument(
        "--calibration-positive-fraction",
        type=float,
        default=0.35,
        help="Fraction of inner-validation pairs reserved for independent post-refit threshold calibration; these pairs are excluded from early stopping.",
    )
    p.add_argument(
        "--calibration-min-positives",
        type=int,
        default=16,
        help="Minimum number of positive and unknown pairs per class in the independent post-refit calibration set.",
    )
    p.add_argument("--grad-clip", type=float, default=3.0)
    p.add_argument("--embedding-l2", type=float, default=1e-5)
    p.add_argument("--ranking-loss-weight", type=float, default=0.30, help="Weight of pairwise positive-vs-unknown ranking loss for AUC/AUPR.")
    p.add_argument("--ranking-margin", type=float, default=0.5)
    p.add_argument("--ranking-same-drug-fraction", type=float, default=0.35)
    p.add_argument("--ranking-same-target-fraction", type=float, default=0.35)
    p.add_argument("--train-negative-ratio", type=float, default=1.0, help="Random unknown-to-positive ratio used in training.")

    
    p.add_argument("--no-dcba", action="store_true", help="Disable dynamic cross-graph neighbor selection.")
    p.add_argument("--cross-sim-top-k", type=int, default=3, help="Number of similar drugs/targets used to transfer train interactions into candidate pools.")
    p.add_argument("--cross-max-candidates-per-node", type=int, default=12, help="Maximum cross candidates retained per drug/target before dynamic Top-K selection.")
    p.add_argument("--cross-top-k", type=int, default=2, help="Dynamic Top-K cross-modal neighbors aggregated by each node.")
    p.add_argument("--cross-layers", type=int, default=1, help="Number of dynamic cross-graph aggregation layers after same-graph encoding.")
    p.add_argument("--cross-temperature", type=float, default=0.6, help="Softmax temperature for selected cross-neighbor weights.")
    p.add_argument("--no-prototypes", dest="no_prototypes", action="store_true", default=False, help="Disable pair-level prototype regularization.")
    p.add_argument("--proto-dim", type=int, default=32, help="Dimension of the L2-normalized learned prototype space.")
    p.add_argument("--proto-pos-k", type=int, default=4, help="Number of EMA positive interaction prototypes.")
    p.add_argument("--proto-loss-weight", type=float, default=0.01, help="Weight for prototype regularization loss.")
    p.add_argument("--proto-neg-loss-weight", type=float, default=0.10, help="Weakly repel 0-label pairs only when they are too close to positive prototypes.")
    p.add_argument("--proto-warmup-cycles", type=int, default=2, help="Complete masking cycles before enabling prototype regularization.")
    p.add_argument("--proto-momentum", type=float, default=0.95, help="EMA momentum for the positive prototype bank.")
    p.add_argument("--proto-max-pairs-per-drug", type=int, default=3, help="Maximum pairs per drug used to build prototype centers; reduces high-degree drug dominance.")
    p.add_argument("--proto-margin", type=float, default=0.3, help="Squared-distance margin for weak unlabeled repulsion from positive prototypes.")

    p.add_argument("--early-metric", choices=["AUC", "AUPR", "F1-score"], default="AUC")
    p.add_argument(
        "--threshold-objective",
        choices=["constrained_f1", "aupr", "f1"],
        default="constrained_f1",
        help="AUPR is threshold-free; constrained_f1 selects a conservative PR-curve F1 operating point. 'aupr' is a legacy alias.",
    )
    p.add_argument("--threshold-min-precision", type=float, default=0.55, help="Validation precision floor used when selecting the operating threshold.")
    p.add_argument("--threshold-max-recall", type=float, default=0.95, help="Validation recall cap to avoid degenerate Recall=1 thresholds.")
    p.add_argument("--threshold-max-pred-positive-rate", type=float, default=0.75, help="Cap predicted positive rate during threshold selection.")
    p.add_argument("--threshold-min-quantile", type=float, default=0.05, help="Ignore thresholds below this validation-score quantile.")
    p.add_argument("--log-every", type=int, default=10)
    return p


def main():
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
