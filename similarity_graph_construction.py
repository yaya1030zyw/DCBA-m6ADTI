from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DRUG_ID_COL = "drug_id"
TARGET_ID_COL = "target_id"

DESCRIPTOR_LOG1P_NAMES = {
    "mol_weight",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "ring_count",
    "aromatic_ring_count",
    "aliphatic_ring_count",
    "heavy_atom_count",
    "hetero_atom_count",
}


@dataclass
class BlockReport:
    name: str
    raw_dim: int
    kept_dim: int
    transform: str
    row_l2_normalized: bool
    weight: float
    dropped_zero_variance: int


@dataclass
class PostConcatFeatureReport:
    enabled: bool
    input_dim: int
    standardized: bool
    corr_threshold: float
    zero_variance_dropped: int
    correlation_dropped: int
    output_dim: int
    max_abs_corr_before: float
    max_abs_corr_after: float


@dataclass
class GraphReport:
    n_nodes: int
    threshold: float
    threshold_mode: str
    n_upper_edges: int
    n_bidir_edges: int
    n_threshold_edges: int
    n_min_degree_edges_added: int
    density_upper: float
    min_distance: float
    median_distance: float
    mean_distance: float
    max_distance: float
    degree_min: int
    degree_median: float
    degree_mean: float
    degree_max: int


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_interaction_matrix(
    matrix_path: Path,
    sheet_name: Optional[str] = None,
) -> Tuple[List[str], List[str], np.ndarray]:
    if matrix_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(matrix_path, sheet_name=sheet_name if sheet_name is not None else 0)
    elif matrix_path.suffix.lower() == ".csv":
        df = pd.read_csv(matrix_path)
    else:
        raise ValueError(f"Unsupported interaction matrix type: {matrix_path.suffix}")
    if df.shape[1] < 2:
        raise ValueError("Interaction matrix must contain one target ID column and at least one drug column.")
    target_ids = df.iloc[:, 0].astype(str).tolist()
    drug_ids = [str(col) for col in df.columns[1:]]
    if len(set(target_ids)) != len(target_ids):
        raise ValueError("Duplicate target IDs found in interaction matrix.")
    if len(set(drug_ids)) != len(drug_ids):
        raise ValueError("Duplicate drug IDs found in interaction matrix columns.")

    value_frame = df.iloc[:, 1:]
    if value_frame.isna().any().any():
        missing_count = int(value_frame.isna().sum().sum())
        raise ValueError(f"Interaction matrix contains {missing_count} missing label value(s).")
    try:
        interactions = value_frame.to_numpy(dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("Interaction matrix labels must be numeric 0/1 values.") from exc
    unique_values = np.unique(interactions)
    invalid_values = unique_values[~np.isin(unique_values, [0.0, 1.0])]
    if invalid_values.size:
        raise ValueError(
            "Interaction matrix must be binary 0/1; invalid values: "
            f"{invalid_values[:10].tolist()}"
        )
    return drug_ids, target_ids, interactions.astype(np.int8)


def read_interaction_order(matrix_path: Path, sheet_name: Optional[str] = None) -> Tuple[List[str], List[str]]:
    drug_ids, target_ids, _ = read_interaction_matrix(matrix_path, sheet_name=sheet_name)
    return drug_ids, target_ids


def audit_standardized_duplicate_labels(
    standardized_smiles_path: Path,
    drug_ids: Sequence[str],
    target_ids: Sequence[str],
    interactions: np.ndarray,
) -> dict:
    
    empty_report = {
        "available": False,
        "duplicate_groups": 0,
        "conflicting_groups": 0,
        "conflicting_target_labels": 0,
        "groups": [],
    }
    if not standardized_smiles_path.exists():
        return empty_report

    df = pd.read_csv(standardized_smiles_path)
    required = {"drug_id", "smiles_model"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(
            f"{standardized_smiles_path} missing required columns: {sorted(missing)}"
        )

    drug_to_index = {drug_id: idx for idx, drug_id in enumerate(drug_ids)}
    groups = []
    for smiles_model, group in df.groupby("smiles_model", sort=False):
        ids = [str(value) for value in group["drug_id"] if str(value) in drug_to_index]
        if len(ids) < 2:
            continue
        pair_reports = []
        group_conflicts = 0
        for drug_a, drug_b in itertools.combinations(ids, 2):
            label_a = interactions[:, drug_to_index[drug_a]]
            label_b = interactions[:, drug_to_index[drug_b]]
            conflict_indices = np.flatnonzero(label_a != label_b)
            group_conflicts += int(conflict_indices.size)
            pair_reports.append({
                "drug_a": drug_a,
                "drug_b": drug_b,
                "conflicting_target_labels": int(conflict_indices.size),
                "first_conflicting_target_ids": [
                    target_ids[idx] for idx in conflict_indices[:10]
                ],
            })
        groups.append({
            "smiles_model": str(smiles_model),
            "drug_ids": ids,
            "conflicting_target_labels": int(group_conflicts),
            "pairs": pair_reports,
        })

    return {
        "available": True,
        "duplicate_groups": int(len(groups)),
        "conflicting_groups": int(sum(g["conflicting_target_labels"] > 0 for g in groups)),
        "conflicting_target_labels": int(sum(g["conflicting_target_labels"] for g in groups)),
        "groups": groups,
    }


def collapse_interactions_by_standardized_smiles(
    standardized_smiles_path: Path,
    drug_ids: Sequence[str],
    interactions: np.ndarray,
) -> Tuple[List[str], np.ndarray, List[dict]]:
    
    if not standardized_smiles_path.exists():
        raise FileNotFoundError(
            f"Missing standardized drug table required for deduplicated graph construction: {standardized_smiles_path}"
        )
    frame = pd.read_csv(standardized_smiles_path, dtype={"drug_id": str, "smiles_model": str})
    required = {"drug_id", "smiles_model"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(f"{standardized_smiles_path} missing required columns: {sorted(missing)}")
    if frame["drug_id"].duplicated().any() or frame["smiles_model"].isna().any():
        raise ValueError("Standardized drug table has duplicate IDs or missing smiles_model values.")

    smiles_by_id = frame.set_index("drug_id")["smiles_model"].astype(str).to_dict()
    missing_ids = [str(drug_id) for drug_id in drug_ids if str(drug_id) not in smiles_by_id]
    if missing_ids:
        raise ValueError(f"Standardized SMILES table misses interaction drugs: {missing_ids[:10]}")

    groups: Dict[str, List[int]] = {}
    for idx, drug_id in enumerate(drug_ids):
        groups.setdefault(smiles_by_id[str(drug_id)], []).append(idx)

    unique_ids: List[str] = []
    unique_columns = []
    aliases = []
    for smiles, indices in groups.items():
        reference = interactions[:, indices[0]]
        if any(not np.array_equal(reference, interactions[:, idx]) for idx in indices[1:]):
            alias_ids = [str(drug_ids[idx]) for idx in indices]
            raise ValueError(
                "Cannot collapse standardized-identical drugs with conflicting full target-label vectors: "
                f"{alias_ids}"
            )
        canonical_id = str(drug_ids[indices[0]])
        unique_ids.append(canonical_id)
        unique_columns.append(reference)
        if len(indices) > 1:
            aliases.append({
                "canonical_drug_id": canonical_id,
                "merged_drug_ids": [str(drug_ids[idx]) for idx in indices],
                "smiles_model": smiles,
            })

    return unique_ids, np.stack(unique_columns, axis=1), aliases


def _read_feature_csv(path: Path, id_col: str) -> Tuple[List[str], List[str], np.ndarray]:
    df = pd.read_csv(path)
    if id_col not in df.columns:
        raise KeyError(f"{path} does not contain ID column {id_col!r}. Columns: {list(df.columns)[:10]}")
    ids = df[id_col].astype(str).tolist()
    if len(set(ids)) != len(ids):
        duplicates = df.loc[df[id_col].astype(str).duplicated(), id_col].astype(str).tolist()
        raise ValueError(f"{path} contains duplicate {id_col} values: {duplicates[:10]}")
    feature_cols = [c for c in df.columns if c != id_col]
    if not feature_cols:
        raise ValueError(f"No feature columns found in {path}")
    x = df[feature_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        bad_count = int((~np.isfinite(x)).sum())
        raise ValueError(f"{path} contains {bad_count} non-finite feature value(s).")
    return ids, feature_cols, x


def reorder_to_expected(ids: Sequence[str], x: np.ndarray, expected_ids: Sequence[str], block_name: str) -> np.ndarray:
    id_to_index = {entity_id: idx for idx, entity_id in enumerate(ids)}
    missing = [entity_id for entity_id in expected_ids if entity_id not in id_to_index]
    if missing:
        raise ValueError(f"{block_name}: missing {len(missing)} IDs, first few: {missing[:8]}")
    extra = [entity_id for entity_id in ids if entity_id not in set(expected_ids)]
    if extra:
        print(f"[{block_name}] Warning: {len(extra)} extra IDs are ignored, first few: {extra[:8]}")
    order = [id_to_index[entity_id] for entity_id in expected_ids]
    return np.asarray(x[order], dtype=np.float32)


def require_exact_feature_ids(path: Path, id_col: str, expected_ids: Sequence[str]) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required feature cache: {path}")
    frame = pd.read_csv(path, usecols=[id_col], dtype={id_col: str})
    ids = frame[id_col].astype(str).tolist()
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path} has duplicate {id_col} rows; feature extraction must run after structure deduplication.")
    expected = set(map(str, expected_ids))
    observed = set(ids)
    missing = sorted(expected - observed)
    extra = sorted(observed - expected)
    if missing or extra:
        raise ValueError(
            f"{path} must contain exactly one row per deduplicated drug. "
            f"missing={missing[:8]}, extra={extra[:8]}. Rerun drug_feature_extraction.py extract-raw."
        )


def standard_scale(x: np.ndarray, fit_mask: Optional[np.ndarray] = None, eps: float = 1e-12) -> np.ndarray:
    fit_x = x if fit_mask is None else x[fit_mask]
    mean = fit_x.mean(axis=0, keepdims=True)
    scale = fit_x.std(axis=0, keepdims=True)
    scale[scale < eps] = 1.0
    return ((x - mean) / scale).astype(np.float32)


def robust_scale(x: np.ndarray, fit_mask: Optional[np.ndarray] = None, eps: float = 1e-12) -> np.ndarray:
    fit_x = x if fit_mask is None else x[fit_mask]
    center = np.median(fit_x, axis=0, keepdims=True)
    q75 = np.percentile(fit_x, 75, axis=0, keepdims=True)
    q25 = np.percentile(fit_x, 25, axis=0, keepdims=True)
    scale = q75 - q25
    scale[scale < eps] = 1.0
    return ((x - center) / scale).astype(np.float32)


def row_l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm < eps] = 1.0
    return (x / norm).astype(np.float32)


def drop_zero_variance(x: np.ndarray, feature_names: Sequence[str], fit_mask: Optional[np.ndarray] = None, eps: float = 1e-12):
    fit_x = x if fit_mask is None else x[fit_mask]
    var = fit_x.var(axis=0)
    keep = var > eps
    if not np.any(keep):
        raise ValueError("All columns were removed by zero-variance filtering.")
    kept_names = [name for name, flag in zip(feature_names, keep) if flag]
    return x[:, keep], kept_names, int((~keep).sum())


def max_abs_upper_corr(x: np.ndarray) -> float:
    if x.shape[1] < 2:
        return 0.0
    corr = np.corrcoef(np.asarray(x, dtype=np.float64), rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    upper = np.triu(np.abs(corr), k=1)
    return float(upper.max()) if upper.size else 0.0


def postprocess_concatenated_features(
    x: np.ndarray,
    feature_names: Sequence[str],
    fit_mask: Optional[np.ndarray],
    enable_selection: bool,
    corr_threshold: float,
) -> Tuple[np.ndarray, List[str], PostConcatFeatureReport]:
    x = np.asarray(x, dtype=np.float32)
    names = list(feature_names)
    input_dim = int(x.shape[1])
    if not enable_selection:
        fit_x = x if fit_mask is None else x[fit_mask]
        return x, names, PostConcatFeatureReport(
            enabled=False,
            input_dim=input_dim,
            standardized=False,
            corr_threshold=float(corr_threshold),
            zero_variance_dropped=0,
            correlation_dropped=0,
            output_dim=input_dim,
            max_abs_corr_before=max_abs_upper_corr(fit_x),
            max_abs_corr_after=max_abs_upper_corr(fit_x),
        )

    if not 0.0 < float(corr_threshold) < 1.0:
        raise ValueError("--post-feature-corr-threshold must be between 0 and 1.")

    x = standard_scale(x, fit_mask=fit_mask)
    x, names, zero_dropped = drop_zero_variance(x, names, fit_mask=fit_mask)
    fit_x = x if fit_mask is None else x[fit_mask]
    max_corr_before = max_abs_upper_corr(fit_x)

    if x.shape[1] < 2:
        keep = np.ones(x.shape[1], dtype=bool)
    else:
        corr = np.corrcoef(np.asarray(fit_x, dtype=np.float64), rowvar=False)
        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
        abs_corr = np.abs(corr)
        
        
        
        keep = np.zeros(x.shape[1], dtype=bool)
        selected_indices: List[int] = []
        for candidate in range(x.shape[1]):
            if not selected_indices or np.all(
                abs_corr[candidate, selected_indices] <= float(corr_threshold)
            ):
                keep[candidate] = True
                selected_indices.append(candidate)
        if not np.any(keep):
            raise ValueError("All columns were removed by post-concat correlation filtering.")

    selected = x[:, keep].astype(np.float32)
    selected_names = [name for name, flag in zip(names, keep) if flag]
    selected_fit = selected if fit_mask is None else selected[fit_mask]
    report = PostConcatFeatureReport(
        enabled=True,
        input_dim=input_dim,
        standardized=True,
        corr_threshold=float(corr_threshold),
        zero_variance_dropped=int(zero_dropped),
        correlation_dropped=int((~keep).sum()),
        output_dim=int(selected.shape[1]),
        max_abs_corr_before=float(max_corr_before),
        max_abs_corr_after=max_abs_upper_corr(selected_fit),
    )
    return selected, selected_names, report


def transform_feature_block(
    x: np.ndarray,
    feature_names: Sequence[str],
    transform: str,
    fit_mask: Optional[np.ndarray],
    row_l2: bool,
    weight: float,
    drop_zero_var: bool = True,
) -> Tuple[np.ndarray, List[str], BlockReport]:
    x = np.asarray(x, dtype=np.float32).copy()
    names = list(feature_names)

    if transform == "log1p_standard":
        x = np.log1p(np.clip(x, a_min=0.0, a_max=None))
        x = standard_scale(x, fit_mask=fit_mask)
    elif transform == "descriptor_robust":
        for idx, name in enumerate(names):
            if name in DESCRIPTOR_LOG1P_NAMES:
                x[:, idx] = np.log1p(np.clip(x[:, idx], a_min=0.0, a_max=None))
        x = robust_scale(x, fit_mask=fit_mask)
    elif transform == "standard":
        x = standard_scale(x, fit_mask=fit_mask)
    elif transform == "none":
        pass
    else:
        raise ValueError(f"Unknown transform: {transform}")

    raw_dim = x.shape[1]
    dropped = 0
    if drop_zero_var:
        x, names, dropped = drop_zero_variance(x, names, fit_mask=fit_mask)

    if row_l2:
        x = row_l2_normalize(x)
    x = (x * float(weight)).astype(np.float32)

    report = BlockReport(
        name="",
        raw_dim=raw_dim,
        kept_dim=x.shape[1],
        transform=transform,
        row_l2_normalized=row_l2,
        weight=float(weight),
        dropped_zero_variance=dropped,
    )
    return x, names, report


def load_block(
    path: Path,
    id_col: str,
    expected_ids: Sequence[str],
    block_name: str,
    transform: str,
    fit_mask: Optional[np.ndarray],
    row_l2: bool,
    weight: float,
    drop_zero_var: bool = True,
) -> Tuple[np.ndarray, List[str], BlockReport]:
    ids, names, x = _read_feature_csv(path, id_col)
    x = reorder_to_expected(ids, x, expected_ids, block_name)
    x, names, report = transform_feature_block(
        x,
        names,
        transform=transform,
        fit_mask=fit_mask,
        row_l2=row_l2,
        weight=weight,
        drop_zero_var=drop_zero_var,
    )
    report.name = block_name
    return x, [f"{block_name}__{name}" for name in names], report


def load_optional_graph_summary(
    graph_manifest_path: Path,
    expected_ids: Sequence[str],
    fit_mask: Optional[np.ndarray],
    row_l2: bool,
    weight: float,
) -> Tuple[np.ndarray, List[str], BlockReport]:
    df = pd.read_csv(graph_manifest_path)
    required = {"drug_id", "num_atoms", "num_directed_edges"}
    missing = required - set(df.columns)
    if missing:
        raise KeyError(f"graph_manifest.csv missing columns: {sorted(missing)}")
    ids = df["drug_id"].astype(str).tolist()
    x = df[["num_atoms", "num_directed_edges"]].to_numpy(dtype=np.float32)
    edge_per_atom = x[:, 1:2] / np.maximum(x[:, 0:1], 1.0)
    x = np.concatenate([x, edge_per_atom], axis=1)
    x = reorder_to_expected(ids, x, expected_ids, "drug_graph_summary")
    names = ["num_atoms", "num_directed_edges", "directed_edges_per_atom"]
    x, names, report = transform_feature_block(
        x,
        names,
        transform="log1p_standard",
        fit_mask=fit_mask,
        row_l2=row_l2,
        weight=weight,
        drop_zero_var=True,
    )
    report.name = "drug_graph_summary"
    return x, [f"drug_graph_summary__{name}" for name in names], report


def assemble_drug_features(
    drug_feature_dir: Path,
    drug_ids: Sequence[str],
    fit_mask: Optional[np.ndarray],
    row_l2: bool,
    weights: Dict[str, float],
    include_graph_summary: bool = False,
) -> Tuple[np.ndarray, List[str], List[BlockReport]]:
    blocks = []
    names_all: List[str] = []
    reports: List[BlockReport] = []

    specs = [
        ("chemberta", drug_feature_dir / "chemberta_features_mean_max.csv", "standard", weights["chemberta"]),
        ("morgan", drug_feature_dir / "morgan_count_features.csv", "log1p_standard", weights["morgan"]),
        ("descriptor", drug_feature_dir / "descriptor_features_raw.csv", "descriptor_robust", weights["descriptor"]),
    ]
    for block_name, path, transform, weight in specs:
        
        
        if float(weight) <= 0.0:
            continue
        x, names, report = load_block(
            path,
            DRUG_ID_COL,
            drug_ids,
            block_name,
            transform=transform,
            fit_mask=fit_mask,
            row_l2=row_l2,
            weight=weight,
        )
        blocks.append(x)
        names_all.extend(names)
        reports.append(report)

    if include_graph_summary:
        x, names, report = load_optional_graph_summary(
            drug_feature_dir / "graph_manifest.csv",
            drug_ids,
            fit_mask=fit_mask,
            row_l2=row_l2,
            weight=weights.get("graph_summary", 0.5),
        )
        blocks.append(x)
        names_all.extend(names)
        reports.append(report)

    if not blocks:
        raise ValueError("At least one drug feature block must have a positive weight.")
    return np.concatenate(blocks, axis=1).astype(np.float32), names_all, reports


def assemble_target_features(
    target_feature_dir: Path,
    target_ids: Sequence[str],
    fit_mask: Optional[np.ndarray],
    row_l2: bool,
    weights: Dict[str, float],
) -> Tuple[np.ndarray, List[str], List[BlockReport]]:
    blocks = []
    names_all: List[str] = []
    reports: List[BlockReport] = []

    specs = [
        ("esm", target_feature_dir / "esm_features_mean_max.csv", "standard", weights["esm"]),
        ("ctd", target_feature_dir / "ctd_features.csv", "standard", weights["ctd"]),
        ("qso", target_feature_dir / "qso_features_raw.csv", "standard", weights["qso"]),
    ]
    for block_name, path, transform, weight in specs:
        if float(weight) <= 0.0:
            continue
        x, names, report = load_block(
            path,
            TARGET_ID_COL,
            target_ids,
            block_name,
            transform=transform,
            fit_mask=fit_mask,
            row_l2=row_l2,
            weight=weight,
        )
        blocks.append(x)
        names_all.extend(names)
        reports.append(report)

    if not blocks:
        raise ValueError("At least one target feature block must have a positive weight.")
    return np.concatenate(blocks, axis=1).astype(np.float32), names_all, reports


def pairwise_euclidean(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    sq_norm = np.sum(x * x, axis=1, keepdims=True)
    dist_sq = sq_norm + sq_norm.T - 2.0 * np.matmul(x, x.T)
    dist_sq = np.maximum(dist_sq, 0.0)
    dist = np.sqrt(dist_sq).astype(np.float32)
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float32)


def upper_triangle_values(dist: np.ndarray) -> np.ndarray:
    row, col = np.triu_indices(dist.shape[0], k=1)
    return dist[row, col]


def choose_quantile_threshold(
    dist: np.ndarray,
    edge_quantile: float,
    min_degree: int = 0,
    fit_mask: Optional[np.ndarray] = None,
) -> float:
    
    if not (0.0 < edge_quantile < 1.0):
        raise ValueError("edge quantile must be between 0 and 1.")

    fit_dist = dist
    if fit_mask is not None:
        fit_mask = np.asarray(fit_mask, dtype=bool)
        if fit_mask.ndim != 1 or fit_mask.shape[0] != dist.shape[0]:
            raise ValueError("fit_mask must be one-dimensional and match the distance matrix size.")
        if int(fit_mask.sum()) < 2:
            raise ValueError("At least two fitted entities are required to choose a graph threshold.")
        fit_dist = dist[np.ix_(fit_mask, fit_mask)]

    upper = upper_triangle_values(fit_dist)
    if upper.size == 0:
        return 0.0
    return float(np.quantile(upper, edge_quantile))


def build_edge_indices(dist: np.ndarray, threshold: float, include_equal: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    n = dist.shape[0]
    row, col = np.triu_indices(n, k=1)
    if include_equal:
        mask = dist[row, col] <= threshold
    else:
        mask = dist[row, col] < threshold
    upper = np.vstack([row[mask], col[mask]]).astype(np.int64)
    if upper.shape[1] == 0:
        bidir = upper.copy()
    else:
        bidir = np.concatenate([upper, upper[::-1]], axis=1).astype(np.int64)
    return upper, bidir


def add_local_min_degree_edges(
    dist: np.ndarray,
    upper_edge_index: np.ndarray,
    min_degree: int,
) -> Tuple[np.ndarray, np.ndarray]:
    
    n = int(dist.shape[0])
    if dist.ndim != 2 or dist.shape[1] != n:
        raise ValueError("dist must be a square matrix.")
    if min_degree < 0:
        raise ValueError("min_degree must be non-negative.")
    if n < 2 or min_degree == 0:
        return upper_edge_index.astype(np.int64, copy=True), np.empty((2, 0), dtype=np.int64)

    required_degree = min(int(min_degree), n - 1)
    neighbors = [set() for _ in range(n)]
    edge_pairs = set()
    for src, dst in upper_edge_index.T.tolist():
        src, dst = int(src), int(dst)
        a, b = (src, dst) if src < dst else (dst, src)
        if a == b:
            continue
        edge_pairs.add((a, b))
        neighbors[a].add(b)
        neighbors[b].add(a)

    added_pairs = []
    
    nearest_order = np.argsort(dist, axis=1, kind="stable")
    for node in range(n):
        if len(neighbors[node]) >= required_degree:
            continue
        for candidate in nearest_order[node]:
            candidate = int(candidate)
            if candidate == node or candidate in neighbors[node]:
                continue
            a, b = (node, candidate) if node < candidate else (candidate, node)
            edge_pairs.add((a, b))
            added_pairs.append((a, b))
            neighbors[node].add(candidate)
            neighbors[candidate].add(node)
            if len(neighbors[node]) >= required_degree:
                break

    all_pairs = sorted(edge_pairs)
    added_pairs = sorted(set(added_pairs))
    complete = np.asarray(all_pairs, dtype=np.int64).T if all_pairs else np.empty((2, 0), dtype=np.int64)
    added = np.asarray(added_pairs, dtype=np.int64).T if added_pairs else np.empty((2, 0), dtype=np.int64)
    return complete, added


def edge_table(edge_index: np.ndarray, dist: np.ndarray, ids: Sequence[str]) -> pd.DataFrame:
    if edge_index.shape[1] == 0:
        return pd.DataFrame(columns=["src", "dst", "src_id", "dst_id", "distance"])
    src = edge_index[0]
    dst = edge_index[1]
    return pd.DataFrame({
        "src": src,
        "dst": dst,
        "src_id": [ids[i] for i in src],
        "dst_id": [ids[i] for i in dst],
        "distance": dist[src, dst],
    })


def graph_report(
    dist: np.ndarray,
    threshold: float,
    threshold_mode: str,
    upper_edge_index: np.ndarray,
    bidir_edge_index: np.ndarray,
    n_threshold_edges: int,
    n_min_degree_edges_added: int,
) -> GraphReport:
    n = dist.shape[0]
    upper = upper_triangle_values(dist)
    degree = np.zeros(n, dtype=np.int64)
    if upper_edge_index.shape[1] > 0:
        np.add.at(degree, upper_edge_index[0], 1)
        np.add.at(degree, upper_edge_index[1], 1)
    possible = n * (n - 1) / 2
    return GraphReport(
        n_nodes=int(n),
        threshold=float(threshold),
        threshold_mode=threshold_mode,
        n_upper_edges=int(upper_edge_index.shape[1]),
        n_bidir_edges=int(bidir_edge_index.shape[1]),
        n_threshold_edges=int(n_threshold_edges),
        n_min_degree_edges_added=int(n_min_degree_edges_added),
        density_upper=float(upper_edge_index.shape[1] / possible if possible else 0.0),
        min_distance=float(upper.min() if upper.size else 0.0),
        median_distance=float(np.median(upper) if upper.size else 0.0),
        mean_distance=float(upper.mean() if upper.size else 0.0),
        max_distance=float(upper.max() if upper.size else 0.0),
        degree_min=int(degree.min() if degree.size else 0),
        degree_median=float(np.median(degree) if degree.size else 0.0),
        degree_mean=float(degree.mean() if degree.size else 0.0),
        degree_max=int(degree.max() if degree.size else 0),
    )


def save_graph_outputs(
    prefix: str,
    output_dir: Path,
    ids: Sequence[str],
    features: np.ndarray,
    feature_names: Sequence[str],
    dist: np.ndarray,
    threshold: float,
    threshold_mode: str,
    min_degree: int,
) -> dict:
    threshold_edge_index, _ = build_edge_indices(dist, threshold)
    upper_edge_index, added_edge_index = add_local_min_degree_edges(
        dist,
        threshold_edge_index,
        min_degree=min_degree,
    )
    if upper_edge_index.shape[1] == 0:
        bidir_edge_index = upper_edge_index.copy()
    else:
        bidir_edge_index = np.concatenate([upper_edge_index, upper_edge_index[::-1]], axis=1).astype(np.int64)
    report = graph_report(
        dist,
        threshold,
        threshold_mode,
        upper_edge_index,
        bidir_edge_index,
        n_threshold_edges=threshold_edge_index.shape[1],
        n_min_degree_edges_added=added_edge_index.shape[1],
    )

    np.save(output_dir / f"{prefix}_all_features.npy", features)
    np.save(output_dir / f"{prefix}_distance_matrix.npy", dist)
    np.save(output_dir / f"{prefix}_edge_index_upper.npy", upper_edge_index)
    np.save(output_dir / f"{prefix}_edge_index_bidir.npy", bidir_edge_index)
    np.save(output_dir / f"{prefix}_edge_index_min_degree_added.npy", added_edge_index)

    pd.DataFrame({f"{prefix}_id": list(ids), "node_index": np.arange(len(ids))}).to_csv(
        output_dir / f"{prefix}_node_order.csv",
        index=False,
    )
    pd.DataFrame({"feature_name": list(feature_names)}).to_csv(
        output_dir / f"{prefix}_all_feature_names.csv",
        index=False,
    )
    edge_table(upper_edge_index, dist, ids).to_csv(output_dir / f"{prefix}_edges_upper.csv", index=False)
    edge_table(bidir_edge_index, dist, ids).to_csv(output_dir / f"{prefix}_edges_bidir.csv", index=False)

    return report.__dict__


def parse_train_id_mask(
    path: Optional[str], ids: Sequence[str], alias_to_canonical: Optional[Dict[str, str]] = None
) -> Optional[np.ndarray]:
    if not path:
        return None
    raw_train_ids = [
        line.strip().lstrip("\ufeff")
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(set(raw_train_ids)) != len(raw_train_ids):
        raise ValueError(f"Duplicate IDs found in train ID file: {path}")
    train_ids = {
        alias_to_canonical.get(drug_id, drug_id) if alias_to_canonical else drug_id
        for drug_id in raw_train_ids
    }
    known_ids = set(ids)
    unknown = sorted(train_ids - known_ids)
    if unknown:
        raise ValueError(
            f"Train ID file {path} contains {len(unknown)} unknown ID(s), first few: {unknown[:8]}"
        )
    mask = np.asarray([entity_id in train_ids for entity_id in ids], dtype=bool)
    if not np.any(mask):
        raise ValueError(f"No train IDs from {path} matched the entity order.")
    return mask


def build(args: argparse.Namespace) -> None:
    drug_feature_dir = Path(args.drug_feature_dir)
    target_feature_dir = Path(args.target_feature_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    original_drug_ids, target_ids, interactions = read_interaction_matrix(
        Path(args.interaction_matrix),
        sheet_name=args.interaction_sheet,
    )
    duplicate_label_audit = audit_standardized_duplicate_labels(
        drug_feature_dir / "drug_smiles_standardized.csv",
        original_drug_ids,
        target_ids,
        interactions,
    )
    if duplicate_label_audit["conflicting_target_labels"]:
        message = (
            "Standardized duplicate drugs have "
            f"{duplicate_label_audit['conflicting_target_labels']} conflicting target label(s) "
            f"across {duplicate_label_audit['conflicting_groups']} group(s)."
        )
        raise ValueError(message + " Resolve the source labels before building features.")

    drug_ids, interactions, merged_aliases = collapse_interactions_by_standardized_smiles(
        drug_feature_dir / "drug_smiles_standardized.csv",
        original_drug_ids,
        interactions,
    )
    standard_table = pd.read_csv(drug_feature_dir / "drug_smiles_standardized.csv", dtype=str)
    canonical_by_smiles = (
        standard_table.drop_duplicates("smiles_model", keep="first")
        .set_index("smiles_model")["drug_id"]
        .to_dict()
    )
    alias_to_canonical = {
        str(row.drug_id): str(canonical_by_smiles[str(row.smiles_model)])
        for row in standard_table.itertuples(index=False)
    }
    drug_fit_mask = parse_train_id_mask(args.drug_train_id_file, drug_ids, alias_to_canonical)
    target_fit_mask = parse_train_id_mask(args.target_train_id_file, target_ids)
    if args.require_fold_fit and (drug_fit_mask is None or target_fit_mask is None):
        raise ValueError(
            "--require-fold-fit requires both train-ID files so fold-sensitive transforms and "
            "graph thresholds cannot fit on held-out entities."
        )
    if (drug_fit_mask is None) != (target_fit_mask is None):
        print(
            "[validation] Warning: only one entity type has a training ID file. "
            "The other entity type will use all entities for fitted transforms.",
            flush=True,
        )

    drug_weights = {
        "chemberta": args.drug_chemberta_weight,
        "morgan": args.drug_morgan_weight,
        "descriptor": args.drug_descriptor_weight,
        "graph_summary": args.drug_graph_summary_weight,
    }
    target_weights = {
        "esm": args.target_esm_weight,
        "ctd": args.target_ctd_weight,
        "qso": args.target_qso_weight,
    }
    active_drug_blocks = [
        name for name, weight in drug_weights.items()
        if float(weight) > 0.0 and (name != "graph_summary" or args.include_drug_graph_summary)
    ]
    active_target_blocks = [name for name, weight in target_weights.items() if float(weight) > 0.0]
    if not active_drug_blocks or not active_target_blocks:
        raise ValueError("At least one drug and one target feature block must have a positive weight.")

    drug_feature_files = {
        "chemberta": drug_feature_dir / "chemberta_features_mean_max.csv",
        "morgan": drug_feature_dir / "morgan_count_features.csv",
        "descriptor": drug_feature_dir / "descriptor_features_raw.csv",
    }
    for block_name in active_drug_blocks:
        require_exact_feature_ids(drug_feature_files[block_name], DRUG_ID_COL, drug_ids)
    if args.include_drug_graph_summary:
        require_exact_feature_ids(drug_feature_dir / "graph_manifest.csv", DRUG_ID_COL, drug_ids)

    drug_features, drug_feature_names, drug_reports = assemble_drug_features(
        drug_feature_dir,
        drug_ids,
        fit_mask=drug_fit_mask,
        row_l2=not args.disable_block_l2,
        weights=drug_weights,
        include_graph_summary=args.include_drug_graph_summary,
    )
    target_features, target_feature_names, target_reports = assemble_target_features(
        target_feature_dir,
        target_ids,
        fit_mask=target_fit_mask,
        row_l2=not args.disable_block_l2,
        weights=target_weights,
    )

    drug_features, drug_feature_names, drug_post_report = postprocess_concatenated_features(
        drug_features,
        drug_feature_names,
        fit_mask=drug_fit_mask,
        enable_selection=args.enable_post_feature_selection,
        corr_threshold=args.post_feature_corr_threshold,
    )
    target_features, target_feature_names, target_post_report = postprocess_concatenated_features(
        target_features,
        target_feature_names,
        fit_mask=target_fit_mask,
        enable_selection=args.enable_post_feature_selection,
        corr_threshold=args.post_feature_corr_threshold,
    )

    drug_dist = pairwise_euclidean(drug_features)
    target_dist = pairwise_euclidean(target_features)

    drug_threshold = choose_quantile_threshold(
        drug_dist,
        edge_quantile=args.drug_edge_quantile,
        min_degree=args.drug_min_degree,
        fit_mask=drug_fit_mask,
    )
    target_threshold = choose_quantile_threshold(
        target_dist,
        edge_quantile=args.target_edge_quantile,
        min_degree=args.target_min_degree,
        fit_mask=target_fit_mask,
    )

    drug_graph = save_graph_outputs(
        "drug",
        output_dir,
        drug_ids,
        drug_features,
        drug_feature_names,
        drug_dist,
        drug_threshold,
        "quantile+local_min_degree",
        min_degree=args.drug_min_degree,
    )
    target_graph = save_graph_outputs(
        "target",
        output_dir,
        target_ids,
        target_features,
        target_feature_names,
        target_dist,
        target_threshold,
        "quantile+local_min_degree",
        min_degree=args.target_min_degree,
    )

    manifest = {
        "interaction_matrix": str(Path(args.interaction_matrix)),
        "drug_feature_dir": str(drug_feature_dir),
        "target_feature_dir": str(target_feature_dir),
        "output_dir": str(output_dir),
        "feature_policy": (
            f"drug={'+'.join(active_drug_blocks)}; "
            f"target={'+'.join(active_target_blocks)}"
        ),
        "include_drug_graph_summary": bool(args.include_drug_graph_summary),
        "block_l2_normalized": not args.disable_block_l2,
        "threshold_mode": "quantile+local_min_degree",
        "threshold_fit_scope": {
            "drug": "train_ids" if drug_fit_mask is not None else "all_entities",
            "target": "train_ids" if target_fit_mask is not None else "all_entities",
        },
        "require_fold_fit": bool(args.require_fold_fit),
        "duplicate_label_policy": args.duplicate_label_policy,
        "duplicate_standardized_drug_label_audit": duplicate_label_audit,
        "drug_deduplication": {
            "stage": "before_feature_transform_and_graph_construction",
            "n_original_drugs": int(len(original_drug_ids)),
            "n_unique_structures": int(len(drug_ids)),
            "merged_aliases": merged_aliases,
            "label_conflicts": "error",
        },
        "interaction_summary": {
            "n_positive": int(interactions.sum()),
            "positive_fraction": float(interactions.mean()),
            "zero_positive_targets": int((interactions.sum(axis=1) == 0).sum()),
            "zero_positive_drugs": int((interactions.sum(axis=0) == 0).sum()),
        },
        "min_degree_policy": "add nearest missing edges only; never raise the global quantile threshold",
        "drug_edge_quantile": float(args.drug_edge_quantile),
        "target_edge_quantile": float(args.target_edge_quantile),
        "drug_min_degree_constraint": int(args.drug_min_degree),
        "target_min_degree_constraint": int(args.target_min_degree),
        "drug_weights": drug_weights,
        "target_weights": target_weights,
        "drug_feature_dim": int(drug_features.shape[1]),
        "target_feature_dim": int(target_features.shape[1]),
        "drug_blocks": [report.__dict__ for report in drug_reports],
        "target_blocks": [report.__dict__ for report in target_reports],
        "post_concat_feature_selection": {
            "enabled": bool(args.enable_post_feature_selection),
            "drug": drug_post_report.__dict__,
            "target": target_post_report.__dict__,
        },
        "drug_graph": drug_graph,
        "target_graph": target_graph,
    }
    write_json(output_dir / "similarity_graph_manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def inspect_outputs(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    manifest_path = output_dir / "similarity_graph_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    print(manifest_path.read_text(encoding="utf-8"))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build drug/protein similarity graphs from all extracted features.")
    sub = parser.add_subparsers(dest="command", required=True)

    build_parser = sub.add_parser("build", help="Build and save all-feature similarity graphs.")
    build_parser.add_argument("--drug-feature-dir", required=True)
    build_parser.add_argument("--target-feature-dir", required=True)
    build_parser.add_argument("--interaction-matrix", required=True)
    build_parser.add_argument("--interaction-sheet", default=None, help="Excel sheet name. Default: first sheet.")
    build_parser.add_argument("--output-dir", required=True)

    build_parser.add_argument(
        "--drug-edge-quantile",
        type=float,
        default=0.10,
        help="Quantile of pairwise drug distances used as the drug graph threshold. Default 0.10 keeps the closest 10%% of drug pairs.",
    )
    build_parser.add_argument(
        "--target-edge-quantile",
        type=float,
        default=0.10,
        help="Quantile of pairwise target distances used as the target graph threshold. Default 0.10 keeps the closest 10%% of target pairs.",
    )
    build_parser.add_argument(
        "--drug-min-degree",
        type=int,
        default=1,
        help="Locally add nearest missing edges only for drugs below this degree; never raises the global threshold.",
    )
    build_parser.add_argument(
        "--target-min-degree",
        type=int,
        default=1,
        help="Locally add nearest missing edges only for targets below this degree; never raises the global threshold.",
    )

    build_parser.add_argument("--drug-train-id-file", default=None, help="Optional train drug IDs for scaler fitting.")
    build_parser.add_argument("--target-train-id-file", default=None, help="Optional train target IDs for scaler fitting.")
    build_parser.add_argument(
        "--require-fold-fit",
        action="store_true",
        help=(
            "Require both train-ID files. Use this for cross-validation to prevent "
            "fold-sensitive transforms and graph thresholds from fitting on held-out entities."
        ),
    )
    build_parser.add_argument(
        "--duplicate-label-policy",
        choices=("warn", "error", "ignore"),
        default="error",
        help=(
            "Retained for CLI compatibility; standardized-identical drugs with conflicting labels always stop graph construction."
        ),
    )
    build_parser.add_argument("--disable-block-l2", action="store_true", help="Disable per-block row L2 normalization.")
    build_parser.add_argument(
        "--enable-post-feature-selection",
        action="store_true",
        help="After block fusion, standardize the concatenated drug/target matrices and remove unlabeled redundant columns by absolute correlation.",
    )
    build_parser.add_argument(
        "--post-feature-corr-threshold",
        type=float,
        default=0.90,
        help="Absolute correlation cutoff for --enable-post-feature-selection. Later columns correlated above this value are dropped.",
    )
    build_parser.add_argument(
        "--include-drug-graph-summary",
        action="store_true",
        help="Append simple graph_manifest summaries: atom count, edge count, edge/atom.",
    )

    build_parser.add_argument("--drug-chemberta-weight", type=float, default=1.0)
    build_parser.add_argument("--drug-morgan-weight", type=float, default=1.0)
    build_parser.add_argument(
        "--drug-descriptor-weight",
        type=float,
        default=1.0,
        help="Weight for molecular descriptor features; set to 0 for a true descriptor ablation.",
    )
    build_parser.add_argument("--drug-graph-summary-weight", type=float, default=0.5)
    build_parser.add_argument("--target-esm-weight", type=float, default=1.0)
    build_parser.add_argument("--target-ctd-weight", type=float, default=1.0)
    build_parser.add_argument("--target-qso-weight", type=float, default=1.0)
    build_parser.set_defaults(func=build)

    inspect = sub.add_parser("inspect", help="Print a saved similarity graph manifest.")
    inspect.add_argument("--output-dir", required=True)
    inspect.set_defaults(func=inspect_outputs)
    return parser


try:
    import torch
except ImportError:
    torch = None


if torch is not None:
    def torch_load_edge_index(path: str, device: Optional[str] = None):
        edge_index = torch.as_tensor(np.load(path), dtype=torch.long)
        return edge_index.to(device) if device is not None else edge_index


    def batch_unique_with_inverse(indices):
        
        unique = []
        mapping = {}
        inverse = []
        for value in indices.detach().cpu().tolist():
            value = int(value)
            if value not in mapping:
                mapping[value] = len(unique)
                unique.append(value)
            inverse.append(mapping[value])
        return (
            torch.as_tensor(unique, dtype=torch.long, device=indices.device),
            torch.as_tensor(inverse, dtype=torch.long, device=indices.device),
        )


    def batch_unique_with_inverse_and_positions(indices):
        
        unique = []
        positions = []
        mapping = {}
        inverse = []
        for pos, value in enumerate(indices.detach().cpu().tolist()):
            value = int(value)
            if value not in mapping:
                mapping[value] = len(unique)
                unique.append(value)
                positions.append(pos)
            inverse.append(mapping[value])
        return (
            torch.as_tensor(unique, dtype=torch.long, device=indices.device),
            torch.as_tensor(inverse, dtype=torch.long, device=indices.device),
            torch.as_tensor(positions, dtype=torch.long, device=indices.device),
        )


    def ensure_bidirectional_edge_index(edge_index):
        
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError("edge_index must have shape [2, num_edges].")
        if edge_index.numel() == 0:
            return edge_index.new_empty((2, 0))
        reverse = edge_index.flip(0)
        both = torch.cat([edge_index.long(), reverse.long()], dim=1)
        return torch.unique(both.t(), dim=0, sorted=True).t().contiguous()


    def subset_global_edge_index(edge_index_global, unique_global_indices, make_bidir: bool = True):
        
        device = unique_global_indices.device
        edge_index_global = edge_index_global.to(device)
        global_to_local = {
            int(global_idx): local_idx
            for local_idx, global_idx in enumerate(unique_global_indices.detach().cpu().tolist())
        }
        src_local = []
        dst_local = []
        for src, dst in edge_index_global.t().detach().cpu().tolist():
            if src in global_to_local and dst in global_to_local:
                src_local.append(global_to_local[src])
                dst_local.append(global_to_local[dst])
        if not src_local:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        local_edge_index = torch.as_tensor(
            [src_local, dst_local], dtype=torch.long, device=device
        )
        return ensure_bidirectional_edge_index(local_edge_index) if make_bidir else local_edge_index


    def common_preprocess_with_precomputed_graphs(
        x_drug_batch,
        x_target_batch,
        drug_indices,
        target_indices,
        drug_edge_index_global,
        target_edge_index_global,
    ):
        
        unique_drugs, inv_drug, drug_first_pos = batch_unique_with_inverse_and_positions(drug_indices.long())
        unique_targets, inv_target, target_first_pos = batch_unique_with_inverse_and_positions(target_indices.long())
        x_drug_unique = x_drug_batch[drug_first_pos]
        x_target_unique = x_target_batch[target_first_pos]
        drug_edge_index = subset_global_edge_index(
            drug_edge_index_global, unique_drugs, make_bidir=True
        )
        target_edge_index = subset_global_edge_index(
            target_edge_index_global, unique_targets, make_bidir=True
        )
        return x_drug_unique, x_target_unique, drug_edge_index, target_edge_index, inv_drug, inv_target


    def common_preprocess_dynamic_all_features(
        x_drug_unique_features,
        x_target_unique_features,
        drug_indices,
        target_indices,
        drug_threshold: float,
        target_threshold: float,
    ):
        
        unique_drugs, inv_drug = batch_unique_with_inverse(drug_indices.long())
        unique_targets, inv_target = batch_unique_with_inverse(target_indices.long())
        x_drug = x_drug_unique_features[unique_drugs]
        x_target = x_target_unique_features[unique_targets]

        drug_dist = torch.cdist(x_drug, x_drug, p=2)
        drug_adj = torch.triu((drug_dist <= drug_threshold).to(torch.long), diagonal=1)
        drug_edge_index = ensure_bidirectional_edge_index(
            drug_adj.nonzero(as_tuple=False).t().contiguous()
        )

        target_dist = torch.cdist(x_target, x_target, p=2)
        target_adj = torch.triu((target_dist <= target_threshold).to(torch.long), diagonal=1)
        target_edge_index = ensure_bidirectional_edge_index(
            target_adj.nonzero(as_tuple=False).t().contiguous()
        )
        return x_drug, x_target, drug_edge_index, target_edge_index, inv_drug, inv_target


def default_direct_run_argv() -> List[str]:
    
    project_dir = Path(__file__).resolve().parent
    drug_feature_dir = project_dir / "drug_feature_cache"
    target_feature_dir = project_dir / "target_feature_cache"
    interaction_matrix = project_dir / "Data" / "Target-Drug 0-1 Interaction Matrix.xlsx"
    output_dir = project_dir / "similarity_graph_cache_no_descriptor"

    required_paths = [
        drug_feature_dir / "chemberta_features_mean_max.csv",
        drug_feature_dir / "morgan_count_features.csv",
        target_feature_dir / "esm_features_mean_max.csv",
        target_feature_dir / "ctd_features.csv",
        target_feature_dir / "qso_features_raw.csv",
        interaction_matrix,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Direct graph construction requires completed drug/target feature extraction. "
            f"Missing file(s): {missing}"
        )

    return [
        "build",
        "--drug-feature-dir", str(drug_feature_dir),
        "--target-feature-dir", str(target_feature_dir),
        "--interaction-matrix", str(interaction_matrix),
        "--output-dir", str(output_dir),
        "--duplicate-label-policy", "error",
        "--drug-descriptor-weight", "0.0",
    ]


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if not effective_argv:
        effective_argv = default_direct_run_argv()
        print(
            "[Direct run] No command-line arguments supplied; building similarity graphs with:\n  "
            + " ".join(effective_argv),
            flush=True,
        )
    args = parser.parse_args(effective_argv)
    args.func(args)


if __name__ == "__main__":
    main()
