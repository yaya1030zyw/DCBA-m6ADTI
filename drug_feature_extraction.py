from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


DEFAULT_CHEMBERTA_MODEL = "DeepChem/ChemBERTa-77M-MLM"
MORGAN_RADIUS = 2
MORGAN_BITS = 1024

METAL_AND_SPECIAL_ATOMIC_NUMS = {
    3, 4, 11, 12, 13, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 51, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68,
    69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84,
    85, 87, 88, 89, 90, 91, 92,
}

COMMON_COUNTERION_METAL_ATOMIC_NUMS = {3, 11, 12, 19, 20, 37, 38, 55, 56}
FULL_RETENTION_METAL_ATOMIC_NUMS = METAL_AND_SPECIAL_ATOMIC_NUMS - COMMON_COUNTERION_METAL_ATOMIC_NUMS

COUNTERION_SMARTS = [
    "[Li+]", "[Na+]", "[K+]", "[Rb+]", "[Cs+]", "[Mg+2]", "[Ca+2]",
    "[Cl-]", "[Br-]", "[I-]", "[F-]",
    "O=S(=O)([O-])C(F)(F)F", "CS(=O)(=O)[O-]", "O=S(=O)([O-])O",
    "O=P([O-])([O-])[O-]",
]

DESCRIPTOR_NAMES = [
    "mol_weight",
    "logp",
    "tpsa",
    "hbd",
    "hba",
    "rotatable_bonds",
    "ring_count",
    "aromatic_ring_count",
    "aliphatic_ring_count",
    "heavy_atom_count",
    "hetero_atom_count",
    "fraction_csp3",
    "formal_charge",
    "fragment_count",
    "largest_fragment_atom_ratio",
    "metal_flag",
    "isotope_flag",
    "no_bond_flag",
]

LOG1P_DESCRIPTOR_NAMES = {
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


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def read_id_file(path: Path) -> List[str]:
    ids = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = line.strip().lstrip("\ufeff")
        if value:
            ids.append(value)
    return ids


def clean_smiles_text(smiles: str) -> str:
    return re.sub(r"\s+", "", str(smiles).strip())


def require_rdkit():
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import AllChem, Crippen, Descriptors, Lipinski, rdMolDescriptors
        from rdkit.Chem.MolStandardize import rdMolStandardize
        from rdkit.Chem import BRICS
    except ImportError as exc:
        raise ImportError(
            "RDKit is required for SMILES standardization, Morgan, descriptors, and graph features. "
            "Install rdkit, for example with conda-forge or the rdkit PyPI package."
        ) from exc

    RDLogger.DisableLog("rdApp.warning")
    return {
        "Chem": Chem,
        "DataStructs": DataStructs,
        "AllChem": AllChem,
        "Crippen": Crippen,
        "Descriptors": Descriptors,
        "Lipinski": Lipinski,
        "rdMolDescriptors": rdMolDescriptors,
        "rdMolStandardize": rdMolStandardize,
        "BRICS": BRICS,
    }


def load_smiles_table(
    input_path: Path,
    sheet_name: Optional[str] = None,
    id_col: str = "Drug ID",
    smiles_col: str = "SMILES",
) -> pd.DataFrame:
    if input_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(input_path, sheet_name=sheet_name or 0)
    elif input_path.suffix.lower() == ".csv":
        df = pd.read_csv(input_path)
    elif input_path.suffix.lower() in {".tsv", ".txt"}:
        df = pd.read_csv(input_path, sep="\t")
    else:
        raise ValueError(f"Unsupported input file type: {input_path.suffix}")

    missing = [col for col in (id_col, smiles_col) if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {missing}; available columns: {list(df.columns)}")

    out = df[[id_col, smiles_col]].copy()
    out.columns = ["drug_id", "smiles_original"]
    out["drug_id"] = out["drug_id"].astype(str)
    out["smiles_original"] = out["smiles_original"].astype(str)
    out["smiles_clean"] = out["smiles_original"].map(clean_smiles_text)
    if out["smiles_clean"].eq("").any():
        bad_ids = out.loc[out["smiles_clean"].eq(""), "drug_id"].tolist()
        raise ValueError(f"Empty SMILES after cleaning: {bad_ids[:10]}")
    if out["drug_id"].duplicated().any():
        dup = out.loc[out["drug_id"].duplicated(), "drug_id"].tolist()
        raise ValueError(f"Duplicate drug IDs found: {dup[:10]}")
    return out


def summarize_smiles_table(df: pd.DataFrame) -> dict:
    lengths = df["smiles_clean"].str.len().to_numpy()
    return {
        "n_drugs": int(len(df)),
        "missing_smiles": int(df["smiles_clean"].eq("").sum()),
        "duplicate_drug_ids": int(df["drug_id"].duplicated().sum()),
        "duplicate_raw_smiles": int(df["smiles_clean"].duplicated().sum()),
        "min_smiles_length": int(lengths.min()),
        "max_smiles_length": int(lengths.max()),
        "mean_smiles_length": float(lengths.mean()),
        "median_smiles_length": float(np.median(lengths)),
        "stereo_marker_count": int(df["smiles_clean"].str.contains(r"@|/|\\", regex=True).sum()),
        "multi_component_dot_count": int(df["smiles_clean"].str.contains(r"\.", regex=True).sum()),
    }


def _mol_to_smiles(mol, isomeric: bool = True) -> str:
    Chem = require_rdkit()["Chem"]
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=isomeric)


def _mol_has_metal_or_special(mol) -> bool:
    return any(atom.GetAtomicNum() in METAL_AND_SPECIAL_ATOMIC_NUMS for atom in mol.GetAtoms())


def _mol_has_full_retention_metal_or_special(mol) -> bool:
    return any(atom.GetAtomicNum() in FULL_RETENTION_METAL_ATOMIC_NUMS for atom in mol.GetAtoms())


def _mol_has_isotope(mol) -> bool:
    return any(atom.GetIsotope() != 0 for atom in mol.GetAtoms())


def _fragment_atom_counts(mol) -> List[int]:
    Chem = require_rdkit()["Chem"]
    return [len(frag) for frag in Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False)]


def _largest_organic_fragment(mol):
    Chem = require_rdkit()["Chem"]
    fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(fragments) == 1:
        return fragments[0], []

    def score(frag):
        has_carbon = any(atom.GetAtomicNum() == 6 for atom in frag.GetAtoms())
        heavy = frag.GetNumHeavyAtoms()
        covalent_bonds = frag.GetNumBonds()
        return (int(has_carbon), heavy, covalent_bonds)

    ranked = sorted(fragments, key=score, reverse=True)
    main = ranked[0]
    removed = [_mol_to_smiles(frag) for frag in ranked[1:]]
    return main, removed


def _is_simple_organic_salt(full_mol) -> bool:
    Chem = require_rdkit()["Chem"]
    fragments = Chem.GetMolFrags(full_mol, asMols=True, sanitizeFrags=True)
    if len(fragments) <= 1:
        return False
    if _mol_has_full_retention_metal_or_special(full_mol) or _mol_has_isotope(full_mol):
        return False
    carbon_fragments = [
        frag for frag in fragments if any(atom.GetAtomicNum() == 6 for atom in frag.GetAtoms())
    ]
    if not carbon_fragments:
        return False
    largest = max(frag.GetNumHeavyAtoms() for frag in carbon_fragments)
    small_other_fragments = [
        frag.GetNumHeavyAtoms()
        for frag in fragments
        if frag.GetNumHeavyAtoms() < largest
    ]
    return bool(small_other_fragments) and max(small_other_fragments) <= 8


def standardize_one_smiles(smiles: str, keep_salts: bool = False) -> dict:
    rd = require_rdkit()
    Chem = rd["Chem"]
    rdMolStandardize = rd["rdMolStandardize"]

    smiles = clean_smiles_text(smiles)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    normalizer = rdMolStandardize.Normalizer()
    reionizer = rdMolStandardize.Reionizer()
    uncharger = rdMolStandardize.Uncharger()

    normalized = normalizer.normalize(mol)
    normalized = reionizer.reionize(normalized)
    Chem.SanitizeMol(normalized)

    fragment_count = len(Chem.GetMolFrags(normalized, asMols=False, sanitizeFrags=False))
    formal_charge_full = int(Chem.GetFormalCharge(normalized))
    atom_counts = _fragment_atom_counts(normalized)
    largest_fragment_atom_ratio = (
        float(max(atom_counts) / sum(atom_counts)) if atom_counts and sum(atom_counts) > 0 else 0.0
    )
    any_metal_flag = int(_mol_has_metal_or_special(normalized))
    full_retention_metal_flag = int(_mol_has_full_retention_metal_or_special(normalized))
    isotope_flag = int(_mol_has_isotope(normalized))
    no_bond_flag = int(normalized.GetNumBonds() == 0)
    salt_flag = int(fragment_count > 1)

    special_keep_full = bool(full_retention_metal_flag or isotope_flag or no_bond_flag)
    strategy = "full_special_or_single_component"
    removed_fragments: List[str] = []
    model_mol = normalized

    if fragment_count > 1 and not keep_salts and not special_keep_full and _is_simple_organic_salt(normalized):
        model_mol, removed_fragments = _largest_organic_fragment(normalized)
        try:
            model_mol = uncharger.uncharge(model_mol)
            Chem.SanitizeMol(model_mol)
        except Exception:
            Chem.SanitizeMol(model_mol)
        strategy = "largest_organic_fragment_for_simple_salt"
    elif fragment_count > 1:
        strategy = "full_multicomponent_retained"

    smiles_canonical_full = Chem.MolToSmiles(normalized, canonical=True, isomericSmiles=True)
    smiles_model = Chem.MolToSmiles(model_mol, canonical=True, isomericSmiles=True)

    return {
        "smiles_original": smiles,
        "smiles_canonical_full": smiles_canonical_full,
        "smiles_model": smiles_model,
        "standardization_strategy": strategy,
        "removed_fragments": ".".join(removed_fragments),
        "fragment_count": int(fragment_count),
        "formal_charge_full": formal_charge_full,
        "formal_charge_model": int(Chem.GetFormalCharge(model_mol)),
        "largest_fragment_atom_ratio": largest_fragment_atom_ratio,
        "metal_flag": int(full_retention_metal_flag or (any_metal_flag and fragment_count == 1)),
        "counterion_metal_flag": int(any_metal_flag and not full_retention_metal_flag and fragment_count > 1),
        "isotope_flag": isotope_flag,
        "no_bond_flag": no_bond_flag,
        "salt_flag": salt_flag,
    }


def standardize_smiles_table(df: pd.DataFrame, keep_salts: bool = False) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        meta = standardize_one_smiles(row["smiles_clean"], keep_salts=keep_salts)
        meta["drug_id"] = row["drug_id"]
        rows.append(meta)
    out = pd.DataFrame(rows)
    cols = ["drug_id"] + [c for c in out.columns if c != "drug_id"]
    return out[cols]


def mol_from_model_smiles(smiles_model: str):
    Chem = require_rdkit()["Chem"]
    mol = Chem.MolFromSmiles(smiles_model)
    if mol is None:
        raise ValueError(f"Invalid model SMILES after standardization: {smiles_model}")
    return mol


def compute_descriptors(row: pd.Series) -> np.ndarray:
    rd = require_rdkit()
    Chem = rd["Chem"]
    Crippen = rd["Crippen"]
    Descriptors = rd["Descriptors"]
    Lipinski = rd["Lipinski"]
    rdMolDescriptors = rd["rdMolDescriptors"]

    mol = mol_from_model_smiles(row["smiles_model"])
    values = [
        float(Descriptors.MolWt(mol)),
        float(Crippen.MolLogP(mol)),
        float(rdMolDescriptors.CalcTPSA(mol)),
        float(Lipinski.NumHDonors(mol)),
        float(Lipinski.NumHAcceptors(mol)),
        float(Lipinski.NumRotatableBonds(mol)),
        float(rdMolDescriptors.CalcNumRings(mol)),
        float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
        float(mol.GetNumHeavyAtoms()),
        float(sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() not in (1, 6))),
        float(rdMolDescriptors.CalcFractionCSP3(mol)),
        float(Chem.GetFormalCharge(mol)),
        float(row["fragment_count"]),
        float(row["largest_fragment_atom_ratio"]),
        float(row["metal_flag"]),
        float(row["isotope_flag"]),
        float(row["no_bond_flag"]),
    ]
    return np.asarray(values, dtype=np.float32)


def compute_descriptor_frame(std_df: pd.DataFrame) -> pd.DataFrame:
    rows = [compute_descriptors(row) for _, row in std_df.iterrows()]
    out = pd.DataFrame(np.vstack(rows), columns=DESCRIPTOR_NAMES)
    out.insert(0, "drug_id", std_df["drug_id"].to_numpy())
    return out


def compute_morgan_count_fp(smiles_model: str, radius: int = MORGAN_RADIUS, n_bits: int = MORGAN_BITS) -> np.ndarray:
    rd = require_rdkit()
    AllChem = rd["AllChem"]
    mol = mol_from_model_smiles(smiles_model)
    fp = AllChem.GetHashedMorganFingerprint(
        mol,
        radius=radius,
        nBits=n_bits,
        useChirality=True,
        useFeatures=False,
    )
    arr = np.zeros(n_bits, dtype=np.float32)
    for idx, count in fp.GetNonzeroElements().items():
        arr[int(idx)] = float(count)
    return arr


def compute_morgan_frame(std_df: pd.DataFrame, radius: int = MORGAN_RADIUS, n_bits: int = MORGAN_BITS) -> pd.DataFrame:
    rows = [
        compute_morgan_count_fp(row["smiles_model"], radius=radius, n_bits=n_bits)
        for _, row in std_df.iterrows()
    ]
    names = [f"morgan_count_{i}" for i in range(n_bits)]
    out = pd.DataFrame(np.vstack(rows), columns=names)
    out.insert(0, "drug_id", std_df["drug_id"].to_numpy())
    return out


HYBRIDIZATION_TO_IDX = {
    "UNSPECIFIED": 0,
    "S": 1,
    "SP": 2,
    "SP2": 3,
    "SP3": 4,
    "SP3D": 5,
    "SP3D2": 6,
    "OTHER": 7,
}

CHIRAL_TO_IDX = {
    "CHI_UNSPECIFIED": 0,
    "CHI_TETRAHEDRAL_CW": 1,
    "CHI_TETRAHEDRAL_CCW": 2,
    "CHI_OTHER": 3,
}

BOND_TYPE_TO_IDX = {
    "UNSPECIFIED": 0,
    "SINGLE": 1,
    "DOUBLE": 2,
    "TRIPLE": 3,
    "AROMATIC": 4,
}

BOND_STEREO_TO_IDX = {
    "STEREONONE": 0,
    "STEREOANY": 1,
    "STEREOZ": 2,
    "STEREOE": 3,
    "STEREOCIS": 4,
    "STEREOTRANS": 5,
    "OTHER": 6,
}

BOND_DIR_TO_IDX = {
    "NONE": 0,
    "BEGINWEDGE": 1,
    "BEGINDASH": 2,
    "ENDDOWNRIGHT": 3,
    "ENDUPRIGHT": 4,
    "EITHERDOUBLE": 5,
    "UNKNOWN": 6,
}


def _bounded_int(value: int, low: int, high: int) -> int:
    return int(max(low, min(high, value)))


def mol_to_graph_arrays(smiles_model: str) -> dict:
    rd = require_rdkit()
    Chem = rd["Chem"]
    mol = mol_from_model_smiles(smiles_model)

    frag_atom_tuples = Chem.GetMolFrags(mol, asMols=False, sanitizeFrags=False)
    atom_to_frag: Dict[int, int] = {}
    for frag_idx, atom_indices in enumerate(frag_atom_tuples):
        for atom_idx in atom_indices:
            atom_to_frag[int(atom_idx)] = frag_idx

    node_cat = []
    node_float = []
    for atom in mol.GetAtoms():
        atomic_num = _bounded_int(atom.GetAtomicNum(), 0, 118)
        degree = _bounded_int(atom.GetTotalDegree(), 0, 10)
        formal_charge_idx = _bounded_int(atom.GetFormalCharge() + 5, 0, 10)
        hybrid = HYBRIDIZATION_TO_IDX.get(str(atom.GetHybridization()), HYBRIDIZATION_TO_IDX["OTHER"])
        total_hs = _bounded_int(atom.GetTotalNumHs(), 0, 8)
        chiral = CHIRAL_TO_IDX.get(str(atom.GetChiralTag()), CHIRAL_TO_IDX["CHI_OTHER"])
        frag_idx = _bounded_int(atom_to_frag.get(atom.GetIdx(), 0), 0, 15)
        node_cat.append([atomic_num, degree, formal_charge_idx, hybrid, total_hs, chiral, frag_idx])
        node_float.append([
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            float(atom.GetAtomicNum() in METAL_AND_SPECIAL_ATOMIC_NUMS),
            float(atom.GetIsotope() != 0),
            float(atom.GetMass() / 200.0),
        ])

    edge_index = []
    edge_cat = []
    edge_float = []
    for bond in mol.GetBonds():
        begin = bond.GetBeginAtomIdx()
        end = bond.GetEndAtomIdx()
        btype = BOND_TYPE_TO_IDX.get(str(bond.GetBondType()), BOND_TYPE_TO_IDX["UNSPECIFIED"])
        stereo = BOND_STEREO_TO_IDX.get(str(bond.GetStereo()), BOND_STEREO_TO_IDX["OTHER"])
        direction = BOND_DIR_TO_IDX.get(str(bond.GetBondDir()), BOND_DIR_TO_IDX["UNKNOWN"])
        cat = [btype, stereo, direction]
        flt = [float(bond.GetIsConjugated()), float(bond.IsInRing())]
        edge_index.extend([[begin, end], [end, begin]])
        edge_cat.extend([cat, cat])
        edge_float.extend([flt, flt])

    return {
        "node_cat": np.asarray(node_cat, dtype=np.int64),
        "node_float": np.asarray(node_float, dtype=np.float32),
        "edge_index": np.asarray(edge_index, dtype=np.int64).T if edge_index else np.zeros((2, 0), dtype=np.int64),
        "edge_cat": np.asarray(edge_cat, dtype=np.int64) if edge_cat else np.zeros((0, 3), dtype=np.int64),
        "edge_float": np.asarray(edge_float, dtype=np.float32) if edge_float else np.zeros((0, 2), dtype=np.float32),
    }


def save_graph_cache(std_df: pd.DataFrame, graph_dir: Path) -> pd.DataFrame:
    graph_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, row in std_df.iterrows():
        arrays = mol_to_graph_arrays(row["smiles_model"])
        graph_path = graph_dir / f"{row['drug_id']}.npz"
        np.savez_compressed(graph_path, **arrays)
        rows.append({
            "drug_id": row["drug_id"],
            "graph_path": str(graph_path),
            "num_atoms": int(arrays["node_cat"].shape[0]),
            "num_directed_edges": int(arrays["edge_index"].shape[1]),
        })
    return pd.DataFrame(rows)


def load_graph_npz(path: Path) -> dict:
    data = np.load(path)
    return {
        "node_cat": data["node_cat"],
        "node_float": data["node_float"],
        "edge_index": data["edge_index"],
        "edge_cat": data["edge_cat"],
        "edge_float": data["edge_float"],
    }


class ChemBERTaExtractor:
    def __init__(
        self,
        model_name: str = DEFAULT_CHEMBERTA_MODEL,
        device: str = "cpu",
        expected_hidden_size: int = 384,
    ) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "ChemBERTa extraction requires torch and transformers. "
                "Install them, or run extract-raw with --skip-chemberta."
            ) from exc

        self.torch = torch
        self.model_name = model_name
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        self.hidden_size = int(getattr(self.model.config, "hidden_size", expected_hidden_size))
        self.max_position_embeddings = int(getattr(self.model.config, "max_position_embeddings", 515))
        if expected_hidden_size and self.hidden_size != expected_hidden_size:
            print(
                f"[ChemBERTa] Warning: expected hidden size {expected_hidden_size}, "
                f"got {self.hidden_size} for {model_name}.",
                flush=True,
            )

    def token_length(self, smiles: str) -> int:
        encoded = self.tokenizer(smiles, truncation=False, add_special_tokens=True)
        return len(encoded["input_ids"])

    def _pool_smiles(self, smiles: str) -> np.ndarray:
        token_len = self.token_length(smiles)
        if token_len > self.max_position_embeddings:
            raise ValueError(
                f"Token length {token_len} exceeds ChemBERTa max_position_embeddings="
                f"{self.max_position_embeddings}; do not silently truncate SMILES."
            )

        torch = self.torch
        encoded = self.tokenizer(
            smiles,
            return_tensors="pt",
            truncation=False,
            add_special_tokens=True,
            return_special_tokens_mask=True,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded.get("attention_mask"),
            )
            hidden = outputs.last_hidden_state[0]

        keep = encoded["special_tokens_mask"][0].eq(0)
        if "attention_mask" in encoded:
            keep = keep & encoded["attention_mask"][0].eq(1)
        token_hidden = hidden[keep, :]
        if token_hidden.shape[0] == 0:
            raise RuntimeError(f"No non-special tokens for SMILES: {smiles}")
        mean_pool = token_hidden.mean(dim=0)
        max_pool = token_hidden.max(dim=0).values
        return torch.cat([mean_pool, max_pool], dim=0).detach().cpu().numpy().astype(np.float32)

    def _brics_fragments(self, smiles_model: str) -> List[str]:
        rd = require_rdkit()
        Chem = rd["Chem"]
        BRICS = rd["BRICS"]
        mol = mol_from_model_smiles(smiles_model)
        fragments = sorted(BRICS.BRICSDecompose(mol, returnMols=False))
        cleaned = []
        for frag in fragments:
            frag_mol = Chem.MolFromSmiles(frag)
            if frag_mol is None:
                continue
            cleaned.append(Chem.MolToSmiles(frag_mol, canonical=True, isomericSmiles=True))
        return cleaned

    def extract_one(self, smiles_model: str, allow_brics_overflow: bool = True) -> Tuple[np.ndarray, dict]:
        token_len = self.token_length(smiles_model)
        if token_len <= self.max_position_embeddings:
            return self._pool_smiles(smiles_model), {
                "lm_token_length": token_len,
                "lm_overflow_flag": 0,
                "lm_fragment_count": 1,
            }

        if not allow_brics_overflow:
            raise ValueError(
                f"SMILES exceeds ChemBERTa max positions: token_len={token_len}, "
                f"max={self.max_position_embeddings}"
            )

        fragments = self._brics_fragments(smiles_model)
        if not fragments:
            raise ValueError(f"ChemBERTa overflow and no valid BRICS fragments: {smiles_model}")
        pooled = []
        used_fragments = []
        for frag in fragments:
            if self.token_length(frag) <= self.max_position_embeddings:
                pooled.append(self._pool_smiles(frag))
                used_fragments.append(frag)
        if not pooled:
            raise ValueError(f"All BRICS fragments exceed ChemBERTa position limit for: {smiles_model}")
        stacked = np.vstack(pooled)
        hidden = stacked.shape[1] // 2
        vector = np.concatenate(
            [stacked[:, :hidden].mean(axis=0), stacked[:, hidden:].max(axis=0)],
            axis=0,
        ).astype(np.float32)
        return vector, {
            "lm_token_length": token_len,
            "lm_overflow_flag": 1,
            "lm_fragment_count": len(used_fragments),
        }

    def extract_frame(
        self,
        std_df: pd.DataFrame,
        cache_dir: Path,
        force: bool = False,
        allow_brics_overflow: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        cache_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        meta_rows = []
        for idx, row in std_df.iterrows():
            drug_id = row["drug_id"]
            cache_path = cache_dir / f"{drug_id}.npy"
            meta_path = cache_dir / f"{drug_id}.json"
            if cache_path.exists() and meta_path.exists() and not force:
                vector = np.load(cache_path)
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            else:
                start = time.time()
                vector, meta = self.extract_one(
                    row["smiles_model"],
                    allow_brics_overflow=allow_brics_overflow,
                )
                np.save(cache_path, vector)
                write_json(meta_path, meta)
                print(
                    f"[ChemBERTa] {idx + 1}/{len(std_df)} {drug_id} "
                    f"token_len={meta['lm_token_length']} overflow={meta['lm_overflow_flag']} "
                    f"time={time.time() - start:.1f}s",
                    flush=True,
                )
            rows.append(vector)
            meta_rows.append({"drug_id": drug_id, **meta})

        matrix = np.vstack(rows).astype(np.float32)
        feature_names = [f"chemberta_mean_{i}" for i in range(self.hidden_size)] + [
            f"chemberta_max_{i}" for i in range(self.hidden_size)
        ]
        features = pd.DataFrame(matrix, columns=feature_names)
        features.insert(0, "drug_id", std_df["drug_id"].to_numpy())
        return features, pd.DataFrame(meta_rows)


@dataclass
class NumpyRobustScaler:
    center_: Optional[np.ndarray] = None
    scale_: Optional[np.ndarray] = None
    eps: float = 1e-12

    def fit(self, x: np.ndarray) -> "NumpyRobustScaler":
        x = np.asarray(x, dtype=np.float64)
        self.center_ = np.median(x, axis=0)
        q75 = np.percentile(x, 75, axis=0)
        q25 = np.percentile(x, 25, axis=0)
        scale = q75 - q25
        scale[scale < self.eps] = 1.0
        self.scale_ = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("Robust scaler is not fitted.")
        x = np.asarray(x, dtype=np.float64)
        return ((x - self.center_) / self.scale_).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def to_dict(self) -> dict:
        return {
            "center": None if self.center_ is None else self.center_.tolist(),
            "scale": None if self.scale_ is None else self.scale_.tolist(),
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "NumpyRobustScaler":
        scaler = cls(eps=float(payload.get("eps", 1e-12)))
        scaler.center_ = np.asarray(payload["center"], dtype=np.float64)
        scaler.scale_ = np.asarray(payload["scale"], dtype=np.float64)
        return scaler


def preprocess_descriptor_matrix(desc: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
    out = np.asarray(desc, dtype=np.float32).copy()
    for idx, name in enumerate(feature_names):
        if name in LOG1P_DESCRIPTOR_NAMES:
            out[:, idx] = np.log1p(np.clip(out[:, idx], a_min=0.0, a_max=None))
    return out


def fit_fold_preprocess(raw_dir: Path, train_id_file: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    desc_df = pd.read_csv(raw_dir / "descriptor_features_raw.csv")
    morgan_df = pd.read_csv(raw_dir / "morgan_count_features.csv")
    if desc_df["drug_id"].astype(str).tolist() != morgan_df["drug_id"].astype(str).tolist():
        raise ValueError("Descriptor and Morgan feature files have different drug ID order.")

    drug_ids = desc_df["drug_id"].astype(str).tolist()
    train_ids = set(read_id_file(train_id_file))
    train_mask = np.asarray([drug_id in train_ids for drug_id in drug_ids], dtype=bool)
    if not np.any(train_mask):
        raise ValueError("No train IDs matched drug_id values.")

    desc_names = [c for c in desc_df.columns if c != "drug_id"]
    desc_raw = desc_df[desc_names].to_numpy(dtype=np.float32)
    desc_log = preprocess_descriptor_matrix(desc_raw, desc_names)
    scaler = NumpyRobustScaler().fit(desc_log[train_mask])
    desc_scaled = scaler.transform(desc_log)

    morgan_names = [c for c in morgan_df.columns if c != "drug_id"]
    morgan_log1p = np.log1p(morgan_df[morgan_names].to_numpy(dtype=np.float32)).astype(np.float32)

    np.save(output_dir / "descriptor_scaled.npy", desc_scaled)
    np.save(output_dir / "morgan_log1p.npy", morgan_log1p)
    pd.DataFrame({"drug_id": drug_ids, "is_train": train_mask.astype(int)}).to_csv(
        output_dir / "drug_id_order.csv", index=False
    )
    write_json(
        output_dir / "descriptor_preprocessor.json",
        {
            "descriptor_names": desc_names,
            "log1p_descriptor_names": sorted(LOG1P_DESCRIPTOR_NAMES),
            "robust_scaler": scaler.to_dict(),
        },
    )
    write_json(
        output_dir / "preprocess_summary.json",
        {
            "n_drugs": len(drug_ids),
            "n_train": int(train_mask.sum()),
            "descriptor_dim": int(desc_scaled.shape[1]),
            "morgan_dim": int(morgan_log1p.shape[1]),
        },
    )
    print(f"Saved fold preprocessing outputs to: {output_dir}")


def extract_raw(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_smiles_table(input_path, args.sheet, args.id_col, args.smiles_col)
    basic_summary = summarize_smiles_table(df)
    df.to_csv(output_dir / "drug_smiles_cleaned.csv", index=False)

    std_df = standardize_smiles_table(df, keep_salts=args.keep_salts)
    std_df.to_csv(output_dir / "drug_smiles_standardized.csv", index=False)

    unique_std_df = std_df.drop_duplicates("smiles_model", keep="first").reset_index(drop=True)
    canonical_by_smiles = unique_std_df.set_index("smiles_model")["drug_id"].to_dict()
    alias_map = std_df[["drug_id", "smiles_model"]].copy()
    alias_map["canonical_drug_id"] = alias_map["smiles_model"].map(canonical_by_smiles)
    alias_map[["drug_id", "canonical_drug_id", "smiles_model"]].to_csv(
        output_dir / "drug_structure_aliases.csv", index=False
    )

    duplicate_groups = (
        std_df.groupby("smiles_model")["drug_id"]
        .apply(list)
        .reset_index(name="drug_ids")
    )
    duplicate_groups = duplicate_groups[duplicate_groups["drug_ids"].map(len) > 1]
    duplicate_payload = [
        {"smiles_model": row["smiles_model"], "drug_ids": row["drug_ids"]}
        for _, row in duplicate_groups.iterrows()
    ]

    
    desc = compute_descriptor_frame(unique_std_df)
    desc.to_csv(output_dir / "descriptor_features_raw.csv", index=False)

    morgan = compute_morgan_frame(unique_std_df, radius=args.morgan_radius, n_bits=args.morgan_bits)
    morgan.to_csv(output_dir / "morgan_count_features.csv", index=False)
    np.save(output_dir / "morgan_count_features.npy", morgan.drop(columns=["drug_id"]).to_numpy(np.float32))

    graph_manifest = save_graph_cache(unique_std_df, output_dir / "graph_cache")
    graph_manifest.to_csv(output_dir / "graph_manifest.csv", index=False)

    manifest = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "id_col": args.id_col,
        "smiles_col": args.smiles_col,
        "basic_summary": basic_summary,
        "standardized_summary": {
            "n_drugs": int(len(std_df)),
            "n_unique_model_structures": int(len(unique_std_df)),
            "n_duplicate_aliases_collapsed": int(len(std_df) - len(unique_std_df)),
            "fragment_count_gt_1": int((std_df["fragment_count"] > 1).sum()),
            "metal_flag_count": int(std_df["metal_flag"].sum()),
            "counterion_metal_flag_count": int(std_df["counterion_metal_flag"].sum()),
            "isotope_flag_count": int(std_df["isotope_flag"].sum()),
            "no_bond_flag_count": int(std_df["no_bond_flag"].sum()),
            "duplicate_model_smiles_groups": duplicate_payload,
        },
        "morgan_radius": args.morgan_radius,
        "morgan_bits": args.morgan_bits,
        "morgan_include_chirality": True,
        "descriptor_dim": len(DESCRIPTOR_NAMES),
        "chemberta_included": bool(args.include_chemberta and not args.skip_chemberta),
    }

    if args.include_chemberta and not args.skip_chemberta:
        extractor = ChemBERTaExtractor(
            model_name=args.chemberta_model,
            device=args.device,
            expected_hidden_size=args.expected_chemberta_hidden,
        )
        lm_df, lm_meta = extractor.extract_frame(
            unique_std_df,
            cache_dir=output_dir / "chemberta_cache",
            force=args.force_chemberta,
            allow_brics_overflow=not args.disable_brics_overflow,
        )
        lm_df.to_csv(output_dir / "chemberta_features_mean_max.csv", index=False)
        lm_meta.to_csv(output_dir / "chemberta_metadata.csv", index=False)
        np.save(output_dir / "chemberta_features_mean_max.npy", lm_df.drop(columns=["drug_id"]).to_numpy(np.float32))
        manifest["chemberta_model"] = args.chemberta_model
        manifest["chemberta_dim"] = len(lm_df.columns) - 1
        manifest["chemberta_max_position_embeddings"] = extractor.max_position_embeddings
        manifest["lm_overflow_count"] = int(lm_meta["lm_overflow_flag"].sum())

    np.savez_compressed(
        output_dir / "raw_drug_features.npz",
        drug_id=unique_std_df["drug_id"].astype(str).to_numpy(),
        descriptors=desc.drop(columns=["drug_id"]).to_numpy(np.float32),
        morgan_counts=morgan.drop(columns=["drug_id"]).to_numpy(np.float32),
        descriptor_names=np.asarray(DESCRIPTOR_NAMES, dtype=object),
        morgan_feature_names=np.asarray([c for c in morgan.columns if c != "drug_id"], dtype=object),
    )
    write_json(output_dir / "raw_feature_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def inspect_table(args: argparse.Namespace) -> None:
    df = load_smiles_table(Path(args.input), args.sheet, args.id_col, args.smiles_col)
    print(json.dumps(summarize_smiles_table(df), ensure_ascii=False, indent=2))
    print(df.head(args.head).to_string(index=False))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Drug SMILES feature extraction.")
    sub = parser.add_subparsers(dest="command", required=True)

    inspect = sub.add_parser("inspect-table", help="Inspect SMILES table without requiring RDKit.")
    inspect.add_argument("--input", required=True)
    inspect.add_argument("--sheet", default=None)
    inspect.add_argument("--id-col", default="Drug ID")
    inspect.add_argument("--smiles-col", default="SMILES")
    inspect.add_argument("--head", type=int, default=5)
    inspect.set_defaults(func=inspect_table)

    raw = sub.add_parser("extract-raw", help="Extract standardized SMILES, Morgan, descriptors, graph, and optional ChemBERTa.")
    raw.add_argument("--input", required=True, help="Input xlsx/csv/tsv file.")
    raw.add_argument("--output-dir", required=True, help="Output cache directory.")
    raw.add_argument("--sheet", default=None, help="Excel sheet name. Default: first sheet.")
    raw.add_argument("--id-col", default="Drug ID", help="Drug ID column name.")
    raw.add_argument("--smiles-col", default="SMILES", help="SMILES column name.")
    raw.add_argument("--keep-salts", action="store_true", help="Keep full salts/multicomponent SMILES for all drugs.")
    raw.add_argument("--morgan-radius", type=int, default=MORGAN_RADIUS)
    raw.add_argument("--morgan-bits", type=int, default=MORGAN_BITS)
    raw.add_argument("--include-chemberta", action="store_true", help="Extract frozen ChemBERTa features.")
    raw.add_argument("--skip-chemberta", action="store_true", help="Skip ChemBERTa even if --include-chemberta is present.")
    raw.add_argument("--chemberta-model", default=DEFAULT_CHEMBERTA_MODEL)
    raw.add_argument("--expected-chemberta-hidden", type=int, default=384)
    raw.add_argument("--device", default="cpu")
    raw.add_argument("--force-chemberta", action="store_true")
    raw.add_argument(
        "--disable-brics-overflow",
        action="store_true",
        help="Raise on ChemBERTa token overflow instead of BRICS fragment aggregation.",
    )
    raw.set_defaults(func=extract_raw)

    prep = sub.add_parser("fit-fold-preprocess", help="Fit descriptor RobustScaler on one train fold.")
    prep.add_argument("--raw-dir", required=True, help="Directory from extract-raw.")
    prep.add_argument("--train-id-file", required=True, help="One training drug_id per line.")
    prep.add_argument("--output-dir", required=True, help="Fold-specific output directory.")
    prep.set_defaults(func=lambda args: fit_fold_preprocess(
        Path(args.raw_dir), Path(args.train_id_file), Path(args.output_dir)
    ))
    return parser


try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


if nn is not None:
    def collate_graph_arrays(graphs: Sequence[dict], device: Optional[str] = None) -> dict:
        node_cat_list = []
        node_float_list = []
        edge_index_list = []
        edge_cat_list = []
        edge_float_list = []
        batch_list = []
        node_offset = 0
        for graph_idx, graph in enumerate(graphs):
            n_nodes = int(graph["node_cat"].shape[0])
            node_cat_list.append(graph["node_cat"])
            node_float_list.append(graph["node_float"])
            batch_list.append(np.full(n_nodes, graph_idx, dtype=np.int64))
            if graph["edge_index"].shape[1] > 0:
                edge_index_list.append(graph["edge_index"] + node_offset)
                edge_cat_list.append(graph["edge_cat"])
                edge_float_list.append(graph["edge_float"])
            node_offset += n_nodes

        if edge_index_list:
            edge_index = np.concatenate(edge_index_list, axis=1)
            edge_cat = np.concatenate(edge_cat_list, axis=0)
            edge_float = np.concatenate(edge_float_list, axis=0)
        else:
            edge_index = np.zeros((2, 0), dtype=np.int64)
            edge_cat = np.zeros((0, 3), dtype=np.int64)
            edge_float = np.zeros((0, 2), dtype=np.float32)

        out = {
            "node_cat": torch.as_tensor(np.concatenate(node_cat_list, axis=0), dtype=torch.long),
            "node_float": torch.as_tensor(np.concatenate(node_float_list, axis=0), dtype=torch.float32),
            "edge_index": torch.as_tensor(edge_index, dtype=torch.long),
            "edge_cat": torch.as_tensor(edge_cat, dtype=torch.long),
            "edge_float": torch.as_tensor(edge_float, dtype=torch.float32),
            "batch": torch.as_tensor(np.concatenate(batch_list, axis=0), dtype=torch.long),
        }
        if device is not None:
            out = {key: value.to(device) for key, value in out.items()}
        return out


    def load_and_collate_graphs(graph_paths: Sequence[Path], device: Optional[str] = None) -> dict:
        return collate_graph_arrays([load_graph_npz(Path(path)) for path in graph_paths], device=device)


    class MLP(nn.Module):
        def __init__(self, dims: Sequence[int], dropout: float) -> None:
            super().__init__()
            layers = []
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                if i < len(dims) - 2:
                    layers.extend([nn.LayerNorm(dims[i + 1]), nn.GELU(), nn.Dropout(dropout)])
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x)


    class ChemBERTaProjector(nn.Module):
        def __init__(self, input_dim: int = 768, dropout: float = 0.15) -> None:
            super().__init__()
            if input_dim <= 0:
                raise ValueError("ChemBERTa input_dim must be positive.")
            self.input_dim = int(input_dim)
            self.norm = nn.LayerNorm(self.input_dim)
            self.fc1 = nn.Linear(self.input_dim, 192)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(192, 96)

        def forward(self, x_lm_768):
            z = self.norm(x_lm_768)
            z = self.drop(self.act(self.fc1(z)))
            return self.fc2(z)


    class AtomEncoder(nn.Module):
        def __init__(self, hidden_dim: int = 96) -> None:
            super().__init__()
            self.atomic_num = nn.Embedding(119, hidden_dim)
            self.degree = nn.Embedding(11, hidden_dim)
            self.formal_charge = nn.Embedding(11, hidden_dim)
            self.hybridization = nn.Embedding(8, hidden_dim)
            self.total_hs = nn.Embedding(9, hidden_dim)
            self.chiral = nn.Embedding(4, hidden_dim)
            self.fragment = nn.Embedding(16, hidden_dim)
            self.float_proj = nn.Linear(5, hidden_dim)
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(self, node_cat, node_float):
            node_cat = node_cat.long()
            z = (
                self.atomic_num(node_cat[:, 0].clamp(0, 118))
                + self.degree(node_cat[:, 1].clamp(0, 10))
                + self.formal_charge(node_cat[:, 2].clamp(0, 10))
                + self.hybridization(node_cat[:, 3].clamp(0, 7))
                + self.total_hs(node_cat[:, 4].clamp(0, 8))
                + self.chiral(node_cat[:, 5].clamp(0, 3))
                + self.fragment(node_cat[:, 6].clamp(0, 15))
                + self.float_proj(node_float.float())
            )
            return self.norm(z)


    class BondEncoder(nn.Module):
        def __init__(self, hidden_dim: int = 96) -> None:
            super().__init__()
            self.bond_type = nn.Embedding(5, hidden_dim)
            self.stereo = nn.Embedding(7, hidden_dim)
            self.direction = nn.Embedding(7, hidden_dim)
            self.float_proj = nn.Linear(2, hidden_dim)
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(self, edge_cat, edge_float):
            if edge_cat.numel() == 0:
                return edge_float.new_zeros((0, self.float_proj.out_features))
            edge_cat = edge_cat.long()
            z = (
                self.bond_type(edge_cat[:, 0].clamp(0, 4))
                + self.stereo(edge_cat[:, 1].clamp(0, 6))
                + self.direction(edge_cat[:, 2].clamp(0, 6))
                + self.float_proj(edge_float.float())
            )
            return self.norm(z)


    class ResidualGINEConv(nn.Module):
        def __init__(self, hidden_dim: int = 96, dropout: float = 0.15) -> None:
            super().__init__()
            self.eps = nn.Parameter(torch.zeros(1))
            self.mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(self, x, edge_index, edge_emb):
            agg = x.new_zeros(x.shape)
            if edge_index.numel() > 0:
                src = edge_index[0].long()
                dst = edge_index[1].long()
                msg = torch.relu(x[src] + edge_emb)
                agg.index_add_(0, dst, msg)
            updated = self.mlp((1.0 + self.eps) * x + agg)
            return self.norm(x + updated)


    def graph_mean_max_pool(x, batch):
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        batch_size = int(batch.max().item()) + 1 if batch.numel() else 1
        pooled_mean = []
        pooled_max = []
        for graph_idx in range(batch_size):
            mask = batch == graph_idx
            if not torch.any(mask):
                pooled_mean.append(x.new_zeros(x.shape[1]))
                pooled_max.append(x.new_zeros(x.shape[1]))
            else:
                values = x[mask]
                pooled_mean.append(values.mean(dim=0))
                pooled_max.append(values.max(dim=0).values)
        return torch.cat([torch.stack(pooled_mean, dim=0), torch.stack(pooled_max, dim=0)], dim=-1)


    class GINEGraphEncoder(nn.Module):
        def __init__(self, hidden_dim: int = 96, num_layers: int = 2, dropout: float = 0.15) -> None:
            super().__init__()
            self.atom_encoder = AtomEncoder(hidden_dim)
            self.bond_encoder = BondEncoder(hidden_dim)
            self.layers = nn.ModuleList([
                ResidualGINEConv(hidden_dim, dropout=dropout) for _ in range(num_layers)
            ])
            self.pool_projector = nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )

        def forward(self, graph_batch: dict):
            x = self.atom_encoder(graph_batch["node_cat"], graph_batch["node_float"])
            edge_emb = self.bond_encoder(graph_batch["edge_cat"], graph_batch["edge_float"])
            for layer in self.layers:
                x = layer(x, graph_batch["edge_index"], edge_emb)
            pooled = graph_mean_max_pool(x, graph_batch.get("batch"))
            return self.pool_projector(pooled)


    class MorganProjector(nn.Module):
        def __init__(self, input_dim: int = MORGAN_BITS, dropout: float = 0.10) -> None:
            super().__init__()
            if input_dim <= 0:
                raise ValueError("Morgan input_dim must be positive.")
            self.net = MLP([int(input_dim), 128, 64], dropout=dropout)

        def forward(self, x_morgan_log1p):
            return self.net(x_morgan_log1p)


    class DescriptorProjector(nn.Module):
        def __init__(self, input_dim: int = len(DESCRIPTOR_NAMES), dropout: float = 0.10) -> None:
            super().__init__()
            if input_dim <= 0:
                raise ValueError("Descriptor input_dim must be positive.")
            self.net = nn.Sequential(
                nn.LayerNorm(int(input_dim)),
                nn.Linear(int(input_dim), 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, 32),
            )

        def forward(self, x_desc_scaled):
            return self.net(x_desc_scaled)


    class AuxiliaryFusion(nn.Module):
        def __init__(self, dropout: float = 0.10) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.LayerNorm(96),
                nn.Linear(96, 64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 64),
            )

        def forward(self, z_morgan_64, z_desc_32):
            return self.net(torch.cat([z_morgan_64, z_desc_32], dim=-1))


    class StructureFusion(nn.Module):
        def __init__(self, dropout: float = 0.15) -> None:
            super().__init__()
            self.mlp = nn.Sequential(
                nn.LayerNorm(160),
                nn.Linear(160, 128),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(128, 96),
            )
            self.norm = nn.LayerNorm(96)

        def forward(self, z_graph_96, z_aux_64):
            delta = self.mlp(torch.cat([z_graph_96, z_aux_64], dim=-1))
            return self.norm(z_graph_96 + delta)


    class DrugGatedFusion(nn.Module):
        def __init__(self, modality_dropout: float = 0.10) -> None:
            super().__init__()
            self.modality_dropout = modality_dropout
            self.fc1 = nn.Linear(192, 32)
            self.fc2 = nn.Linear(32, 96)
            nn.init.zeros_(self.fc2.bias)
            self.norm = nn.LayerNorm(96)

        def _apply_modality_dropout(self, z_lm, z_struct):
            if not self.training or self.modality_dropout <= 0:
                return z_lm, z_struct
            batch = z_lm.shape[0]
            rnd = torch.rand(batch, device=z_lm.device)
            lm_zero = (rnd < self.modality_dropout).view(batch, 1)
            struct_zero = ((rnd >= self.modality_dropout) & (rnd < 2 * self.modality_dropout)).view(batch, 1)
            return z_lm.masked_fill(lm_zero, 0.0), z_struct.masked_fill(struct_zero, 0.0)

        def forward(self, z_lm_96, z_struct_96):
            z_lm_96, z_struct_96 = self._apply_modality_dropout(z_lm_96, z_struct_96)
            gate = torch.sigmoid(self.fc2(torch.nn.functional.gelu(self.fc1(torch.cat([z_lm_96, z_struct_96], dim=-1)))))
            return self.norm(gate * z_lm_96 + (1.0 - gate) * z_struct_96)


    class DrugFeatureModel(nn.Module):
        def __init__(
            self,
            chemberta_dim: int = 768,
            morgan_dim: int = MORGAN_BITS,
            descriptor_dim: int = len(DESCRIPTOR_NAMES),
        ) -> None:
            super().__init__()
            self.lm_projector = ChemBERTaProjector(
                input_dim=chemberta_dim, dropout=0.15
            )
            self.graph_encoder = GINEGraphEncoder(hidden_dim=96, num_layers=2, dropout=0.15)
            self.morgan_projector = MorganProjector(
                input_dim=morgan_dim, dropout=0.10
            )
            self.descriptor_projector = DescriptorProjector(
                input_dim=descriptor_dim, dropout=0.10
            )
            self.aux_fusion = AuxiliaryFusion(dropout=0.10)
            self.structure_fusion = StructureFusion(dropout=0.15)
            self.gated_fusion = DrugGatedFusion(modality_dropout=0.10)

        def forward(self, x_lm_768, graph_batch, x_morgan_log1p_1024, x_desc_scaled_18):
            z_lm = self.lm_projector(x_lm_768)
            z_graph = self.graph_encoder(graph_batch)
            z_morgan = self.morgan_projector(x_morgan_log1p_1024)
            z_desc = self.descriptor_projector(x_desc_scaled_18)
            z_aux = self.aux_fusion(z_morgan, z_desc)
            z_struct = self.structure_fusion(z_graph, z_aux)
            return self.gated_fusion(z_lm, z_struct)


def default_direct_run_argv() -> List[str]:
    
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / "Data" / "drug_smiles.xlsx"
    output_dir = project_dir / "drug_feature_cache"
    if not input_path.exists():
        raise FileNotFoundError(f"Default drug SMILES file not found: {input_path}")

    return [
        "extract-raw",
        "--input", str(input_path),
        "--output-dir", str(output_dir),
        "--include-chemberta",
        "--device", "cpu",
    ]


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if not effective_argv:
        effective_argv = default_direct_run_argv()
        print(
            "[Direct run] No command-line arguments supplied; running full drug "
            "feature extraction with:\n  " + " ".join(effective_argv),
            flush=True,
        )
    args = parser.parse_args(effective_argv)
    args.func(args)


if __name__ == "__main__":
    main()
