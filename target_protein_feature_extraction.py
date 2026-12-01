from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


AA20 = "ACDEFGHIKLMNPQRSTVWY"
AA20_SET = set(AA20)
DEFAULT_MODEL_NAME = "facebook/esm2_t6_8M_UR50D"




SCHNEIDER_WREDE_DISTANCE: Dict[str, float] = {
    "GW": 0.923, "GV": 0.464, "GT": 0.272, "GS": 0.158, "GR": 1.0, "GQ": 0.467,
    "GP": 0.323, "GY": 0.728, "GG": 0.0, "GF": 0.727, "GE": 0.807, "GD": 0.776,
    "GC": 0.312, "GA": 0.206, "GN": 0.381, "GM": 0.557, "GL": 0.591, "GK": 0.894,
    "GI": 0.592, "GH": 0.769, "ME": 0.879, "MD": 0.932, "MG": 0.569, "MF": 0.182,
    "MA": 0.383, "MC": 0.276, "MM": 0.0, "ML": 0.062, "MN": 0.447, "MI": 0.058,
    "MH": 0.648, "MK": 0.884, "MT": 0.358, "MW": 0.391, "MV": 0.12, "MQ": 0.372,
    "MP": 0.285, "MS": 0.417, "MR": 1.0, "MY": 0.255, "FP": 0.42, "FQ": 0.459,
    "FR": 1.0, "FS": 0.548, "FT": 0.499, "FV": 0.252, "FW": 0.207, "FY": 0.179,
    "FA": 0.508, "FC": 0.405, "FD": 0.977, "FE": 0.918, "FF": 0.0, "FG": 0.69,
    "FH": 0.663, "FI": 0.128, "FK": 0.903, "FL": 0.131, "FM": 0.169, "FN": 0.541,
    "SY": 0.615, "SS": 0.0, "SR": 1.0, "SQ": 0.358, "SP": 0.181, "SW": 0.827,
    "SV": 0.342, "ST": 0.174, "SK": 0.883, "SI": 0.478, "SH": 0.718, "SN": 0.289,
    "SM": 0.44, "SL": 0.474, "SC": 0.185, "SA": 0.1, "SG": 0.17, "SF": 0.622,
    "SE": 0.812, "SD": 0.801, "YI": 0.23, "YH": 0.678, "YK": 0.904, "YM": 0.268,
    "YL": 0.219, "YN": 0.512, "YA": 0.587, "YC": 0.478, "YE": 0.932, "YD": 1.0,
    "YG": 0.782, "YF": 0.202, "YY": 0.0, "YQ": 0.404, "YP": 0.444, "YS": 0.612,
    "YR": 0.995, "YT": 0.557, "YW": 0.244, "YV": 0.328, "LF": 0.139, "LG": 0.596,
    "LD": 0.944, "LE": 0.892, "LC": 0.296, "LA": 0.405, "LN": 0.452, "LL": 0.0,
    "LM": 0.062, "LK": 0.893, "LH": 0.653, "LI": 0.013, "LV": 0.133, "LW": 0.341,
    "LT": 0.397, "LR": 1.0, "LS": 0.443, "LP": 0.309, "LQ": 0.376, "LY": 0.205,
    "RT": 0.808, "RV": 0.914, "RW": 1.0, "RP": 0.796, "RQ": 0.668, "RR": 0.0,
    "RS": 0.86, "RY": 0.859, "RD": 0.305, "RE": 0.225, "RF": 0.977, "RG": 0.928,
    "RA": 0.919, "RC": 0.905, "RL": 0.92, "RM": 0.908, "RN": 0.69, "RH": 0.498,
    "RI": 0.929, "RK": 0.141, "VH": 0.649, "VI": 0.135, "EM": 0.83, "EL": 0.854,
    "EN": 0.599, "EI": 0.86, "EH": 0.406, "EK": 0.143, "EE": 0.0, "ED": 0.133,
    "EG": 0.779, "EF": 0.932, "EA": 0.79, "EC": 0.788, "VM": 0.12, "EY": 0.837,
    "VN": 0.38, "ET": 0.682, "EW": 1.0, "EV": 0.824, "EQ": 0.598, "EP": 0.688,
    "ES": 0.726, "ER": 0.234, "VP": 0.212, "VQ": 0.339, "VR": 1.0, "VT": 0.305,
    "VW": 0.472, "KC": 0.871, "KA": 0.889, "KG": 0.9, "KF": 0.957, "KE": 0.149,
    "KD": 0.279, "KK": 0.0, "KI": 0.899, "KH": 0.438, "KN": 0.667, "KM": 0.871,
    "KL": 0.892, "KS": 0.825, "KR": 0.154, "KQ": 0.639, "KP": 0.757, "KW": 1.0,
    "KV": 0.882, "KT": 0.759, "KY": 0.848, "DN": 0.56, "DL": 0.841, "DM": 0.819,
    "DK": 0.249, "DH": 0.435, "DI": 0.847, "DF": 0.924, "DG": 0.697, "DD": 0.0,
    "DE": 0.124, "DC": 0.742, "DA": 0.729, "DY": 0.836, "DV": 0.797, "DW": 1.0,
    "DT": 0.649, "DR": 0.295, "DS": 0.667, "DP": 0.657, "DQ": 0.584, "QQ": 0.0,
    "QP": 0.272, "QS": 0.461, "QR": 1.0, "QT": 0.389, "QW": 0.831, "QV": 0.464,
    "QY": 0.522, "QA": 0.512, "QC": 0.462, "QE": 0.861, "QD": 0.903, "QG": 0.648,
    "QF": 0.671, "QI": 0.532, "QH": 0.765, "QK": 0.881, "QM": 0.505, "QL": 0.518,
    "QN": 0.181, "WG": 0.829, "WF": 0.196, "WE": 0.931, "WD": 1.0, "WC": 0.56,
    "WA": 0.658, "WN": 0.631, "WM": 0.344, "WL": 0.304, "WK": 0.892, "WI": 0.305,
    "WH": 0.678, "WW": 0.0, "WV": 0.418, "WT": 0.638, "WS": 0.689, "WR": 0.968,
    "WQ": 0.538, "WP": 0.555, "WY": 0.204, "PR": 1.0, "PS": 0.196, "PP": 0.0,
    "PQ": 0.228, "PV": 0.244, "PW": 0.72, "PT": 0.161, "PY": 0.481, "PC": 0.179,
    "PA": 0.22, "PF": 0.515, "PG": 0.376, "PD": 0.852, "PE": 0.831, "PK": 0.875,
    "PH": 0.696, "PI": 0.363, "PN": 0.231, "PL": 0.357, "PM": 0.326, "CK": 0.887,
    "CI": 0.304, "CH": 0.66, "CN": 0.324, "CM": 0.277, "CL": 0.301, "CC": 0.0,
    "CA": 0.114, "CG": 0.32, "CF": 0.437, "CE": 0.838, "CD": 0.847, "CY": 0.457,
    "CS": 0.176, "CR": 1.0, "CQ": 0.341, "CP": 0.157, "CW": 0.639, "CV": 0.167,
    "CT": 0.233, "IY": 0.213, "VA": 0.275, "VC": 0.165, "VD": 0.9, "VE": 0.867,
    "VF": 0.269, "VG": 0.471, "IQ": 0.383, "IP": 0.311, "IS": 0.443, "IR": 1.0,
    "VL": 0.134, "IT": 0.396, "IW": 0.339, "IV": 0.133, "II": 0.0, "IH": 0.652,
    "IK": 0.892, "VS": 0.322, "IM": 0.057, "IL": 0.013, "VV": 0.0, "IN": 0.457,
    "IA": 0.403, "VY": 0.31, "IC": 0.296, "IE": 0.891, "ID": 0.942, "IG": 0.592,
    "IF": 0.134, "HY": 0.821, "HR": 0.697, "HS": 0.865, "HP": 0.777, "HQ": 0.716,
    "HV": 0.831, "HW": 0.981, "HT": 0.834, "HK": 0.566, "HH": 0.0, "HI": 0.848,
    "HN": 0.754, "HL": 0.842, "HM": 0.825, "HC": 0.836, "HA": 0.896, "HF": 0.907,
    "HG": 1.0, "HD": 0.629, "HE": 0.547, "NH": 0.78, "NI": 0.615, "NK": 0.891,
    "NL": 0.603, "NM": 0.588, "NN": 0.0, "NA": 0.424, "NC": 0.425, "ND": 0.838,
    "NE": 0.835, "NF": 0.766, "NG": 0.512, "NY": 0.641, "NP": 0.266, "NQ": 0.175,
    "NR": 1.0, "NS": 0.361, "NT": 0.368, "NV": 0.503, "NW": 0.945, "TY": 0.596,
    "TV": 0.345, "TW": 0.816, "TT": 0.0, "TR": 1.0, "TS": 0.185, "TP": 0.159,
    "TQ": 0.322, "TN": 0.315, "TL": 0.453, "TM": 0.403, "TK": 0.866, "TH": 0.737,
    "TI": 0.455, "TF": 0.604, "TG": 0.312, "TD": 0.83, "TE": 0.812, "TC": 0.261,
    "TA": 0.251, "AA": 0.0, "AC": 0.112, "AE": 0.827, "AD": 0.819, "AG": 0.208,
    "AF": 0.54, "AI": 0.407, "AH": 0.696, "AK": 0.891, "AM": 0.379, "AL": 0.406,
    "AN": 0.318, "AQ": 0.372, "AP": 0.191, "AS": 0.094, "AR": 1.0, "AT": 0.22,
    "AW": 0.739, "AV": 0.273, "AY": 0.552, "VK": 0.889,
}




GRANTHAM_DISTANCE: Dict[str, int] = {
    "AA": 0, "AR": 112, "AN": 111, "AD": 126, "AC": 195, "AQ": 91, "AE": 107,
    "AG": 60, "AH": 86, "AI": 94, "AL": 96, "AK": 106, "AM": 84, "AF": 113,
    "AP": 27, "AS": 99, "AT": 58, "AW": 148, "AY": 112, "AV": 64, "RA": 112,
    "RR": 0, "RN": 86, "RD": 96, "RC": 180, "RQ": 43, "RE": 54, "RG": 125,
    "RH": 29, "RI": 97, "RL": 102, "RK": 26, "RM": 91, "RF": 97, "RP": 103,
    "RS": 110, "RT": 71, "RW": 101, "RY": 77, "RV": 96, "NA": 111, "NR": 86,
    "NN": 0, "ND": 23, "NC": 139, "NQ": 46, "NE": 42, "NG": 80, "NH": 68,
    "NI": 149, "NL": 153, "NK": 94, "NM": 142, "NF": 158, "NP": 91, "NS": 46,
    "NT": 65, "NW": 174, "NY": 143, "NV": 133, "DA": 126, "DR": 96, "DN": 23,
    "DD": 0, "DC": 154, "DQ": 61, "DE": 45, "DG": 94, "DH": 81, "DI": 168,
    "DL": 172, "DK": 101, "DM": 160, "DF": 177, "DP": 108, "DS": 65, "DT": 85,
    "DW": 181, "DY": 160, "DV": 152, "CA": 195, "CR": 180, "CN": 139, "CD": 154,
    "CC": 0, "CQ": 154, "CE": 170, "CG": 159, "CH": 174, "CI": 198, "CL": 198,
    "CK": 202, "CM": 196, "CF": 205, "CP": 169, "CS": 112, "CT": 149, "CW": 215,
    "CY": 194, "CV": 192, "QA": 91, "QR": 43, "QN": 46, "QD": 61, "QC": 154,
    "QQ": 0, "QE": 29, "QG": 87, "QH": 24, "QI": 109, "QL": 113, "QK": 53,
    "QM": 101, "QF": 116, "QP": 76, "QS": 68, "QT": 42, "QW": 130, "QY": 99,
    "QV": 96, "EA": 107, "ER": 54, "EN": 42, "ED": 45, "EC": 170, "EQ": 29,
    "EE": 0, "EG": 98, "EH": 40, "EI": 134, "EL": 138, "EK": 56, "EM": 126,
    "EF": 140, "EP": 93, "ES": 80, "ET": 65, "EW": 152, "EY": 122, "EV": 121,
    "GA": 60, "GR": 125, "GN": 80, "GD": 94, "GC": 159, "GQ": 87, "GE": 98,
    "GG": 0, "GH": 98, "GI": 135, "GL": 138, "GK": 127, "GM": 127, "GF": 153,
    "GP": 42, "GS": 56, "GT": 59, "GW": 184, "GY": 147, "GV": 109, "HA": 86,
    "HR": 29, "HN": 68, "HD": 81, "HC": 174, "HQ": 24, "HE": 40, "HG": 98,
    "HH": 0, "HI": 94, "HL": 99, "HK": 32, "HM": 87, "HF": 100, "HP": 77,
    "HS": 89, "HT": 47, "HW": 115, "HY": 83, "HV": 84, "IA": 94, "IR": 97,
    "IN": 149, "ID": 168, "IC": 198, "IQ": 109, "IE": 134, "IG": 135, "IH": 94,
    "II": 0, "IL": 5, "IK": 102, "IM": 10, "IF": 21, "IP": 95, "IS": 142,
    "IT": 89, "IW": 61, "IY": 33, "IV": 29, "LA": 96, "LR": 102, "LN": 153,
    "LD": 172, "LC": 198, "LQ": 113, "LE": 138, "LG": 138, "LH": 99, "LI": 5,
    "LL": 0, "LK": 107, "LM": 15, "LF": 22, "LP": 98, "LS": 145, "LT": 92,
    "LW": 61, "LY": 36, "LV": 32, "KA": 106, "KR": 26, "KN": 94, "KD": 101,
    "KC": 202, "KQ": 53, "KE": 56, "KG": 127, "KH": 32, "KI": 102, "KL": 107,
    "KK": 0, "KM": 95, "KF": 102, "KP": 103, "KS": 121, "KT": 78, "KW": 110,
    "KY": 85, "KV": 97, "MA": 84, "MR": 91, "MN": 142, "MD": 160, "MC": 196,
    "MQ": 101, "ME": 126, "MG": 127, "MH": 87, "MI": 10, "ML": 15, "MK": 95,
    "MM": 0, "MF": 28, "MP": 87, "MS": 135, "MT": 81, "MW": 67, "MY": 36,
    "MV": 21, "FA": 113, "FR": 97, "FN": 158, "FD": 177, "FC": 205, "FQ": 116,
    "FE": 140, "FG": 153, "FH": 100, "FI": 21, "FL": 22, "FK": 102, "FM": 28,
    "FF": 0, "FP": 114, "FS": 155, "FT": 103, "FW": 40, "FY": 22, "FV": 50,
    "PA": 27, "PR": 103, "PN": 91, "PD": 108, "PC": 169, "PQ": 76, "PE": 93,
    "PG": 42, "PH": 77, "PI": 95, "PL": 98, "PK": 103, "PM": 87, "PF": 114,
    "PP": 0, "PS": 74, "PT": 38, "PW": 147, "PY": 110, "PV": 68, "SA": 99,
    "SR": 110, "SN": 46, "SD": 65, "SC": 112, "SQ": 68, "SE": 80, "SG": 56,
    "SH": 89, "SI": 142, "SL": 145, "SK": 121, "SM": 135, "SF": 155, "SP": 74,
    "SS": 0, "ST": 58, "SW": 177, "SY": 144, "SV": 124, "TA": 58, "TR": 71,
    "TN": 65, "TD": 85, "TC": 149, "TQ": 42, "TE": 65, "TG": 59, "TH": 47,
    "TI": 89, "TL": 92, "TK": 78, "TM": 81, "TF": 103, "TP": 38, "TS": 58,
    "TT": 0, "TW": 128, "TY": 92, "TV": 69, "WA": 148, "WR": 101, "WN": 174,
    "WD": 181, "WC": 215, "WQ": 130, "WE": 152, "WG": 184, "WH": 115, "WI": 61,
    "WL": 61, "WK": 110, "WM": 67, "WF": 40, "WP": 147, "WS": 177, "WT": 128,
    "WW": 0, "WY": 37, "WV": 88, "YA": 112, "YR": 77, "YN": 143, "YD": 160,
    "YC": 194, "YQ": 99, "YE": 122, "YG": 147, "YH": 83, "YI": 33, "YL": 36,
    "YK": 85, "YM": 36, "YF": 22, "YP": 110, "YS": 144, "YT": 92, "YW": 37,
    "YY": 0, "YV": 55, "VA": 64, "VR": 96, "VN": 133, "VD": 152, "VC": 192,
    "VQ": 96, "VE": 121, "VG": 109, "VH": 84, "VI": 29, "VL": 32, "VK": 97,
    "VM": 21, "VF": 50, "VP": 68, "VS": 124, "VT": 69, "VW": 88, "VY": 55,
    "VV": 0,
}


CTD_PROPERTIES: Dict[str, Tuple[str, str, str]] = {
    "hydrophobicity": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "normalized_vdw_volume": ("GASCTPD", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "secondary_structure": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvent_accessibility": ("ALFCGIVW", "RKQEND", "MPSTHY"),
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


def clean_sequence(seq: str) -> str:
    return re.sub(r"\s+", "", str(seq)).upper()


def sanitize_physchem_sequence(seq: str) -> str:
    seq = clean_sequence(seq)
    seq = seq.replace("U", "C")
    bad = sorted(set(seq) - AA20_SET)
    if bad:
        raise ValueError(
            f"CTD/QSO only accept 20 standard amino acids after mapping U->C; found {bad}."
        )
    return seq


def sanitize_esm_sequence(seq: str, tokenizer=None) -> str:
    seq = clean_sequence(seq)
    if tokenizer is None:
        return seq
    vocab = tokenizer.get_vocab()
    supported = set(vocab.keys())
    out = []
    for aa in seq:
        if aa in AA20_SET or aa in supported:
            out.append(aa)
        else:
            out.append("X" if "X" in supported else aa)
    return "".join(out)


def load_sequence_table(
    input_path: Path,
    sheet_name: Optional[str] = None,
    id_col: str = "Target_ID",
    seq_col: str = "Sequence",
) -> pd.DataFrame:
    if input_path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(input_path, sheet_name=sheet_name or 0)
    elif input_path.suffix.lower() in {".csv"}:
        df = pd.read_csv(input_path)
    elif input_path.suffix.lower() in {".tsv", ".txt"}:
        df = pd.read_csv(input_path, sep="\t")
    else:
        raise ValueError(f"Unsupported input file type: {input_path.suffix}")

    missing = [col for col in (id_col, seq_col) if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s): {missing}; available columns: {list(df.columns)}")

    out = df[[id_col, seq_col]].copy()
    out.columns = ["target_id", "sequence_original"]
    out["target_id"] = out["target_id"].astype(str)
    out["sequence_original"] = out["sequence_original"].astype(str)
    out["sequence_clean"] = out["sequence_original"].map(clean_sequence)
    out["sequence_physchem"] = out["sequence_clean"].map(sanitize_physchem_sequence)
    out["length"] = out["sequence_clean"].str.len()
    out["nonstandard_residues"] = out["sequence_clean"].map(
        lambda s: ",".join(f"{aa}:{s.count(aa)}" for aa in sorted(set(s) - AA20_SET)) or ""
    )
    if out["sequence_clean"].eq("").any():
        bad_ids = out.loc[out["sequence_clean"].eq(""), "target_id"].tolist()
        raise ValueError(f"Empty sequence(s) after cleaning: {bad_ids[:10]}")
    if out["target_id"].duplicated().any():
        dup = out.loc[out["target_id"].duplicated(), "target_id"].tolist()
        raise ValueError(f"Duplicate target IDs found: {dup[:10]}")
    return out


def summarize_sequences(df: pd.DataFrame) -> dict:
    lengths = df["length"].to_numpy()
    nonstandard = {}
    for _, row in df.iterrows():
        seq = row["sequence_clean"]
        for idx, aa in enumerate(seq, start=1):
            if aa not in AA20_SET:
                nonstandard.setdefault(aa, []).append({"target_id": row["target_id"], "position": idx})
    return {
        "n_targets": int(len(df)),
        "missing_sequences": int(df["sequence_clean"].eq("").sum()),
        "duplicate_target_ids": int(df["target_id"].duplicated().sum()),
        "duplicate_full_sequences": int(df["sequence_clean"].duplicated().sum()),
        "min_length": int(lengths.min()),
        "max_length": int(lengths.max()),
        "mean_length": float(lengths.mean()),
        "median_length": float(np.median(lengths)),
        "count_length_gt_900": int((lengths > 900).sum()),
        "count_length_gt_1022": int((lengths > 1022).sum()),
        "count_length_gt_1500": int((lengths > 1500).sum()),
        "nonstandard_residues": nonstandard,
    }


def sliding_windows(seq: str, window_size: int = 900, stride: int = 700) -> List[Tuple[int, int, str]]:
    n = len(seq)
    if n <= window_size:
        return [(0, n, seq)]
    windows = []
    start = 0
    while start < n:
        end = min(start + window_size, n)
        windows.append((start, end, seq[start:end]))
        if end == n:
            break
        start += stride
    return windows


def compute_window_count_summary(df: pd.DataFrame, window_size: int, stride: int) -> dict:
    counts = [len(sliding_windows(seq, window_size, stride)) for seq in df["sequence_clean"]]
    values, freqs = np.unique(np.asarray(counts), return_counts=True)
    return {
        "window_size": window_size,
        "stride": stride,
        "total_windows": int(np.sum(counts)),
        "by_windows_per_protein": {str(int(v)): int(f) for v, f in zip(values, freqs)},
    }


def ctd_feature_names() -> List[str]:
    names: List[str] = []
    for prop in CTD_PROPERTIES:
        names.extend([f"CTDC_{prop}_g{i}" for i in (1, 2, 3)])
        names.extend([f"CTDT_{prop}_g12", f"CTDT_{prop}_g13", f"CTDT_{prop}_g23"])
        for group in (1, 2, 3):
            for p in (0, 25, 50, 75, 100):
                names.append(f"CTDD_{prop}_g{group}_{p}")
    return names


def compute_ctd(seq: str) -> np.ndarray:
    seq = sanitize_physchem_sequence(seq)
    length = len(seq)
    values: List[float] = []
    for groups in CTD_PROPERTIES.values():
        aa_to_group = {}
        for i, group in enumerate(groups, start=1):
            for aa in group:
                aa_to_group[aa] = i
        coded = [aa_to_group[aa] for aa in seq]

        for group_id in (1, 2, 3):
            values.append(coded.count(group_id) / length)

        transitions = {(1, 2): 0, (1, 3): 0, (2, 3): 0}
        for a, b in zip(coded[:-1], coded[1:]):
            if a != b:
                transitions[tuple(sorted((a, b)))] += 1
        denom = max(length - 1, 1)
        values.extend(
            [
                transitions[(1, 2)] / denom,
                transitions[(1, 3)] / denom,
                transitions[(2, 3)] / denom,
            ]
        )

        for group_id in (1, 2, 3):
            positions = [i for i, g in enumerate(coded, start=1) if g == group_id]
            if not positions:
                values.extend([0.0] * 5)
                continue
            m = len(positions)
            indices = [0, math.ceil(0.25 * m) - 1, math.ceil(0.50 * m) - 1,
                       math.ceil(0.75 * m) - 1, m - 1]
            values.extend([(positions[idx] / length) * 100.0 for idx in indices])
    return np.asarray(values, dtype=np.float32)


def _distance(pair: str, matrix: Dict[str, float]) -> float:
    if pair in matrix:
        return float(matrix[pair])
    rev = pair[::-1]
    if rev in matrix:
        return float(matrix[rev])
    raise KeyError(f"Missing distance matrix entry for {pair}")


def _sequence_order_coupling(seq: str, lag: int, matrix: Dict[str, float]) -> float:
    return float(sum(_distance(seq[i] + seq[i + lag], matrix) ** 2 for i in range(len(seq) - lag)))


def qso_feature_names(nlag: int = 20) -> List[str]:
    names: List[str] = []
    for prefix in ("QSOSW", "QSOGrantham"):
        names.extend([f"{prefix}_aac_{aa}" for aa in AA20])
        names.extend([f"{prefix}_lag_{lag}" for lag in range(1, nlag + 1)])
    return names


def compute_qso(seq: str, nlag: int = 20, weight: float = 0.1) -> np.ndarray:
    seq = sanitize_physchem_sequence(seq)
    if len(seq) <= nlag:
        raise ValueError(f"Sequence length ({len(seq)}) must be larger than nlag ({nlag}).")
    features: List[float] = []
    aa_comp = {aa: seq.count(aa) / len(seq) for aa in AA20}

    for matrix in (SCHNEIDER_WREDE_DISTANCE, GRANTHAM_DISTANCE):
        tau = [_sequence_order_coupling(seq, lag, matrix) for lag in range(1, nlag + 1)]
        denom = 1.0 + weight * sum(tau)
        features.extend([aa_comp[aa] / denom for aa in AA20])
        features.extend([(weight * t) / denom for t in tau])
    return np.asarray(features, dtype=np.float32)


def compute_descriptor_frame(
    df: pd.DataFrame,
    descriptor_fn,
    feature_names: Sequence[str],
    sequence_col: str = "sequence_physchem",
) -> pd.DataFrame:
    rows = []
    for _, row in df.iterrows():
        rows.append(descriptor_fn(row[sequence_col]))
    out = pd.DataFrame(np.vstack(rows), columns=list(feature_names))
    out.insert(0, "target_id", df["target_id"].to_numpy())
    return out


class ESM2WindowExtractor:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = "cpu",
        window_size: int = 900,
        stride: int = 700,
        last_two_layers_mean: bool = False,
    ) -> None:
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "ESM extraction requires torch and transformers. Install them, or run with --skip-esm."
            ) from exc

        self.torch = torch
        self.model_name = model_name
        self.device = torch.device(device)
        self.window_size = window_size
        self.stride = stride
        self.last_two_layers_mean = last_two_layers_mean
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        hidden_size = getattr(self.model.config, "hidden_size", None)
        if hidden_size != 320 and "esm2_t6_8M_UR50D" in model_name:
            raise ValueError(f"Expected hidden_size=320 for {model_name}, got {hidden_size}")
        self.hidden_size = int(hidden_size or 320)

    def _window_embeddings(self, seq_window: str) -> np.ndarray:
        torch = self.torch
        encoded = self.tokenizer(
            seq_window,
            return_tensors="pt",
            add_special_tokens=True,
            return_special_tokens_mask=True,
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}
        with torch.no_grad():
            outputs = self.model(
                input_ids=encoded["input_ids"],
                attention_mask=encoded.get("attention_mask"),
                output_hidden_states=self.last_two_layers_mean,
            )
            if self.last_two_layers_mean:
                hidden = (outputs.hidden_states[-1] + outputs.hidden_states[-2]) / 2.0
            else:
                hidden = outputs.last_hidden_state

        special_mask = encoded.get("special_tokens_mask")
        if special_mask is not None:
            keep = special_mask[0].eq(0)
            residue_hidden = hidden[0, keep, :]
        else:
            residue_hidden = hidden[0, 1: 1 + len(seq_window), :]

        if residue_hidden.shape[0] != len(seq_window):
            residue_hidden = hidden[0, 1: 1 + len(seq_window), :]
        if residue_hidden.shape[0] != len(seq_window):
            raise RuntimeError(
                f"Tokenizer/model returned {residue_hidden.shape[0]} residue tokens "
                f"for a window of length {len(seq_window)}."
            )
        return residue_hidden.detach().cpu().numpy().astype(np.float32)

    def extract_one(self, seq: str) -> np.ndarray:
        seq = sanitize_esm_sequence(seq, self.tokenizer)
        accumulator = np.zeros((len(seq), self.hidden_size), dtype=np.float32)
        counts = np.zeros((len(seq), 1), dtype=np.float32)
        for start, end, seq_window in sliding_windows(seq, self.window_size, self.stride):
            emb = self._window_embeddings(seq_window)
            accumulator[start:end] += emb
            counts[start:end] += 1.0
        if np.any(counts == 0):
            raise RuntimeError("At least one residue was not covered by sliding windows.")
        residue_embeddings = accumulator / counts
        mean_pool = residue_embeddings.mean(axis=0)
        max_pool = residue_embeddings.max(axis=0)
        return np.concatenate([mean_pool, max_pool], axis=0).astype(np.float32)

    def extract_frame(
        self,
        df: pd.DataFrame,
        cache_dir: Path,
        force: bool = False,
    ) -> pd.DataFrame:
        cache_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for idx, row in df.iterrows():
            target_id = row["target_id"]
            cache_path = cache_dir / f"{target_id}.npy"
            if cache_path.exists() and not force:
                vector = np.load(cache_path)
            else:
                start = time.time()
                vector = self.extract_one(row["sequence_clean"])
                np.save(cache_path, vector)
                print(
                    f"[ESM] {idx + 1}/{len(df)} {target_id} "
                    f"len={row['length']} windows={len(sliding_windows(row['sequence_clean'], self.window_size, self.stride))} "
                    f"time={time.time() - start:.1f}s",
                    flush=True,
                )
            rows.append(vector)
        matrix = np.vstack(rows).astype(np.float32)
        feature_names = [f"esm_mean_{i}" for i in range(self.hidden_size)] + [
            f"esm_max_{i}" for i in range(self.hidden_size)
        ]
        out = pd.DataFrame(matrix, columns=feature_names)
        out.insert(0, "target_id", df["target_id"].to_numpy())
        return out


@dataclass
class NumpyStandardScaler:
    mean_: Optional[np.ndarray] = None
    scale_: Optional[np.ndarray] = None
    eps: float = 1e-12

    def fit(self, x: np.ndarray) -> "NumpyStandardScaler":
        self.mean_ = np.asarray(x, dtype=np.float64).mean(axis=0)
        scale = np.asarray(x, dtype=np.float64).std(axis=0, ddof=0)
        scale[scale < self.eps] = 1.0
        self.scale_ = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler is not fitted.")
        return ((np.asarray(x, dtype=np.float64) - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def to_dict(self) -> dict:
        return {
            "mean": None if self.mean_ is None else self.mean_.tolist(),
            "scale": None if self.scale_ is None else self.scale_.tolist(),
            "eps": self.eps,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "NumpyStandardScaler":
        scaler = cls(eps=float(payload.get("eps", 1e-12)))
        scaler.mean_ = np.asarray(payload["mean"], dtype=np.float64)
        scaler.scale_ = np.asarray(payload["scale"], dtype=np.float64)
        return scaler


@dataclass
class QSOSelectorScaler:
    zero_var_tol: float = 0.0
    near_zero_var_threshold: float = 1e-18
    corr_threshold: float = 0.95
    feature_names_: Optional[List[str]] = None
    keep_indices_: Optional[np.ndarray] = None
    kept_feature_names_: Optional[List[str]] = None
    dropped_features_: Optional[dict] = None
    scaler_: Optional[NumpyStandardScaler] = None

    def fit(self, x_train: np.ndarray, feature_names: Sequence[str]) -> "QSOSelectorScaler":
        x_train = np.asarray(x_train, dtype=np.float64)
        self.feature_names_ = list(feature_names)
        variances = x_train.var(axis=0)

        keep = variances > self.zero_var_tol
        dropped_zero = [self.feature_names_[i] for i, flag in enumerate(keep) if not flag]

        keep &= variances >= self.near_zero_var_threshold
        dropped_near_zero = [
            self.feature_names_[i]
            for i, var in enumerate(variances)
            if var > self.zero_var_tol and var < self.near_zero_var_threshold
        ]

        candidate_indices = np.flatnonzero(keep)
        dropped_corr: List[str] = []
        if len(candidate_indices) > 1:
            x_candidate = x_train[:, candidate_indices]
            x_std = (x_candidate - x_candidate.mean(axis=0)) / np.where(
                x_candidate.std(axis=0) < 1e-12, 1.0, x_candidate.std(axis=0)
            )
            corr = np.corrcoef(x_std, rowvar=False)
            corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
            keep_candidate = np.ones(len(candidate_indices), dtype=bool)
            for i in range(len(candidate_indices)):
                if not keep_candidate[i]:
                    continue
                high_corr = np.flatnonzero(np.abs(corr[i, i + 1:]) > self.corr_threshold) + i + 1
                for j in high_corr:
                    if keep_candidate[j]:
                        keep_candidate[j] = False
                        dropped_corr.append(self.feature_names_[candidate_indices[j]])
            candidate_indices = candidate_indices[keep_candidate]
        if len(candidate_indices) == 0:
            raise ValueError(
                "All QSO features were removed. Lower near_zero_var_threshold or check the train fold."
            )

        self.keep_indices_ = candidate_indices.astype(int)
        self.kept_feature_names_ = [self.feature_names_[i] for i in self.keep_indices_]
        self.dropped_features_ = {
            "zero_variance": dropped_zero,
            "near_zero_variance": dropped_near_zero,
            "high_correlation": dropped_corr,
        }
        self.scaler_ = NumpyStandardScaler().fit(x_train[:, self.keep_indices_])
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.keep_indices_ is None or self.scaler_ is None:
            raise RuntimeError("QSOSelectorScaler is not fitted.")
        return self.scaler_.transform(np.asarray(x)[:, self.keep_indices_])

    def fit_transform(self, x_train: np.ndarray, feature_names: Sequence[str]) -> np.ndarray:
        return self.fit(x_train, feature_names).transform(x_train)

    def to_dict(self) -> dict:
        return {
            "zero_var_tol": self.zero_var_tol,
            "near_zero_var_threshold": self.near_zero_var_threshold,
            "corr_threshold": self.corr_threshold,
            "feature_names": self.feature_names_,
            "keep_indices": None if self.keep_indices_ is None else self.keep_indices_.tolist(),
            "kept_feature_names": self.kept_feature_names_,
            "dropped_features": self.dropped_features_,
            "scaler": None if self.scaler_ is None else self.scaler_.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "QSOSelectorScaler":
        obj = cls(
            zero_var_tol=float(payload["zero_var_tol"]),
            near_zero_var_threshold=float(payload["near_zero_var_threshold"]),
            corr_threshold=float(payload["corr_threshold"]),
        )
        obj.feature_names_ = list(payload["feature_names"])
        obj.keep_indices_ = np.asarray(payload["keep_indices"], dtype=int)
        obj.kept_feature_names_ = list(payload["kept_feature_names"])
        obj.dropped_features_ = dict(payload["dropped_features"])
        obj.scaler_ = NumpyStandardScaler.from_dict(payload["scaler"])
        return obj


@dataclass
class FoldPhysChemPreprocessor:
    ctd_feature_names: List[str]
    qso_feature_names: List[str]
    ctd_scaler: Optional[NumpyStandardScaler] = None
    qso_selector_scaler: Optional[QSOSelectorScaler] = None

    def fit(
        self,
        ctd: np.ndarray,
        qso: np.ndarray,
        train_mask: np.ndarray,
        qso_zero_var_tol: float = 0.0,
        qso_near_zero_var_threshold: float = 1e-18,
        qso_corr_threshold: float = 0.95,
    ) -> "FoldPhysChemPreprocessor":
        self.ctd_scaler = NumpyStandardScaler().fit(ctd[train_mask])
        self.qso_selector_scaler = QSOSelectorScaler(
            zero_var_tol=qso_zero_var_tol,
            near_zero_var_threshold=qso_near_zero_var_threshold,
            corr_threshold=qso_corr_threshold,
        ).fit(qso[train_mask], self.qso_feature_names)
        return self

    def transform(self, ctd: np.ndarray, qso: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.ctd_scaler is None or self.qso_selector_scaler is None:
            raise RuntimeError("FoldPhysChemPreprocessor is not fitted.")
        return self.ctd_scaler.transform(ctd), self.qso_selector_scaler.transform(qso)

    def to_dict(self) -> dict:
        return {
            "ctd_feature_names": self.ctd_feature_names,
            "qso_feature_names": self.qso_feature_names,
            "ctd_scaler": None if self.ctd_scaler is None else self.ctd_scaler.to_dict(),
            "qso_selector_scaler": None
            if self.qso_selector_scaler is None
            else self.qso_selector_scaler.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "FoldPhysChemPreprocessor":
        obj = cls(
            ctd_feature_names=list(payload["ctd_feature_names"]),
            qso_feature_names=list(payload["qso_feature_names"]),
        )
        obj.ctd_scaler = NumpyStandardScaler.from_dict(payload["ctd_scaler"])
        obj.qso_selector_scaler = QSOSelectorScaler.from_dict(payload["qso_selector_scaler"])
        return obj


def _load_feature_matrix(csv_path: Path) -> Tuple[List[str], List[str], np.ndarray]:
    df = pd.read_csv(csv_path)
    ids = df["target_id"].astype(str).tolist()
    feature_names = [c for c in df.columns if c != "target_id"]
    matrix = df[feature_names].to_numpy(dtype=np.float32)
    return ids, feature_names, matrix


def fit_fold_preprocess(
    raw_dir: Path,
    train_id_file: Path,
    output_dir: Path,
    qso_zero_var_tol: float = 0.0,
    qso_near_zero_var_threshold: float = 1e-18,
    qso_corr_threshold: float = 0.95,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ctd_ids, ctd_names, ctd = _load_feature_matrix(raw_dir / "ctd_features.csv")
    qso_ids, qso_names, qso = _load_feature_matrix(raw_dir / "qso_features_raw.csv")
    if ctd_ids != qso_ids:
        raise ValueError("CTD and QSO feature files have different target ID order.")
    train_ids = set(read_id_file(train_id_file))
    train_mask = np.asarray([target_id in train_ids for target_id in ctd_ids], dtype=bool)
    if not np.any(train_mask):
        raise ValueError("No train IDs matched target_id values.")

    preprocessor = FoldPhysChemPreprocessor(ctd_names, qso_names).fit(
        ctd,
        qso,
        train_mask,
        qso_zero_var_tol=qso_zero_var_tol,
        qso_near_zero_var_threshold=qso_near_zero_var_threshold,
        qso_corr_threshold=qso_corr_threshold,
    )
    ctd_scaled, qso_scaled = preprocessor.transform(ctd, qso)

    np.save(output_dir / "ctd_scaled.npy", ctd_scaled)
    np.save(output_dir / "qso_selected_scaled.npy", qso_scaled)
    pd.DataFrame({"target_id": ctd_ids, "is_train": train_mask.astype(int)}).to_csv(
        output_dir / "target_id_order.csv", index=False
    )
    write_json(output_dir / "physchem_preprocessor.json", preprocessor.to_dict())
    write_json(
        output_dir / "preprocess_summary.json",
        {
            "n_targets": len(ctd_ids),
            "n_train": int(train_mask.sum()),
            "ctd_dim": int(ctd_scaled.shape[1]),
            "qso_raw_dim": int(qso.shape[1]),
            "qso_selected_dim": int(qso_scaled.shape[1]),
            "qso_dropped": preprocessor.qso_selector_scaler.dropped_features_,
        },
    )
    print(f"Saved fold preprocessing outputs to: {output_dir}")


def extract_raw(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = load_sequence_table(input_path, args.sheet, args.id_col, args.seq_col)
    summary = summarize_sequences(df)
    window_summary = compute_window_count_summary(df, args.window_size, args.stride)
    df.to_csv(output_dir / "target_sequences_cleaned.csv", index=False)
    write_json(output_dir / "sequence_summary.json", {**summary, "esm_windows": window_summary})

    ctd = compute_descriptor_frame(df, compute_ctd, ctd_feature_names())
    ctd.to_csv(output_dir / "ctd_features.csv", index=False)

    qso = compute_descriptor_frame(
        df,
        lambda s: compute_qso(s, nlag=args.nlag, weight=args.qso_weight),
        qso_feature_names(args.nlag),
    )
    qso.to_csv(output_dir / "qso_features_raw.csv", index=False)

    manifest = {
        "input": str(input_path),
        "output_dir": str(output_dir),
        "id_col": args.id_col,
        "seq_col": args.seq_col,
        "ctd_dim": len(ctd.columns) - 1,
        "qso_dim": len(qso.columns) - 1,
        "qso_nlag": args.nlag,
        "qso_weight": args.qso_weight,
        "esm_included": bool(args.include_esm and not args.skip_esm),
        "sequence_summary": summary,
        "window_summary": window_summary,
    }

    if args.include_esm and not args.skip_esm:
        extractor = ESM2WindowExtractor(
            model_name=args.esm_model,
            device=args.device,
            window_size=args.window_size,
            stride=args.stride,
            last_two_layers_mean=args.last_two_layers_mean,
        )
        esm = extractor.extract_frame(df, output_dir / "esm_cache", force=args.force_esm)
        esm.to_csv(output_dir / "esm_features_mean_max.csv", index=False)
        np.save(output_dir / "esm_features_mean_max.npy", esm.drop(columns=["target_id"]).to_numpy(np.float32))
        manifest["esm_model"] = args.esm_model
        manifest["esm_dim"] = len(esm.columns) - 1
        manifest["esm_last_two_layers_mean"] = bool(args.last_two_layers_mean)

    np.savez_compressed(
        output_dir / "raw_physchem_features.npz",
        target_id=df["target_id"].astype(str).to_numpy(),
        ctd=ctd.drop(columns=["target_id"]).to_numpy(np.float32),
        qso=qso.drop(columns=["target_id"]).to_numpy(np.float32),
        ctd_feature_names=np.asarray(ctd_feature_names(), dtype=object),
        qso_feature_names=np.asarray(qso_feature_names(args.nlag), dtype=object),
    )
    write_json(output_dir / "raw_feature_manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Target protein feature extraction.")
    sub = parser.add_subparsers(dest="command", required=True)

    raw = sub.add_parser("extract-raw", help="Extract cleaned sequences, CTD, QSO, and optional ESM features.")
    raw.add_argument("--input", required=True, help="Input xlsx/csv/tsv file.")
    raw.add_argument("--output-dir", required=True, help="Output cache directory.")
    raw.add_argument("--sheet", default=None, help="Excel sheet name. Default: first sheet.")
    raw.add_argument("--id-col", default="Target_ID", help="Target ID column name.")
    raw.add_argument("--seq-col", default="Sequence", help="Protein sequence column name.")
    raw.add_argument("--nlag", type=int, default=20, help="QSO max lag.")
    raw.add_argument("--qso-weight", type=float, default=0.1, help="QSO weight.")
    raw.add_argument("--window-size", type=int, default=900, help="ESM sliding window length.")
    raw.add_argument("--stride", type=int, default=700, help="ESM sliding window stride.")
    raw.add_argument("--include-esm", action="store_true", help="Extract ESM features.")
    raw.add_argument("--skip-esm", action="store_true", help="Skip ESM even if --include-esm is present.")
    raw.add_argument("--esm-model", default=DEFAULT_MODEL_NAME, help="Hugging Face ESM-2 model name.")
    raw.add_argument("--device", default="cpu", help="torch device, default cpu.")
    raw.add_argument("--force-esm", action="store_true", help="Recompute cached ESM vectors.")
    raw.add_argument(
        "--last-two-layers-mean",
        action="store_true",
        help="Use the mean of the last two hidden layers for ablation.",
    )
    raw.set_defaults(func=extract_raw)

    prep = sub.add_parser("fit-fold-preprocess", help="Fit CTD scaler and QSO selector/scaler on one train fold.")
    prep.add_argument("--raw-dir", required=True, help="Directory from extract-raw.")
    prep.add_argument("--train-id-file", required=True, help="One training target_id per line.")
    prep.add_argument("--output-dir", required=True, help="Fold-specific output directory.")
    prep.add_argument("--qso-zero-var-tol", type=float, default=0.0, help="QSO zero-variance tolerance.")
    prep.add_argument(
        "--qso-near-zero-var-threshold",
        type=float,
        default=1e-18,
        help="QSO near-zero variance threshold. Conservative default avoids scale-based over-filtering.",
    )
    prep.add_argument("--qso-corr-threshold", type=float, default=0.95, help="QSO absolute correlation cutoff.")
    prep.set_defaults(func=lambda args: fit_fold_preprocess(
        Path(args.raw_dir),
        Path(args.train_id_file),
        Path(args.output_dir),
        qso_zero_var_tol=args.qso_zero_var_tol,
        qso_near_zero_var_threshold=args.qso_near_zero_var_threshold,
        qso_corr_threshold=args.qso_corr_threshold,
    ))
    return parser


def default_direct_run_argv() -> List[str]:
    
    project_dir = Path(__file__).resolve().parent
    input_path = project_dir / "Data" / "target_sequence.xlsx"
    output_dir = project_dir / "target_feature_cache"
    if not input_path.exists():
        raise FileNotFoundError(f"Default target sequence file not found: {input_path}")

    return [
        "extract-raw",
        "--input", str(input_path),
        "--output-dir", str(output_dir),
        "--include-esm",
        "--device", "cpu",
    ]


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if not effective_argv:
        effective_argv = default_direct_run_argv()
        print(
            "[Direct run] No command-line arguments supplied; running full target "
            "feature extraction with:\n  " + " ".join(effective_argv),
            flush=True,
        )
    args = parser.parse_args(effective_argv)
    args.func(args)


try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None


if nn is not None:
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


    class ESMProjector(nn.Module):
        def __init__(self, input_dim: int = 640, dropout: float = 0.15) -> None:
            super().__init__()
            if input_dim <= 0:
                raise ValueError("ESM input_dim must be positive.")
            self.input_dim = int(input_dim)
            self.norm = nn.LayerNorm(self.input_dim)
            self.fc1 = nn.Linear(self.input_dim, 192)
            self.act = nn.GELU()
            self.drop = nn.Dropout(dropout)
            self.fc2 = nn.Linear(192, 96)

        def forward(self, x_esm_640):
            z = self.norm(x_esm_640)
            z = self.drop(self.act(self.fc1(z)))
            return self.fc2(z)


    class CTDProjector(nn.Module):
        def __init__(self, input_dim: int = 147, dropout: float = 0.10) -> None:
            super().__init__()
            if input_dim <= 0:
                raise ValueError("CTD input_dim must be positive.")
            self.net = MLP([int(input_dim), 96, 48], dropout=dropout)

        def forward(self, x_ctd_scaled):
            return self.net(x_ctd_scaled)


    class QSOProjector(nn.Module):
        def __init__(self, qso_dim: int, dropout: float = 0.10) -> None:
            super().__init__()
            self.net = MLP([qso_dim, 64, 48], dropout=dropout)

        def forward(self, x_qso_selected_scaled):
            return self.net(x_qso_selected_scaled)


    class PhysChemFusion(nn.Module):
        def __init__(self, dropout: float = 0.10) -> None:
            super().__init__()
            self.mlp = nn.Sequential(
                nn.LayerNorm(96),
                nn.Linear(96, 96),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(96, 96),
            )
            self.norm = nn.LayerNorm(96)

        def forward(self, z_ctd_48, z_qso_48):
            x = torch.cat([z_ctd_48, z_qso_48], dim=-1)
            return self.norm(x + self.mlp(x))


    class GatedProteinFusion(nn.Module):
        def __init__(self, modality_dropout: float = 0.10) -> None:
            super().__init__()
            self.modality_dropout = modality_dropout
            self.gate = nn.Sequential(
                nn.Linear(192, 32),
                nn.GELU(),
                nn.Linear(32, 96),
                nn.Sigmoid(),
            )
            self.norm = nn.LayerNorm(96)

        def _apply_modality_dropout(self, z_esm, z_phy):
            if not self.training or self.modality_dropout <= 0:
                return z_esm, z_phy
            batch = z_esm.shape[0]
            rnd = torch.rand(batch, device=z_esm.device)
            esm_zero = (rnd < self.modality_dropout).view(batch, 1)
            phy_zero = ((rnd >= self.modality_dropout) & (rnd < 2 * self.modality_dropout)).view(batch, 1)
            return z_esm.masked_fill(esm_zero, 0.0), z_phy.masked_fill(phy_zero, 0.0)

        def forward(self, z_esm_96, z_phy_96):
            z_esm_96, z_phy_96 = self._apply_modality_dropout(z_esm_96, z_phy_96)
            gate = self.gate(torch.cat([z_esm_96, z_phy_96], dim=-1))
            return self.norm(gate * z_esm_96 + (1.0 - gate) * z_phy_96)


    class TargetProteinFeatureModel(nn.Module):
        def __init__(self, qso_dim: int, esm_dim: int = 640, ctd_dim: int = 147) -> None:
            super().__init__()
            self.esm_projector = ESMProjector(input_dim=esm_dim, dropout=0.15)
            self.ctd_projector = CTDProjector(input_dim=ctd_dim, dropout=0.10)
            self.qso_projector = QSOProjector(qso_dim=qso_dim, dropout=0.10)
            self.physchem_fusion = PhysChemFusion(dropout=0.10)
            self.gated_fusion = GatedProteinFusion(modality_dropout=0.10)

        def forward(self, x_esm_640, x_ctd_scaled_147, x_qso_selected_scaled):
            z_esm = self.esm_projector(x_esm_640)
            z_ctd = self.ctd_projector(x_ctd_scaled_147)
            z_qso = self.qso_projector(x_qso_selected_scaled)
            z_phy = self.physchem_fusion(z_ctd, z_qso)
            return self.gated_fusion(z_esm, z_phy)


if __name__ == "__main__":
    main()
