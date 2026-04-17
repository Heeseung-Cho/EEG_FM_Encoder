import os
import sys
from pathlib import Path
from typing import List, Literal

import mne
import numpy as np
import torch

from ..paths import FmResourcePaths


FMOutputMode = Literal["pooled", "tokens"]


def require_dir(path: Path, description: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{description} not found. Expected: {path}")
    return path


def require_file(path: Path, description: str, pretrained_root: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(
            f"{description} not found. Expected: {path}. "
            f"Place the pretrained file under {pretrained_root}."
        )
    return path


CAUEEG_SIGNAL_HEADER = [
    "Fp1-AVG", "F3-AVG", "C3-AVG", "P3-AVG", "O1-AVG",
    "Fp2-AVG", "F4-AVG", "C4-AVG", "P4-AVG", "O2-AVG",
    "F7-AVG", "T3-AVG", "T5-AVG", "F8-AVG", "T4-AVG", "T6-AVG",
    "FZ-AVG", "CZ-AVG", "PZ-AVG", "EKG", "Photic",
]
CAUEEG_ACTIVE_CHANNELS = [ch for ch in CAUEEG_SIGNAL_HEADER if ch != "Photic"]
CAUEEG_REVE_CHANNELS = [
    "Fp1", "F3", "C3", "P3", "O1",
    "Fp2", "F4", "C4", "P4", "O2",
    "F7", "T3", "T5", "F8", "T4", "T6",
    "Fz", "Cz", "Pz", "A1",
]
CAUEEG_CSBRAIN_REGIONS = [
    0, 0, 1, 2, 3,
    0, 0, 1, 2, 3,
    0, 4, 4, 0, 4, 4,
    0, 1, 2,
]
CAUEEG_CSBRAIN_SORTED_INDICES = [
    0, 1, 5, 6, 10, 13, 16,
    2, 7, 17,
    3, 8, 18,
    4, 9,
    11, 12, 14, 15,
]


def ensure_repo_root_on_path(paths: FmResourcePaths) -> None:
    repo_root = str(paths.repo_root)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def load_cbramod_class(paths: FmResourcePaths):
    require_dir(paths.modules_root / "CBraMod", "CBraMod module")
    ensure_repo_root_on_path(paths)
    from Modules.CBraMod.cbramod import CBraMod

    return CBraMod


def load_labram_modules(paths: FmResourcePaths):
    require_dir(paths.modules_root / "LaBraM", "LaBraM module")
    ensure_repo_root_on_path(paths)
    import Modules.LaBraM.modeling_finetune  # noqa: F401


def _load_external_module_with_clean_models_path(module_root: Path, repo_root: Path, import_stmt: str, symbol: str):
    cwd = Path(os.getcwd()).resolve()
    saved_path = sys.path.copy()
    filtered_path = []
    for entry in sys.path:
        if entry in ("", "."):
            continue
        try:
            resolved = Path(entry).resolve()
        except Exception:
            filtered_path.append(entry)
            continue
        if resolved in (cwd, repo_root):
            continue
        filtered_path.append(entry)
    sys.path = [str(module_root)] + filtered_path

    saved_models = sys.modules.pop("models", None)
    saved_children = {key: value for key, value in sys.modules.items() if key.startswith("models.")}
    for key in list(saved_children):
        sys.modules.pop(key, None)

    namespace = {}
    try:
        exec(import_stmt, namespace)
    finally:
        sys.path = saved_path
        if saved_models is not None:
            sys.modules["models"] = saved_models
        for key, value in saved_children.items():
            sys.modules[key] = value
    return namespace[symbol]


def load_csbrain_class(paths: FmResourcePaths):
    require_dir(paths.csbrain_root, "CSBrain module")
    return _load_external_module_with_clean_models_path(
        paths.csbrain_root,
        paths.repo_root,
        "from models.CSBrain import CSBrain",
        "CSBrain",
    )


def load_luna_class(paths: FmResourcePaths):
    require_dir(paths.biofoundation_root, "BioFoundation repository")
    return _load_external_module_with_clean_models_path(
        paths.biofoundation_root,
        paths.repo_root,
        "from models.LUNA import LUNA",
        "LUNA",
    )


def load_biot_modules(paths: FmResourcePaths):
    require_dir(paths.modules_root / "BIOT", "BIOT module")
    require_dir(paths.modules_root / "Network", "Network utility module")
    ensure_repo_root_on_path(paths)
    from Modules.BIOT.biot import BIOTEncoder as BIOTCore
    from Modules.Network.utils import Conv1dWithConstraint

    return BIOTCore, Conv1dWithConstraint


def normalize_caueeg_name(name: str) -> str:
    base = name.replace("EEG_", "")
    if base.endswith("-AVG"):
        base = base[:-4]
    upper = base.upper()
    mapping = {
        "FP1": "Fp1", "FP2": "Fp2", "F3": "F3", "F4": "F4", "F7": "F7", "F8": "F8",
        "C3": "C3", "C4": "C4", "P3": "P3", "P4": "P4", "O1": "O1", "O2": "O2",
        "T3": "T3", "T4": "T4", "T5": "T5", "T6": "T6", "FZ": "Fz", "CZ": "Cz",
        "PZ": "Pz", "EKG": "EKG", "A1": "A1", "A2": "A2",
    }
    return mapping.get(upper, base)


def caueeg_channel_names(in_channels: int) -> List[str]:
    if in_channels == len(CAUEEG_ACTIVE_CHANNELS):
        return CAUEEG_ACTIVE_CHANNELS
    if in_channels == len(CAUEEG_ACTIVE_CHANNELS) - 1:
        return [ch for ch in CAUEEG_ACTIVE_CHANNELS if ch != "EKG"]
    return CAUEEG_ACTIVE_CHANNELS[:in_channels]


def caueeg_reve_channel_names(in_channels: int) -> List[str]:
    if in_channels == len(CAUEEG_REVE_CHANNELS):
        return CAUEEG_REVE_CHANNELS
    if in_channels == len(CAUEEG_REVE_CHANNELS) - 1:
        return [ch for ch in CAUEEG_REVE_CHANNELS if ch != "A1"]
    return CAUEEG_REVE_CHANNELS[:in_channels]


def build_channel_locations(channel_names: List[str], device: torch.device) -> torch.Tensor:
    normalized = [normalize_caueeg_name(ch) for ch in channel_names]
    known = sorted({ch for ch in normalized if ch != "EKG"})
    info = mne.create_info(ch_names=known, sfreq=256, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), match_case=False)
    ch_pos = info.get_montage().get_positions()["ch_pos"]
    locs = []
    for ch in normalized:
        if ch == "EKG":
            locs.append(np.zeros(3, dtype=np.float32))
        else:
            locs.append(np.asarray(ch_pos[ch], dtype=np.float32))
    return torch.tensor(np.stack(locs), dtype=torch.float32, device=device)


def normalize_token_tensor(tokens: torch.Tensor) -> torch.Tensor:
    if tokens.ndim < 3:
        raise ValueError(f"Expected token tensor with at least 3 dimensions, got shape {tuple(tokens.shape)}.")
    if tokens.ndim == 3:
        return tokens
    return tokens.flatten(1, -2)


def select_backbone_output(
    pooled: torch.Tensor,
    tokens: torch.Tensor,
    output: FMOutputMode = "pooled",
) -> torch.Tensor:
    if output == "pooled":
        return pooled
    if output == "tokens":
        return normalize_token_tensor(tokens)
    raise ValueError(f"Unsupported output mode '{output}'. Supported modes: pooled, tokens.")
