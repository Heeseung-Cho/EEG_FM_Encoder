import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class FmResourcePaths:
    repo_root: Path
    modules_root: Path
    csbrain_root: Path
    biofoundation_root: Path
    weights_root: Path
    pretrained_root: Path
    cbramod_ckpt_path: Path
    labram_ckpt_path: Path
    biot_ckpt_path: Path
    csbrain_ckpt_path: Path
    luna_ckpt_path: Path


LUNA_HF_REPO = "PulpBio/LUNA"
LUNA_HF_FILENAME = "Base/LUNA_base.safetensors"


def _resolve_path(path_value: Optional[os.PathLike | str]) -> Optional[Path]:
    if path_value is None:
        return None
    return Path(path_value).expanduser().resolve()


def resolve_resource_paths(
    *,
    repo_root: Optional[os.PathLike | str] = None,
    weights_root: Optional[os.PathLike | str] = None,
    pretrained_root: Optional[os.PathLike | str] = None,
) -> FmResourcePaths:
    resolved_repo_root = _resolve_path(repo_root or os.environ.get("EEG_FM_REPO_ROOT"))
    if resolved_repo_root is None:
        raise ValueError(
            "FM resource root is not configured. Pass repo_root=... to build_fm_encoder(...) "
            "or set EEG_FM_REPO_ROOT."
        )

    resolved_weights_root = _resolve_path(weights_root or os.environ.get("EEG_FM_WEIGHTS_ROOT"))
    if resolved_weights_root is None:
        resolved_weights_root = (resolved_repo_root / "weights").resolve()

    resolved_pretrained_root = _resolve_path(pretrained_root or os.environ.get("EEG_FM_PRETRAINED_ROOT"))
    if resolved_pretrained_root is None:
        resolved_pretrained_root = (resolved_weights_root / "pretrained").resolve()

    return FmResourcePaths(
        repo_root=resolved_repo_root,
        modules_root=(resolved_repo_root / "Modules").resolve(),
        csbrain_root=(resolved_repo_root / "CSBrain").resolve(),
        biofoundation_root=(resolved_repo_root / "BioFoundation").resolve(),
        weights_root=resolved_weights_root,
        pretrained_root=resolved_pretrained_root,
        cbramod_ckpt_path=(resolved_pretrained_root / "cbramod" / "pretrained_weights.pth").resolve(),
        labram_ckpt_path=(resolved_pretrained_root / "labram" / "labram-base.pth").resolve(),
        biot_ckpt_path=(resolved_pretrained_root / "biot" / "EEG-PREST-16-channels.ckpt").resolve(),
        csbrain_ckpt_path=(resolved_pretrained_root / "csbrain" / "CSBrain.pth").resolve(),
        luna_ckpt_path=(resolved_pretrained_root / "luna" / "LUNA_base.safetensors").resolve(),
    )
