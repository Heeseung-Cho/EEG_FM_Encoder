from typing import Callable, Dict, Optional

from .adaptations import AdaptationConfig, prepare_fm_for_finetuning
from .catalog import FM_ENCODER_SPECS
from .encoders import (
    BIOTFMEncoder,
    CBraModFMEncoder,
    CSBrainFMEncoder,
    LaBraMFMEncoder,
    LUNAFMEncoder,
    REVEFMEncoder,
)
from .paths import resolve_resource_paths


FM_ENCODER_REGISTRY: Dict[str, Callable[..., object]] = {
    "biot": BIOTFMEncoder,
    "cbramod": CBraModFMEncoder,
    "csbrain": CSBrainFMEncoder,
    "labram": LaBraMFMEncoder,
    "luna": LUNAFMEncoder,
    "reve": REVEFMEncoder,
}

BACKBONE_REGISTRY = FM_ENCODER_REGISTRY


def list_fm_encoders() -> tuple[str, ...]:
    return tuple(sorted(FM_ENCODER_SPECS))


def build_fm_encoder(
    fm_name: str,
    *,
    in_channels: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    strict_repro: bool = False,
    repo_root: Optional[str] = None,
    weights_root: Optional[str] = None,
    pretrained_root: Optional[str] = None,
):
    key = fm_name.lower()
    builder = FM_ENCODER_REGISTRY.get(key)
    if builder is None:
        supported = ", ".join(list_fm_encoders())
        raise ValueError(f"Unsupported fm_name '{fm_name}'. Supported FM encoders: {supported}.")

    resource_paths = resolve_resource_paths(
        repo_root=repo_root,
        weights_root=weights_root,
        pretrained_root=pretrained_root,
    )
    kwargs = {
        "in_channels": in_channels,
        "resource_paths": resource_paths,
        "pretrained": pretrained,
    }
    if key in {"biot", "reve"}:
        kwargs["freeze_backbone"] = freeze_backbone
    if key == "labram":
        kwargs["strict_repro"] = strict_repro
    return builder(**kwargs)


def build_fm_backbone(
    fm_name: str,
    *,
    in_channels: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    strict_repro: bool = False,
    repo_root: Optional[str] = None,
    weights_root: Optional[str] = None,
    pretrained_root: Optional[str] = None,
    adaptation_config: Optional[AdaptationConfig | dict] = None,
):
    encoder = build_fm_encoder(
        fm_name,
        in_channels=in_channels,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        strict_repro=strict_repro,
        repo_root=repo_root,
        weights_root=weights_root,
        pretrained_root=pretrained_root,
    )
    if adaptation_config is None:
        return encoder
    return prepare_fm_for_finetuning(encoder, fm_name.lower(), adaptation_config)


list_fm_backbones = list_fm_encoders
