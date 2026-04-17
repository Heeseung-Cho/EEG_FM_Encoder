from dataclasses import dataclass


@dataclass(frozen=True)
class FMEncoderSpec:
    name: str
    module_source: str
    module_location: str
    pretrained_source: str
    pretrained_location: str
    notes: str


FM_ENCODER_SPECS: dict[str, FMEncoderSpec] = {
    "biot": FMEncoderSpec(
        name="biot",
        module_source="vendored",
        module_location="Modules/BIOT and Modules/Network under EEG_FM_REPO_ROOT",
        pretrained_source="local-file",
        pretrained_location="weights/pretrained/biot/EEG-PREST-16-channels.ckpt",
        notes="Requires repo-local BIOT code plus a local checkpoint file.",
    ),
    "cbramod": FMEncoderSpec(
        name="cbramod",
        module_source="vendored",
        module_location="Modules/CBraMod under EEG_FM_REPO_ROOT",
        pretrained_source="local-file",
        pretrained_location="weights/pretrained/cbramod/pretrained_weights.pth",
        notes="Loads module code from the shared Modules tree and expects a local checkpoint.",
    ),
    "csbrain": FMEncoderSpec(
        name="csbrain",
        module_source="vendored",
        module_location="CSBrain under EEG_FM_REPO_ROOT",
        pretrained_source="local-file",
        pretrained_location="weights/pretrained/csbrain/CSBrain.pth",
        notes="Requires the external CSBrain repository tree plus a local checkpoint file.",
    ),
    "labram": FMEncoderSpec(
        name="labram",
        module_source="vendored",
        module_location="Modules/LaBraM under EEG_FM_REPO_ROOT",
        pretrained_source="local-file",
        pretrained_location="weights/pretrained/labram/labram-base.pth",
        notes="Imports LaBraM through the shared Modules tree and uses a local pretrained checkpoint.",
    ),
    "luna": FMEncoderSpec(
        name="luna",
        module_source="git-clone",
        module_location="BioFoundation under EEG_FM_REPO_ROOT",
        pretrained_source="huggingface-or-local-file",
        pretrained_location="weights/pretrained/luna/LUNA_base.safetensors",
        notes="BioFoundation code must exist at EEG_FM_REPO_ROOT/BioFoundation. If the checkpoint file is missing, it is downloaded from Hugging Face on first load.",
    ),
    "reve": FMEncoderSpec(
        name="reve",
        module_source="huggingface",
        module_location="Loaded with transformers.AutoModel at runtime",
        pretrained_source="huggingface",
        pretrained_location="brain-bzh/reve-base and brain-bzh/reve-positions",
        notes="Both FM encoder weights and position bank are downloaded from Hugging Face and cached by transformers.",
    ),
}


def get_fm_encoder_spec(name: str) -> FMEncoderSpec:
    key = name.lower()
    try:
        return FM_ENCODER_SPECS[key]
    except KeyError as exc:
        supported = ", ".join(sorted(FM_ENCODER_SPECS))
        raise ValueError(f"Unsupported fm_name '{name}'. Supported FM encoders: {supported}.") from exc


def list_fm_encoder_specs() -> tuple[FMEncoderSpec, ...]:
    return tuple(FM_ENCODER_SPECS[name] for name in sorted(FM_ENCODER_SPECS))


BACKBONE_SPECS = FM_ENCODER_SPECS
BackboneSpec = FMEncoderSpec
get_backbone_spec = get_fm_encoder_spec
list_backbone_specs = list_fm_encoder_specs
