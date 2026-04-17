# EEG_FM_Encoder

EEG foundation model encoder loading code for reuse across projects.

## Goal

This package should own only the shared layer:
- reusable FM encoder adapters
- reusable adaptation modules and injection utilities
- a stable `build_fm_encoder(...)` entrypoint
- path and checkpoint resolution
- documentation for how third-party code and pretrained assets are brought in

This package should not own experiment-specific training loops, task heads, or per-project hacks.

## Package Layout

The code is organized by responsibility:
- `encoders/`: FM-specific encoder wrappers and encoder-side shared utilities
- `adaptations/`: reusable adaptation modules and injection logic
- root-level modules: public API, registry, catalog, and path/resource metadata

## Public Interface

```python
from pathlib import Path

from eeg_fm_shared import AdaptationConfig, build_fm_encoder, prepare_fm_for_finetuning

encoder = build_fm_encoder(
    "biot",
    in_channels=19,
    pretrained=True,
    repo_root=Path("/path/to/fm-assets"),
    weights_root=Path("/path/to/fm-assets/weights"),
)

pooled = encoder(x)
tokens = encoder(x, output="tokens")

finetune_encoder = prepare_fm_for_finetuning(
    encoder,
    "biot",
    AdaptationConfig(method="lora", rank=8),
)
```

Default output is pooled. Token mode returns per-encoder token features in `[B, N, D]` form when available.
For finetuning, adaptation application is kept separate from plain encoder construction.

Adaptation utilities are available separately:

```python
from eeg_fm_shared import (
    AdaptationConfig,
    ResidualAdapter,
    TransformerAdapter,
    build_fm_encoder,
    prepare_fm_for_finetuning,
    get_adaptation_params,
)

encoder = build_fm_encoder(
    "labram",
    in_channels=19,
    pretrained=True,
    repo_root=repo_root,
)
encoder = prepare_fm_for_finetuning(encoder, "labram", AdaptationConfig(method="lora", rank=8))
trainable_params = get_adaptation_params(encoder)
tokens = encoder(x, output="tokens")
adapter = TransformerAdapter(input_dim=encoder.out_dim)
adapted_tokens, delta = adapter(tokens)

print(encoder.applied_adaptation)
print(encoder.adaptation_injected_modules)
```

## Installation

Install the shared encoder runtime with:

```bash
pip install -r requirements.txt
```

This `requirements.txt` is trimmed for `eeg_al`-style FM encoder loading. It includes the common runtime needed by this repository and the vendored FM code paths it imports, but not full experiment/training dependencies from consuming projects.

Environment variables can replace explicit arguments:
- `EEG_FM_REPO_ROOT`
- `EEG_FM_WEIGHTS_ROOT`
- `EEG_FM_PRETRAINED_ROOT`

If `EEG_FM_PRETRAINED_ROOT` is unset, the default is:

```text
$EEG_FM_WEIGHTS_ROOT/pretrained
```

If `EEG_FM_WEIGHTS_ROOT` is unset, the default is:

```text
$EEG_FM_REPO_ROOT/weights
```

## Recommended Layout

`EEG_FM_REPO_ROOT` should point to a tree with this layout:

```text
fm-assets/
├── Modules/
│   ├── BIOT/
│   ├── CBraMod/
│   ├── LaBraM/
│   └── Network/
├── CSBrain/
├── BioFoundation/
└── weights/
    └── pretrained/
        ├── biot/
        ├── cbramod/
        ├── csbrain/
        ├── labram/
        └── luna/
```

This split is intentional:
- code dependencies live under `Modules/`, `CSBrain/`, `BioFoundation/`
- pretrained weights live under `weights/pretrained/`
- consuming repos only call the shared loader and should not hardcode vendor paths

## Adaptation Scope

This repository can also own FM adaptation logic, but only if it stays reusable across projects.

Good fit for `eeg_fm_shared`:
- post-encoder adapters operating on pooled or token features
- in-encoder parameter-efficient tuning such as `ssf`, `lora`, `edora`
- adaptation injection rules that depend only on encoder structure

Bad fit for `eeg_fm_shared`:
- experiment runner logic
- dataset-specific schedules or losses
- paper-specific ablations
- result logging conventions

## Model Setup

This section is the operational guide for each FM encoder: what code must exist, where weights should be stored, and how to call it.

### Quick Map

| FM encoder | Third-party code | Pretrained weights | What you need to prepare |
| --- | --- | --- | --- |
| `cbramod` | local `Modules/CBraMod` | local file | vendor code + checkpoint |
| `labram` | local `Modules/LaBraM` | local file | vendor code + checkpoint |
| `biot` | local `Modules/BIOT`, `Modules/Network` | local file | vendor code + checkpoint |
| `csbrain` | local `CSBrain` repo | local file | clone repo + checkpoint |
| `luna` | local `BioFoundation` repo | local file or HF download | clone repo + checkpoint |
| `reve` | runtime Hugging Face load | runtime Hugging Face load | HF cache or online access |

You can inspect the same metadata in code with:

```python
from eeg_fm_shared import list_fm_encoder_specs

for spec in list_fm_encoder_specs():
    print(spec)
```

### `cbramod`

Prepare:
- code: `Modules/CBraMod`
- weight: `weights/pretrained/cbramod/pretrained_weights.pth`

Example layout:

```text
fm-assets/
├── Modules/CBraMod/
└── weights/pretrained/cbramod/pretrained_weights.pth
```

Load:

```python
encoder = build_fm_encoder(
    "cbramod",
    in_channels=19,
    pretrained=True,
    repo_root=repo_root,
    weights_root=weights_root,
)
```

### `labram`

Prepare:
- code: `Modules/LaBraM`
- weight: `weights/pretrained/labram/labram-base.pth`

Example layout:

```text
fm-assets/
├── Modules/LaBraM/
└── weights/pretrained/labram/labram-base.pth
```

Load:

```python
encoder = build_fm_encoder(
    "labram",
    in_channels=19,
    pretrained=True,
    repo_root=repo_root,
    weights_root=weights_root,
)
```

### `biot`

Prepare:
- code: `Modules/BIOT`
- utility code: `Modules/Network`
- weight: `weights/pretrained/biot/EEG-PREST-16-channels.ckpt`

Example layout:

```text
fm-assets/
├── Modules/BIOT/
├── Modules/Network/
└── weights/pretrained/biot/EEG-PREST-16-channels.ckpt
```

Load:

```python
encoder = build_fm_encoder(
    "biot",
    in_channels=19,
    pretrained=True,
    repo_root=repo_root,
    weights_root=weights_root,
)
```

### `csbrain`

Prepare:
- code: local `CSBrain` repository under `EEG_FM_REPO_ROOT/CSBrain`
- weight: `weights/pretrained/csbrain/CSBrain.pth`

Example:

```bash
git clone <CSBrain-repo-url> /path/to/fm-assets/CSBrain
```

Expected weight path:

```text
/path/to/fm-assets/weights/pretrained/csbrain/CSBrain.pth
```

Load:

```python
encoder = build_fm_encoder(
    "csbrain",
    in_channels=19,
    pretrained=True,
    repo_root=repo_root,
    weights_root=weights_root,
)
```

### `luna`

Prepare:
- code: install or clone `BioFoundation` inside this FM asset root at `EEG_FM_REPO_ROOT/BioFoundation`
- weight: `weights/pretrained/luna/LUNA_base.safetensors`

Expected code path:

```text
/path/to/fm-assets/BioFoundation
```

Setup example:

```bash
git clone <LUNA-or-BioFoundation-repo-url> /path/to/fm-assets/BioFoundation
```

This package assumes `luna` code is available from that in-tree path. It does not look for a separately installed BioFoundation somewhere else on the system.

Preferred reproducible setup:

```bash
huggingface-cli download PulpBio/LUNA Base/LUNA_base.safetensors \
  --local-dir /path/to/fm-assets/weights/pretrained/luna
```

Runtime behavior:
- if `weights/pretrained/luna/LUNA_base.safetensors` exists, it is used directly
- if missing, the loader downloads `PulpBio/LUNA` / `Base/LUNA_base.safetensors`

Load:

```python
encoder = build_fm_encoder(
    "luna",
    in_channels=19,
    pretrained=True,
    repo_root=repo_root,
    weights_root=weights_root,
)
```

### `reve`

Prepare:
- no local git clone required
- runtime downloads:
  - `brain-bzh/reve-base`
  - `brain-bzh/reve-positions`

Recommended shared setup:

```bash
huggingface-cli download brain-bzh/reve-base
huggingface-cli download brain-bzh/reve-positions
```

If you want fixed Hugging Face cache paths, set:
- `HF_HOME`
- `HF_HUB_CACHE`

Load:

```python
encoder = build_fm_encoder(
    "reve",
    in_channels=19,
    pretrained=True,
    repo_root=repo_root,
    weights_root=weights_root,
)
```

## Weight Storage

Use a dedicated weight tree instead of mixing pretrained files into project-local scratch directories.

Recommended:
- shared source code under `EEG_FM_REPO_ROOT`
- shared checkpoints under `EEG_FM_WEIGHTS_ROOT`
- model-specific files under `weights/pretrained/<fm_name>/`

This makes it easier to:
- mount weights separately from code
- reuse the same checkpoints across multiple consuming repos
- cleanly exclude large binaries from source control

## Operational Rules

When adding or updating an FM encoder:
1. Keep the public entrypoint at `build_fm_encoder(...)`.
2. Declare the dependency pattern clearly in [catalog.py](/home/cogsyslab/heeseung/eeg_fm_shared/catalog.py).
3. Document whether the FM encoder needs:
   - vendored code
   - an external git clone
   - local checkpoint files
   - Hugging Face runtime downloads
4. Do not hide repo-specific path assumptions inside consuming projects.

## Scope

This package owns FM encoder loading and adaptation only. Downstream pooling policy changes beyond the adapter boundary, task heads, dataset logic, and experiment code should remain in the consuming repository.
