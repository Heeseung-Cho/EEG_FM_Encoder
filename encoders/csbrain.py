import torch
import torch.nn as nn

from ..paths import FmResourcePaths
from .shared import (
    CAUEEG_CSBRAIN_REGIONS,
    CAUEEG_CSBRAIN_SORTED_INDICES,
    FMOutputMode,
    load_csbrain_class,
    normalize_token_tensor,
    require_file,
    select_backbone_output,
)


class CSBrainFMEncoder(nn.Module):
    def __init__(self, in_channels: int, resource_paths: FmResourcePaths, pretrained: bool = True) -> None:
        super().__init__()
        if in_channels != 19:
            raise ValueError(f"CSBrainPooledEncoder currently expects 19 EEG channels, got {in_channels}.")
        CSBrain = load_csbrain_class(resource_paths)
        self.patch_size = 200
        self.out_dim = 200
        self.feature = CSBrain(
            in_dim=200,
            out_dim=200,
            d_model=200,
            dim_feedforward=800,
            seq_len=10,
            n_layer=12,
            nhead=8,
            brain_regions=CAUEEG_CSBRAIN_REGIONS,
            sorted_indices=CAUEEG_CSBRAIN_SORTED_INDICES,
        )
        if pretrained:
            state_dict = torch.load(
                require_file(resource_paths.csbrain_ckpt_path, "CSBrain pretrained weights", resource_paths.pretrained_root),
                map_location="cpu",
                weights_only=False,
            )
            cleaned = {key.replace("module.", ""): value for key, value in state_dict.items()}
            model_state = self.feature.state_dict()
            matching = {key: value for key, value in cleaned.items() if key in model_state and value.shape == model_state[key].shape}
            model_state.update(matching)
            self.feature.load_state_dict(model_state)
        self.feature.proj_out = nn.Identity()

    def forward(self, x: torch.Tensor, output: FMOutputMode = "pooled") -> torch.Tensor:
        if x.shape[-1] % self.patch_size != 0:
            raise ValueError(f"CSBrainPooledEncoder expects time dimension divisible by {self.patch_size}, got {x.shape[-1]}.")
        batch_size, channels, _ = x.shape
        x = x.reshape(batch_size, channels, x.shape[-1] // self.patch_size, self.patch_size).contiguous()
        token_grid = self.feature(x)
        tokens = normalize_token_tensor(token_grid)
        pooled = tokens.mean(dim=1)
        return select_backbone_output(pooled, tokens, output=output)


CSBrainPooledEncoder = CSBrainFMEncoder
