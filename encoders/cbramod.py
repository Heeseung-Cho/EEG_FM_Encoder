import torch
import torch.nn as nn

from ..paths import FmResourcePaths
from .shared import FMOutputMode, load_cbramod_class, require_file, select_backbone_output


class CBraModFMEncoder(nn.Module):
    def __init__(self, in_channels: int, resource_paths: FmResourcePaths, pretrained: bool = True, patch_size: int = 200) -> None:
        super().__init__()
        del in_channels
        CBraMod = load_cbramod_class(resource_paths)
        self.patch_size = patch_size
        self.out_dim = 200
        self.feature = CBraMod(
            in_dim=200,
            out_dim=200,
            d_model=200,
            dim_feedforward=800,
            seq_len=30,
            n_layer=12,
            nhead=8,
        )
        if pretrained:
            state_dict = torch.load(
                require_file(resource_paths.cbramod_ckpt_path, "CBraMod pretrained weights", resource_paths.pretrained_root),
                map_location="cpu",
            )
            self.feature.load_state_dict(state_dict)
        self.feature.proj_out = nn.Identity()

    def forward(self, x: torch.Tensor, output: FMOutputMode = "pooled") -> torch.Tensor:
        if x.shape[-1] % self.patch_size != 0:
            raise ValueError(f"CBraModPooledEncoder expects time dimension divisible by {self.patch_size}, got {x.shape[-1]}.")
        batch_size, channels, _ = x.shape
        num_segments = x.shape[-1] // self.patch_size
        x = x.reshape(batch_size, channels, num_segments, self.patch_size).contiguous()
        tokens = self.feature(x).contiguous().view(batch_size, channels * num_segments, self.patch_size)
        pooled = tokens.mean(dim=1)
        return select_backbone_output(pooled, tokens, output=output)


CBraModPooledEncoder = CBraModFMEncoder
