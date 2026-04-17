import torch
import torch.nn as nn

from ..paths import FmResourcePaths
from .shared import FMOutputMode, load_biot_modules, require_file, select_backbone_output


class BIOTFMEncoder(nn.Module):
    def __init__(self, in_channels: int, resource_paths: FmResourcePaths, pretrained: bool = True, freeze_backbone: bool = False) -> None:
        super().__init__()
        BIOTCore, Conv1dWithConstraint = load_biot_modules(resource_paths)
        self.out_dim = 256
        self.proj_channels = 16
        self.chan_conv = Conv1dWithConstraint(in_channels, self.proj_channels, 1, max_norm=1)
        self.feature = BIOTCore(
            emb_size=256,
            heads=8,
            depth=4,
            n_channels=self.proj_channels,
            n_fft=200,
            hop_length=100,
        )
        if pretrained:
            state_dict = torch.load(
                require_file(resource_paths.biot_ckpt_path, "BIOT pretrained weights", resource_paths.pretrained_root),
                map_location="cpu",
            )
            self.feature.load_state_dict(state_dict, strict=False)
        if freeze_backbone:
            for parameter in self.feature.parameters():
                parameter.requires_grad = False

    def forward(self, x: torch.Tensor, output: FMOutputMode = "pooled") -> torch.Tensor:
        x = self.chan_conv(x)
        pooled, tokens = self.feature(x)
        return select_backbone_output(pooled, tokens, output=output)


BIOTPooledEncoder = BIOTFMEncoder
