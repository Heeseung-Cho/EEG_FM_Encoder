import torch
import torch.nn as nn
from timm.models import create_model

from ..paths import FmResourcePaths
from .shared import FMOutputMode, load_labram_modules, require_file, select_backbone_output


class LaBraMFMEncoder(nn.Module):
    def __init__(self, in_channels: int, resource_paths: FmResourcePaths, pretrained: bool = True, strict_repro: bool = False) -> None:
        super().__init__()
        del in_channels
        load_labram_modules(resource_paths)
        self.patch_size = 200
        self.out_dim = 200
        self.strict_repro = strict_repro
        self.model = create_model(
            "labram_base_patch200_200",
            qkv_bias=False,
            rel_pos_bias=True,
            num_classes=0,
            drop_rate=0.0,
            drop_path_rate=0.1,
            attn_drop_rate=0.0,
            drop_block_rate=None,
            use_mean_pooling=True,
            init_scale=0.001,
            use_rel_pos_bias=True,
            use_abs_pos_emb=True,
            init_values=0.1,
        )
        if pretrained:
            checkpoint = torch.load(
                require_file(resource_paths.labram_ckpt_path, "LaBraM pretrained weights", resource_paths.pretrained_root),
                map_location="cpu",
                weights_only=False,
            )
            state_dict = {}
            for key, value in checkpoint["model"].items():
                if key.startswith("student."):
                    state_dict[key[len("student."):]] = value
            self.model.load_state_dict(state_dict, strict=False)

    def forward(self, x: torch.Tensor, output: FMOutputMode = "pooled") -> torch.Tensor:
        if x.shape[-1] % self.patch_size != 0:
            raise ValueError(f"LaBraMPooledEncoder expects time dimension divisible by {self.patch_size}, got {x.shape[-1]}.")
        batch_size, channels, _ = x.shape
        x = x.reshape(batch_size, channels, x.shape[-1] // self.patch_size, self.patch_size)
        input_chans = [i for i in range(channels + 1)]
        all_tokens = self.model(x, input_chans=input_chans, return_all_tokens=True)
        patch_tokens = all_tokens[:, 1:, :]
        if self.strict_repro:
            pooled = patch_tokens.mean(dim=1)
        else:
            pooled = all_tokens.mean(dim=1)
        return select_backbone_output(pooled, patch_tokens, output=output)


LaBraMPooledEncoder = LaBraMFMEncoder
