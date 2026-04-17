from pathlib import Path

import torch
import torch.nn as nn

from ..paths import FmResourcePaths, LUNA_HF_FILENAME, LUNA_HF_REPO
from .shared import FMOutputMode, build_channel_locations, caueeg_channel_names, load_luna_class, select_backbone_output


def resolve_luna_ckpt_path(resource_paths: FmResourcePaths) -> Path:
    if resource_paths.luna_ckpt_path.exists():
        return resource_paths.luna_ckpt_path

    from huggingface_hub import hf_hub_download

    resource_paths.luna_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded = hf_hub_download(
        repo_id=LUNA_HF_REPO,
        filename=LUNA_HF_FILENAME,
        local_dir=str(resource_paths.luna_ckpt_path.parent),
    )
    return Path(downloaded)


class LUNAFMEncoder(nn.Module):
    def __init__(self, in_channels: int, resource_paths: FmResourcePaths, pretrained: bool = True) -> None:
        super().__init__()
        LUNA = load_luna_class(resource_paths)
        self.patch_size = 40
        self.out_dim = 256
        self.model = LUNA(
            patch_size=40,
            embed_dim=64,
            num_heads=2,
            depth=8,
            num_queries=4,
            drop_path=0.0,
            num_classes=0,
        )
        if pretrained:
            from safetensors.torch import load_file

            ckpt_path = resolve_luna_ckpt_path(resource_paths)
            state_dict = load_file(str(ckpt_path))
            encoder_state = {key: value for key, value in state_dict.items() if not key.startswith(("decoder_head.", "channel_emb."))}
            self.model.load_state_dict(encoder_state, strict=False)

        self.channel_names = caueeg_channel_names(in_channels)
        self._loc_cache = {}

    def _channel_locations(self, device: torch.device) -> torch.Tensor:
        key = tuple(self.channel_names)
        if key not in self._loc_cache:
            self._loc_cache[key] = build_channel_locations(self.channel_names, device=torch.device("cpu"))
        return self._loc_cache[key].to(device)

    def forward(self, x: torch.Tensor, output: FMOutputMode = "pooled") -> torch.Tensor:
        batch_size, _, length = x.shape
        if length % self.patch_size != 0:
            raise ValueError(f"LUNAPooledEncoder expects time dimension divisible by {self.patch_size}, got {length}.")
        channel_locations = self._channel_locations(x.device).unsqueeze(0).expand(batch_size, -1, -1)
        patched, _ = self.model.prepare_tokens(x, channel_locations, mask=None)
        unified, _ = self.model.cross_attn(patched)
        n_patches = length // self.model.patch_size
        unified = unified.reshape(batch_size, n_patches, -1)
        for block in self.model.blocks:
            unified = block(unified)
        tokens = self.model.norm(unified)
        pooled = tokens.mean(dim=1)
        return select_backbone_output(pooled, tokens, output=output)


LUNAPooledEncoder = LUNAFMEncoder
