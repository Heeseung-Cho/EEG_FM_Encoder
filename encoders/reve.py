import torch
import torch.nn as nn
from transformers import AutoModel

from ..paths import FmResourcePaths
from .shared import FMOutputMode, caueeg_reve_channel_names, normalize_token_tensor, select_backbone_output


class REVEFMEncoder(nn.Module):
    def __init__(self, in_channels: int, resource_paths: FmResourcePaths, pretrained: bool = True, freeze_backbone: bool = True) -> None:
        super().__init__()
        del resource_paths, pretrained
        self.channel_names = caueeg_reve_channel_names(in_channels)
        self.backbone = AutoModel.from_pretrained("brain-bzh/reve-base", trust_remote_code=True)
        self.pos_bank = AutoModel.from_pretrained("brain-bzh/reve-positions", trust_remote_code=True)
        self.out_dim = self.backbone.config.embed_dim
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False
            for parameter in self.pos_bank.parameters():
                parameter.requires_grad = False

    def forward(self, x: torch.Tensor, output: FMOutputMode = "pooled") -> torch.Tensor:
        batch_size = x.shape[0]
        pos = self.pos_bank(self.channel_names).to(x.device).unsqueeze(0).expand(batch_size, -1, -1)
        outputs = self.backbone(x, pos)
        tokens = normalize_token_tensor(outputs)
        pooled = tokens.mean(dim=1)
        return select_backbone_output(pooled, tokens, output=output)


REVEPooledEncoder = REVEFMEncoder
