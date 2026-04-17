import math
from dataclasses import dataclass
from typing import List, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init


AdaptationMethod = Literal["ssf", "lora", "edora"]


@dataclass(frozen=True)
class AdaptationConfig:
    method: AdaptationMethod
    rank: int = 8
    n_ensemble: int = 4


def freeze_module(module: nn.Module) -> None:
    for param in module.parameters():
        param.requires_grad = False


class ResidualAdapter(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(input_dim)
        self.down_proj = nn.Linear(input_dim, hidden_dim)
        self.up_proj = nn.Linear(hidden_dim, input_dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.zeros(1))
        init.kaiming_normal_(self.down_proj.weight, nonlinearity="linear")
        init.zeros_(self.down_proj.bias)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original_shape = h.shape
        flat = h.reshape(-1, h.shape[-1])
        delta = self.up_proj(self.dropout(self.activation(self.down_proj(self.layer_norm(flat)))))
        adapted = flat + self.scale * delta
        return adapted.reshape(original_shape), delta.reshape(original_shape)


class TransformerAdapter(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.layer_norm = nn.LayerNorm(input_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.scale = nn.Parameter(torch.zeros(1))
        for layer in self.transformer.layers:
            init.zeros_(layer.linear2.weight)
            init.zeros_(layer.linear2.bias)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta = self.transformer(self.layer_norm(tokens))
        adapted = tokens + self.scale * delta
        return adapted, delta


class SSFLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gamma * x + self.beta


class SSFWrapper(nn.Module):
    def __init__(self, module: nn.Module, dim: int) -> None:
        super().__init__()
        self.module = module
        self.ssf = SSFLayer(dim)

    def forward(self, *args, **kwargs):
        out = self.module(*args, **kwargs)
        if isinstance(out, tuple):
            return (self.ssf(out[0]),) + out[1:]
        return self.ssf(out)


class LoRALinear(nn.Module):
    def __init__(self, original_linear: nn.Linear, rank: int = 8) -> None:
        super().__init__()
        d_out, d_in = original_linear.weight.shape
        self.register_buffer("weight_frozen", original_linear.weight.data.clone())
        if original_linear.bias is not None:
            self.register_buffer("bias", original_linear.bias.data.clone())
        else:
            self.bias = None
        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        return self.weight_frozen + self.lora_B @ self.lora_A

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class LoRAMultiheadAttention(nn.Module):
    def __init__(self, original_mha: nn.MultiheadAttention, rank: int = 8) -> None:
        super().__init__()
        self.mha = original_mha
        d = original_mha.embed_dim
        self.lora_A_in = nn.Parameter(torch.empty(rank, d))
        self.lora_B_in = nn.Parameter(torch.zeros(3 * d, rank))
        init.kaiming_uniform_(self.lora_A_in, a=math.sqrt(5))
        self.lora_A_out = nn.Parameter(torch.empty(rank, d))
        self.lora_B_out = nn.Parameter(torch.zeros(d, rank))
        init.kaiming_uniform_(self.lora_A_out, a=math.sqrt(5))

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False, attn_mask=None, **kwargs):
        m = self.mha
        if m.batch_first and query.dim() == 3:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
        attn_output, attn_weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            m.embed_dim,
            m.num_heads,
            m.in_proj_weight + self.lora_B_in @ self.lora_A_in,
            m.in_proj_bias,
            m.bias_k,
            m.bias_v,
            m.add_zero_attn,
            m.dropout if m.training else 0.0,
            m.out_proj.weight + self.lora_B_out @ self.lora_A_out,
            m.out_proj.bias,
            training=m.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
        )
        if m.batch_first and attn_output.dim() == 3:
            attn_output = attn_output.transpose(0, 1)
        return attn_output, attn_weights


class DoRALinear(nn.Module):
    def __init__(self, original_linear: nn.Linear, rank: int = 8, shared_buffers: Optional[dict] = None) -> None:
        super().__init__()
        d_out, d_in = original_linear.weight.shape
        if shared_buffers is not None:
            self.register_buffer("weight_frozen", shared_buffers["weight_frozen"])
            self.register_buffer("magnitude", shared_buffers["magnitude"])
            if "bias" in shared_buffers:
                self.register_buffer("bias", shared_buffers["bias"])
            else:
                self.bias = None
        else:
            self.register_buffer("weight_frozen", original_linear.weight.data.clone())
            self.register_buffer("magnitude", original_linear.weight.data.norm(dim=1))
            if original_linear.bias is not None:
                self.register_buffer("bias", original_linear.bias.data.clone())
            else:
                self.bias = None
        self.lora_A = nn.Parameter(torch.empty(rank, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, rank))
        init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    @property
    def weight(self) -> torch.Tensor:
        direction = F.normalize(self.weight_frozen + self.lora_B @ self.lora_A, dim=1)
        return self.magnitude.unsqueeze(1) * direction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


class DoRAMultiheadAttention(nn.Module):
    def __init__(self, original_mha: nn.MultiheadAttention, rank: int = 8) -> None:
        super().__init__()
        self.mha = original_mha
        d = original_mha.embed_dim
        self.register_buffer("mag_in", original_mha.in_proj_weight.data.norm(dim=1))
        self.lora_A_in = nn.Parameter(torch.empty(rank, d))
        self.lora_B_in = nn.Parameter(torch.zeros(3 * d, rank))
        init.kaiming_uniform_(self.lora_A_in, a=math.sqrt(5))
        self.register_buffer("mag_out", original_mha.out_proj.weight.data.norm(dim=1))
        self.lora_A_out = nn.Parameter(torch.empty(rank, d))
        self.lora_B_out = nn.Parameter(torch.zeros(d, rank))
        init.kaiming_uniform_(self.lora_A_out, a=math.sqrt(5))

    def _effective_weight(self, frozen: torch.Tensor, mag: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        direction = F.normalize(frozen + b @ a, dim=1)
        return mag.unsqueeze(1) * direction

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False, attn_mask=None, **kwargs):
        m = self.mha
        if m.batch_first and query.dim() == 3:
            query = query.transpose(0, 1)
            key = key.transpose(0, 1)
            value = value.transpose(0, 1)
        attn_output, attn_weights = F.multi_head_attention_forward(
            query,
            key,
            value,
            m.embed_dim,
            m.num_heads,
            self._effective_weight(m.in_proj_weight, self.mag_in, self.lora_A_in, self.lora_B_in),
            m.in_proj_bias,
            m.bias_k,
            m.bias_v,
            m.add_zero_attn,
            m.dropout if m.training else 0.0,
            self._effective_weight(m.out_proj.weight, self.mag_out, self.lora_A_out, self.lora_B_out),
            m.out_proj.bias,
            training=m.training,
            key_padding_mask=key_padding_mask,
            need_weights=need_weights,
            attn_mask=attn_mask,
        )
        if m.batch_first and attn_output.dim() == 3:
            attn_output = attn_output.transpose(0, 1)
        return attn_output, attn_weights


class EDoRALinear(nn.Module):
    def __init__(self, original_linear: nn.Linear, rank: int = 8, n_ensemble: int = 4) -> None:
        super().__init__()
        if rank % n_ensemble != 0:
            raise ValueError(f"EDoRA rank ({rank}) must be divisible by n_ensemble ({n_ensemble}).")
        self.n_ensemble = n_ensemble
        self.register_buffer("weight_frozen", original_linear.weight.data.clone())
        self.register_buffer("magnitude", original_linear.weight.data.norm(dim=1))
        if original_linear.bias is not None:
            self.register_buffer("bias", original_linear.bias.data.clone())
        else:
            self.bias = None
        shared = {"weight_frozen": self.weight_frozen, "magnitude": self.magnitude}
        if self.bias is not None:
            shared["bias"] = self.bias
        per_rank = rank // n_ensemble
        self.adapters = nn.ModuleList([DoRALinear(original_linear, per_rank, shared_buffers=shared) for _ in range(n_ensemble)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3 and x.shape[1] >= self.n_ensemble:
            chunks = x.chunk(self.n_ensemble, dim=1)
            return torch.cat([self.adapters[i](chunk) for i, chunk in enumerate(chunks)], dim=1)
        return sum(adapter(x) for adapter in self.adapters) / self.n_ensemble


def _unfreeze_ssf(module: nn.Module) -> None:
    for submodule in module.modules():
        if isinstance(submodule, SSFLayer):
            submodule.gamma.requires_grad = True
            submodule.beta.requires_grad = True


def _unfreeze_lora(module: nn.Module) -> None:
    for submodule in module.modules():
        if isinstance(submodule, (LoRALinear, DoRALinear)):
            submodule.lora_A.requires_grad = True
            submodule.lora_B.requires_grad = True
        elif isinstance(submodule, (LoRAMultiheadAttention, DoRAMultiheadAttention)):
            submodule.lora_A_in.requires_grad = True
            submodule.lora_B_in.requires_grad = True
            submodule.lora_A_out.requires_grad = True
            submodule.lora_B_out.requires_grad = True


def inject_ssf(backbone: nn.Module, fm_name: str) -> List[str]:
    injected: List[str] = []
    if fm_name == "labram":
        for index, block in enumerate(backbone.model.blocks):
            dim = block.attn.proj.out_features
            block.attn = SSFWrapper(block.attn, dim)
            block.mlp = SSFWrapper(block.mlp, dim)
            injected.extend([f"model.blocks.{index}.attn", f"model.blocks.{index}.mlp"])
    elif fm_name == "cbramod":
        for index, layer in enumerate(backbone.feature.encoder.layers):
            dim = layer.linear1.in_features
            attn_dim = dim // 2
            layer.self_attn_s = SSFWrapper(layer.self_attn_s, attn_dim)
            layer.self_attn_t = SSFWrapper(layer.self_attn_t, attn_dim)
            layer.linear2 = SSFWrapper(layer.linear2, dim)
            injected.extend(
                [
                    f"feature.encoder.layers.{index}.self_attn_s",
                    f"feature.encoder.layers.{index}.self_attn_t",
                    f"feature.encoder.layers.{index}.linear2",
                ]
            )
    elif fm_name == "reve":
        for index, layer in enumerate(backbone.backbone.transformer.layers):
            attn_module = layer[0]
            ff_module = layer[1]
            dim = attn_module.to_out.out_features
            layer[0] = SSFWrapper(attn_module, dim)
            layer[1] = SSFWrapper(ff_module, dim)
            injected.extend([f"backbone.transformer.layers.{index}.0", f"backbone.transformer.layers.{index}.1"])
    elif fm_name == "biot":
        for index, layer in enumerate(backbone.feature.transformer.layers.layers):
            attn_fn = layer[0].fn
            dim = attn_fn.to_out.out_features
            layer[0] = SSFWrapper(layer[0], dim)
            layer[1] = SSFWrapper(layer[1], dim)
            injected.extend([f"feature.transformer.layers.layers.{index}.0", f"feature.transformer.layers.layers.{index}.1"])
    else:
        raise ValueError(f"SSF injection is not defined for backbone '{fm_name}'.")
    freeze_module(backbone)
    _unfreeze_ssf(backbone)
    return injected


def inject_lora(backbone: nn.Module, fm_name: str, rank: int = 8) -> List[str]:
    injected: List[str] = []
    if fm_name == "labram":
        for index, block in enumerate(backbone.model.blocks):
            block.mlp.fc1 = LoRALinear(block.mlp.fc1, rank=rank)
            block.mlp.fc2 = LoRALinear(block.mlp.fc2, rank=rank)
            block.attn.qkv = LoRALinear(block.attn.qkv, rank=rank)
            block.attn.proj = LoRALinear(block.attn.proj, rank=rank)
            injected.extend(
                [
                    f"model.blocks.{index}.mlp.fc1",
                    f"model.blocks.{index}.mlp.fc2",
                    f"model.blocks.{index}.attn.qkv",
                    f"model.blocks.{index}.attn.proj",
                ]
            )
    elif fm_name == "cbramod":
        for index, layer in enumerate(backbone.feature.encoder.layers):
            layer.linear1 = LoRALinear(layer.linear1, rank=rank)
            layer.linear2 = LoRALinear(layer.linear2, rank=rank)
            layer.self_attn_s = LoRAMultiheadAttention(layer.self_attn_s, rank=rank)
            layer.self_attn_t = LoRAMultiheadAttention(layer.self_attn_t, rank=rank)
            injected.extend(
                [
                    f"feature.encoder.layers.{index}.linear1",
                    f"feature.encoder.layers.{index}.linear2",
                    f"feature.encoder.layers.{index}.self_attn_s",
                    f"feature.encoder.layers.{index}.self_attn_t",
                ]
            )
    elif fm_name == "reve":
        for index, layer in enumerate(backbone.backbone.transformer.layers):
            attn = layer[0]
            ff = layer[1]
            attn.to_qkv = LoRALinear(attn.to_qkv, rank=rank)
            attn.to_out = LoRALinear(attn.to_out, rank=rank)
            ff.net[1] = LoRALinear(ff.net[1], rank=rank)
            ff.net[3] = LoRALinear(ff.net[3], rank=rank)
            injected.extend(
                [
                    f"backbone.transformer.layers.{index}.0.to_qkv",
                    f"backbone.transformer.layers.{index}.0.to_out",
                    f"backbone.transformer.layers.{index}.1.net.1",
                    f"backbone.transformer.layers.{index}.1.net.3",
                ]
            )
    elif fm_name == "biot":
        for index, layer in enumerate(backbone.feature.transformer.layers.layers):
            attn = layer[0].fn
            ff = layer[1].fn.fn
            attn.to_q = LoRALinear(attn.to_q, rank=rank)
            attn.to_k = LoRALinear(attn.to_k, rank=rank)
            attn.to_v = LoRALinear(attn.to_v, rank=rank)
            attn.to_out = LoRALinear(attn.to_out, rank=rank)
            ff.w1 = LoRALinear(ff.w1, rank=rank)
            ff.w2 = LoRALinear(ff.w2, rank=rank)
            injected.extend(
                [
                    f"feature.transformer.layers.layers.{index}.0.fn.to_q",
                    f"feature.transformer.layers.layers.{index}.0.fn.to_k",
                    f"feature.transformer.layers.layers.{index}.0.fn.to_v",
                    f"feature.transformer.layers.layers.{index}.0.fn.to_out",
                    f"feature.transformer.layers.layers.{index}.1.fn.fn.w1",
                    f"feature.transformer.layers.layers.{index}.1.fn.fn.w2",
                ]
            )
    else:
        raise ValueError(f"LoRA injection is not defined for backbone '{fm_name}'.")
    freeze_module(backbone)
    _unfreeze_lora(backbone)
    return injected


def inject_edora(backbone: nn.Module, fm_name: str, rank: int = 8, n_ensemble: int = 4) -> List[str]:
    injected: List[str] = []
    if fm_name == "labram":
        for index, block in enumerate(backbone.model.blocks):
            block.mlp.fc1 = EDoRALinear(block.mlp.fc1, rank=rank, n_ensemble=n_ensemble)
            block.mlp.fc2 = EDoRALinear(block.mlp.fc2, rank=rank, n_ensemble=n_ensemble)
            block.attn.qkv = DoRALinear(block.attn.qkv, rank=rank)
            block.attn.proj = DoRALinear(block.attn.proj, rank=rank)
            injected.extend(
                [
                    f"model.blocks.{index}.mlp.fc1",
                    f"model.blocks.{index}.mlp.fc2",
                    f"model.blocks.{index}.attn.qkv",
                    f"model.blocks.{index}.attn.proj",
                ]
            )
    elif fm_name == "cbramod":
        for index, layer in enumerate(backbone.feature.encoder.layers):
            layer.linear1 = EDoRALinear(layer.linear1, rank=rank, n_ensemble=n_ensemble)
            layer.linear2 = EDoRALinear(layer.linear2, rank=rank, n_ensemble=n_ensemble)
            layer.self_attn_s = DoRAMultiheadAttention(layer.self_attn_s, rank=rank)
            layer.self_attn_t = DoRAMultiheadAttention(layer.self_attn_t, rank=rank)
            injected.extend(
                [
                    f"feature.encoder.layers.{index}.linear1",
                    f"feature.encoder.layers.{index}.linear2",
                    f"feature.encoder.layers.{index}.self_attn_s",
                    f"feature.encoder.layers.{index}.self_attn_t",
                ]
            )
    elif fm_name == "reve":
        for index, layer in enumerate(backbone.backbone.transformer.layers):
            attn = layer[0]
            ff = layer[1]
            attn.to_qkv = DoRALinear(attn.to_qkv, rank=rank)
            attn.to_out = DoRALinear(attn.to_out, rank=rank)
            ff.net[1] = EDoRALinear(ff.net[1], rank=rank, n_ensemble=n_ensemble)
            ff.net[3] = EDoRALinear(ff.net[3], rank=rank, n_ensemble=n_ensemble)
            injected.extend(
                [
                    f"backbone.transformer.layers.{index}.0.to_qkv",
                    f"backbone.transformer.layers.{index}.0.to_out",
                    f"backbone.transformer.layers.{index}.1.net.1",
                    f"backbone.transformer.layers.{index}.1.net.3",
                ]
            )
    elif fm_name == "biot":
        for index, layer in enumerate(backbone.feature.transformer.layers.layers):
            attn = layer[0].fn
            ff = layer[1].fn.fn
            attn.to_q = DoRALinear(attn.to_q, rank=rank)
            attn.to_k = DoRALinear(attn.to_k, rank=rank)
            attn.to_v = DoRALinear(attn.to_v, rank=rank)
            attn.to_out = DoRALinear(attn.to_out, rank=rank)
            ff.w1 = EDoRALinear(ff.w1, rank=rank, n_ensemble=n_ensemble)
            ff.w2 = EDoRALinear(ff.w2, rank=rank, n_ensemble=n_ensemble)
            injected.extend(
                [
                    f"feature.transformer.layers.layers.{index}.0.fn.to_q",
                    f"feature.transformer.layers.layers.{index}.0.fn.to_k",
                    f"feature.transformer.layers.layers.{index}.0.fn.to_v",
                    f"feature.transformer.layers.layers.{index}.0.fn.to_out",
                    f"feature.transformer.layers.layers.{index}.1.fn.fn.w1",
                    f"feature.transformer.layers.layers.{index}.1.fn.fn.w2",
                ]
            )
    else:
        raise ValueError(f"EDoRA injection is not defined for backbone '{fm_name}'.")
    freeze_module(backbone)
    _unfreeze_lora(backbone)
    return injected


def apply_in_encoder_adaptation(
    backbone: nn.Module,
    fm_name: str,
    method: AdaptationMethod,
    *,
    rank: int = 8,
    n_ensemble: int = 4,
) -> List[str]:
    if method == "ssf":
        return inject_ssf(backbone, fm_name)
    if method == "lora":
        return inject_lora(backbone, fm_name, rank=rank)
    if method == "edora":
        return inject_edora(backbone, fm_name, rank=rank, n_ensemble=n_ensemble)
    raise ValueError(f"Unsupported adaptation method '{method}'.")


def apply_adaptation_config(
    backbone: nn.Module,
    fm_name: str,
    adaptation_config: AdaptationConfig | dict | None,
) -> nn.Module:
    if adaptation_config is None:
        backbone.applied_adaptation = None
        backbone.adaptation_injected_modules = []
        return backbone

    if isinstance(adaptation_config, dict):
        config = AdaptationConfig(**adaptation_config)
    else:
        config = adaptation_config

    injected = apply_in_encoder_adaptation(
        backbone,
        fm_name,
        config.method,
        rank=config.rank,
        n_ensemble=config.n_ensemble,
    )
    backbone.applied_adaptation = config
    backbone.adaptation_injected_modules = injected
    return backbone


def prepare_fm_for_finetuning(
    encoder: nn.Module,
    fm_name: str,
    adaptation_config: AdaptationConfig | dict,
) -> nn.Module:
    return apply_adaptation_config(encoder, fm_name, adaptation_config)


def get_adaptation_params(module: nn.Module) -> List[nn.Parameter]:
    return [param for param in module.parameters() if param.requires_grad]


__all__ = [
    "AdaptationConfig",
    "ResidualAdapter",
    "TransformerAdapter",
    "apply_adaptation_config",
    "apply_in_encoder_adaptation",
    "prepare_fm_for_finetuning",
    "get_adaptation_params",
]
