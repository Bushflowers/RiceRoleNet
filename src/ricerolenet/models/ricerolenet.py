"""模型定义：RiceRoleNet。"""

from __future__ import annotations

import copy
import math
import re
import warnings
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .image_backbone import ImageBackbone
from .tabresnet import TabResNet


class ScalarEmbed(nn.Module):
    """把标量特征映射到 token 表示空间。"""

    def __init__(self, d_model: int, hidden: Optional[int] = None) -> None:
        super().__init__()
        hidden_dim = hidden or d_model
        self.mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x.unsqueeze(-1))


class SatTabResNetEncoder(nn.Module):
    """使用 TabResNet 编码卫星表格特征。"""

    def __init__(
        self,
        *,
        num_dim: int,
        cat_cardinalities: List[int],
        cat_embed_dim: int,
        d_model: int,
        n_blocks: int,
        dropout: float,
        residual_scale: float,
    ) -> None:
        super().__init__()
        self.num_dim = int(num_dim)
        self.cat_cardinalities = [int(v) for v in cat_cardinalities]
        self.cat_embed_dim = int(cat_embed_dim)
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(card, self.cat_embed_dim) for card in self.cat_cardinalities]
        )
        cat_dim = self.cat_embed_dim * len(self.cat_cardinalities)
        in_dim = self.num_dim + cat_dim
        if in_dim <= 0:
            raise ValueError("SatTabResNetEncoder requires in_dim > 0")
        self.backbone = TabResNet(in_dim, d_model, n_blocks, dropout, residual_scale)

    def forward(self, num: torch.Tensor, cat: Optional[torch.Tensor]) -> torch.Tensor:
        if num is None:
            raise ValueError("SatTabResNetEncoder requires num input")
        if self.cat_embeddings:
            if cat is None or cat.numel() == 0:
                b = num.shape[0]
                cat_emb = num.new_zeros((b, len(self.cat_embeddings) * self.cat_embed_dim))
            else:
                emb_list = []
                for idx, emb in enumerate(self.cat_embeddings):
                    emb_list.append(emb(cat[:, idx]))
                cat_emb = torch.cat(emb_list, dim=1)
            x = torch.cat([num, cat_emb], dim=1)
        else:
            x = num
        return self.backbone(x)


class TemporalEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layers: int,
        n_heads: int,
        dropout: float,
        encoder_type: str = "transformer",
    ) -> None:
        super().__init__()
        mode = str(encoder_type).strip().lower()
        if mode not in {"transformer", "gru"}:
            raise ValueError(
                f"Unsupported temporal encoder type: {encoder_type}. "
                "Expected one of: transformer, gru."
            )
        self.encoder_type = mode
        self.encoder: Optional[nn.Module] = None
        self.gru: Optional[nn.GRU] = None
        if self.encoder_type == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=n_layers,
                enable_nested_tensor=False,
            )
        else:
            self.gru = nn.GRU(
                input_size=d_model,
                hidden_size=d_model,
                num_layers=n_layers,
                batch_first=True,
                dropout=(dropout if n_layers > 1 else 0.0),
            )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.encoder_type == "transformer":
            key_padding_mask = mask <= 0.0
            encoded = self.encoder(tokens, src_key_padding_mask=key_padding_mask)
            return self.norm(encoded)
        mask_bool = mask > 0.0
        lengths = mask_bool.sum(dim=1).to(dtype=torch.long).clamp(min=1)
        seq_len = int(tokens.shape[1])

        # GRU + pack_padded_sequence 只支持右侧 padding。
        # 如果 mask 中间有空洞（例如 recent_calendar_days 保留了连续缺图日），
        # 需要先把有效 token 按原时间顺序压紧到前缀，再在编码后散回原槽位。
        prefix_mask = torch.arange(seq_len, device=tokens.device).unsqueeze(0).expand(
            tokens.shape[0], -1
        ) < lengths.unsqueeze(1)
        if torch.equal(mask_bool, prefix_mask):
            packed_tokens = tokens
            scatter_index = None
        else:
            packed_tokens = tokens.new_zeros(tokens.shape)
            scatter_index: List[torch.Tensor] = []
            for batch_idx in range(tokens.shape[0]):
                valid_idx = torch.nonzero(mask_bool[batch_idx], as_tuple=False).view(-1)
                scatter_index.append(valid_idx)
                if valid_idx.numel() == 0:
                    continue
                packed_tokens[batch_idx, : valid_idx.numel()] = tokens[batch_idx, valid_idx]
        packed = nn.utils.rnn.pack_padded_sequence(
            packed_tokens,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=tokens.shape[1],
        )
        encoded = self.norm(encoded)
        if scatter_index is not None:
            encoded_scattered = encoded.new_zeros(encoded.shape)
            for batch_idx, valid_idx in enumerate(scatter_index):
                if valid_idx.numel() == 0:
                    continue
                encoded_scattered[batch_idx, valid_idx] = encoded[batch_idx, : valid_idx.numel()]
            encoded = encoded_scattered
        return encoded * mask.unsqueeze(-1).to(dtype=encoded.dtype)


class PerceiverFusion(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_latents: int,
        num_heads: int,
        num_layers: int,
        dropout: float,
        num_modalities: int,
    ) -> None:
        super().__init__()
        self.latents = nn.Parameter(torch.randn(num_latents, d_model) * 0.02)
        self.modality_embed = nn.Embedding(num_modalities, d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.self_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
                for _ in range(num_layers)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        tokens_list: List[Optional[torch.Tensor]],
        masks_list: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        batch = 1
        for tokens in tokens_list:
            if tokens is not None:
                batch = tokens.shape[0]
                break

        tokens_cat: List[torch.Tensor] = []
        masks_cat: List[torch.Tensor] = []
        sample_valid: Optional[torch.Tensor] = None

        for idx, (tokens, mask) in enumerate(zip(tokens_list, masks_list)):
            if tokens is None:
                continue
            modality_emb = self.modality_embed(
                torch.tensor(idx, device=tokens.device, dtype=torch.long)
            )
            tokens_i = tokens + modality_emb.view(1, 1, -1)
            if mask is None:
                mask_i = torch.ones(tokens_i.shape[:2], device=tokens.device, dtype=tokens_i.dtype)
            else:
                mask_i = mask.to(dtype=tokens_i.dtype)

            valid_i = mask_i.sum(dim=1) > 0
            sample_valid = valid_i if sample_valid is None else (sample_valid | valid_i)

            tokens_cat.append(tokens_i)
            masks_cat.append(mask_i)

        latents = self.latents.unsqueeze(0).expand(batch, -1, -1)

        if not tokens_cat or sample_valid is None or not sample_valid.any():
            return latents.new_zeros(batch, latents.shape[-1])

        tokens_all = torch.cat(tokens_cat, dim=1)
        mask_all = torch.cat(masks_cat, dim=1)

        valid = mask_all.sum(dim=1) > 0
        if valid.any():
            if valid.all():
                key_padding_mask = mask_all <= 0.0
                attn_out, _ = self.cross_attn(
                    latents, tokens_all, tokens_all, key_padding_mask=key_padding_mask
                )
                latents = self.norm(latents + self.dropout(attn_out))
            else:
                key_padding_mask = mask_all[valid] <= 0.0
                attn_out, _ = self.cross_attn(
                    latents[valid],
                    tokens_all[valid],
                    tokens_all[valid],
                    key_padding_mask=key_padding_mask,
                )
                latents_out = latents.clone()
                latents_out[valid] = latents_out[valid] + self.dropout(attn_out)
                latents = self.norm(latents_out)

        for attn in self.self_attn:
            attn_out, _ = attn(latents, latents, latents)
            latents = self.norm(latents + self.dropout(attn_out))

        context = latents.mean(dim=1)
        if sample_valid is not None:
            context = context * sample_valid.unsqueeze(-1).to(dtype=context.dtype)
        return context


# ===== Legacy / backward compatibility =====
# 下列模块只服务于历史实验回放，不属于当前正式主路径：
# - AdaptiveFusion
# - StationAwareFusion
# - UnifiedHead


class AdaptiveFusion(nn.Module):
    """兼容旧实验的自适应多模态融合模块。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        num_modalities: int = 3,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_modalities = num_modalities
        self.modality_embed = nn.Embedding(num_modalities, d_model)
        self.presence_embed = nn.Embedding(2, d_model)
        self.miss_tokens = nn.ParameterList(
            [nn.Parameter(torch.randn(d_model) * 0.02) for _ in range(num_modalities)]
        )
        # 旧融合路径中的跨模态自注意力。
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(
        self,
        ctx_list: List[Optional[torch.Tensor]],
        present_list: List[Optional[torch.Tensor]],
    ) -> torch.Tensor:
        """按旧式模态存在性掩码聚合上下文，输出融合后的单个向量。"""
        B = None
        device = None
        dtype = None
        for ctx in ctx_list:
            if ctx is not None:
                B, device, dtype = ctx.shape[0], ctx.device, ctx.dtype
                break
        if B is None:
            raise ValueError("AdaptiveFusion requires at least one non-None context")

        tokens = []
        presence_flags = []
        for i, (ctx, present) in enumerate(zip(ctx_list, present_list)):
            miss_token = (
                self.miss_tokens[i].to(device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
            )
            if ctx is None:
                token = miss_token
                is_present = torch.zeros(B, device=device, dtype=torch.long)
            else:
                token = ctx
                if present is None:
                    is_present = torch.ones(B, device=device, dtype=torch.long)
                else:
                    present_flat = present.view(-1).to(device=device)
                    if present_flat.dtype == torch.bool:
                        present_bool = present_flat
                    else:
                        present_bool = present_flat > 0
                    is_present = present_bool.to(dtype=torch.long)
                if (is_present == 0).any():
                    token = torch.where(is_present.unsqueeze(-1).bool(), token, miss_token)

            mod_emb = self.modality_embed(torch.tensor(i, device=device, dtype=torch.long))
            pres_emb = self.presence_embed(is_present)
            token = token + mod_emb.unsqueeze(0) + pres_emb
            tokens.append(token)
            presence_flags.append(is_present)

        # 组装为 [B, num_modalities, d]，再做一次旧式跨模态注意力。
        tokens = torch.stack(tokens, dim=1)
        presence_mask = torch.stack(presence_flags, dim=1)  # [B, num_modalities]
        presence_bool = presence_mask > 0
        n_active = presence_bool.sum(dim=1)  # [B]

        # key_padding_mask: True 表示忽略，False 表示参与注意力。
        key_padding_mask = ~presence_bool  # [B, num_modalities]

        tokens_attn = tokens
        valid_idx = n_active >= 1
        if valid_idx.any():
            attn_out, _ = self.cross_attn(
                tokens[valid_idx],
                tokens[valid_idx],
                tokens[valid_idx],
                key_padding_mask=key_padding_mask[valid_idx],
            )
            tokens_attn = tokens.clone()
            tokens_attn[valid_idx] = self.norm(tokens[valid_idx] + self.dropout_layer(attn_out))

        mask = presence_mask.float()  # [B, num_modalities]
        mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (tokens_attn * mask.unsqueeze(-1)).sum(dim=1) / mask_sum

        if (n_active <= 1).any():
            fast_out = tokens.mean(dim=1)
            for i in range(self.num_modalities):
                select = (n_active == 1) & presence_bool[:, i]
                if select.any():
                    fast_out[select] = tokens[select, i, :]
            pooled = pooled.clone()
            pooled[n_active <= 1] = self.norm(fast_out[n_active <= 1])

        return pooled


class StationAwareFusion(nn.Module):
    """兼容旧实验的站点感知融合模块。"""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 4,
        n_station_latents: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_station_latents = n_station_latents

        self.sat_cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.img_cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        self.station_latents = nn.Parameter(torch.randn(n_station_latents, d_model) * 0.02)
        self.station_pool_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )

        self.modality_embed = nn.Embedding(3, d_model)
        self.presence_embed = nn.Embedding(2, d_model)
        self.miss_tokens = nn.ParameterList(
            [nn.Parameter(torch.randn(d_model) * 0.02) for _ in range(3)]
        )

        self.final_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout_layer = nn.Dropout(dropout)

    def forward(
        self,
        sat_ctx: Optional[torch.Tensor],  # [B, d] or None
        sat_valid: Optional[torch.Tensor],  # [B] bool or None
        station_tokens: Optional[torch.Tensor],  # [B, T, d] or None
        station_mask: Optional[torch.Tensor],  # [B, T] float or None
        img_ctx: Optional[torch.Tensor],  # [B, d] or None
        img_valid: Optional[torch.Tensor],  # [B] bool or None
    ) -> torch.Tensor:
        """按旧式站点感知规则融合 sat / station / image 三路上下文。"""
        B, device, dtype = None, None, None
        for t in [sat_ctx, station_tokens, img_ctx]:
            if t is not None:
                if t.ndim == 2:
                    B, device, dtype = t.shape[0], t.device, t.dtype
                else:
                    B, device, dtype = t.shape[0], t.device, t.dtype
                break
        if B is None:
            raise ValueError("StationAwareFusion requires at least one non-None input")

        station_available = (
            station_tokens is not None and station_mask is not None and station_mask.sum() > 0
        )

        per_sample_station_valid = station_mask.sum(dim=1) > 0 if station_mask is not None else None

        # 旧路径一：卫星上下文查询站点 token。
        if sat_ctx is not None and station_available:
            station_key_mask = (station_mask <= 0) if station_mask is not None else None

            if per_sample_station_valid.all():
                enriched_sat_raw, _ = self.sat_cross_attn(
                    sat_ctx.unsqueeze(1),
                    station_tokens,
                    station_tokens,
                    key_padding_mask=station_key_mask,
                )
                enriched_sat = self.norm1(sat_ctx + self.dropout_layer(enriched_sat_raw.squeeze(1)))
            else:
                enriched_sat = sat_ctx.clone()
                if per_sample_station_valid.any():
                    valid_sat = sat_ctx[per_sample_station_valid].unsqueeze(1)
                    valid_tokens = station_tokens[per_sample_station_valid]
                    valid_mask = (
                        station_key_mask[per_sample_station_valid]
                        if station_key_mask is not None
                        else None
                    )
                    enriched_raw, _ = self.sat_cross_attn(
                        valid_sat,
                        valid_tokens,
                        valid_tokens,
                        key_padding_mask=valid_mask,
                    )
                    enriched_sat[per_sample_station_valid] = self.norm1(
                        sat_ctx[per_sample_station_valid]
                        + self.dropout_layer(enriched_raw.squeeze(1))
                    )
        elif sat_ctx is not None:
            enriched_sat = sat_ctx
        else:
            enriched_sat = None

        # 旧路径二：图像上下文查询站点 token。
        if img_ctx is not None and station_available:
            station_key_mask = (station_mask <= 0) if station_mask is not None else None

            if per_sample_station_valid.all():
                enriched_img_raw, _ = self.img_cross_attn(
                    img_ctx.unsqueeze(1),
                    station_tokens,
                    station_tokens,
                    key_padding_mask=station_key_mask,
                )
                enriched_img = self.norm1(img_ctx + self.dropout_layer(enriched_img_raw.squeeze(1)))
            else:
                enriched_img = img_ctx.clone()
                if per_sample_station_valid.any():
                    valid_img = img_ctx[per_sample_station_valid].unsqueeze(1)
                    valid_tokens = station_tokens[per_sample_station_valid]
                    valid_mask = (
                        station_key_mask[per_sample_station_valid]
                        if station_key_mask is not None
                        else None
                    )
                    enriched_raw, _ = self.img_cross_attn(
                        valid_img,
                        valid_tokens,
                        valid_tokens,
                        key_padding_mask=valid_mask,
                    )
                    enriched_img[per_sample_station_valid] = self.norm1(
                        img_ctx[per_sample_station_valid]
                        + self.dropout_layer(enriched_raw.squeeze(1))
                    )
        elif img_ctx is not None:
            enriched_img = img_ctx
        else:
            enriched_img = None

        if station_available:
            latents = self.station_latents.unsqueeze(0).expand(B, -1, -1)  # [B, n_latents, d]
            station_key_mask = (station_mask <= 0) if station_mask is not None else None

            per_sample_valid = station_mask.sum(dim=1) > 0  # [B] bool

            if per_sample_valid.all():
                station_pooled, _ = self.station_pool_attn(
                    latents,
                    station_tokens,
                    station_tokens,
                    key_padding_mask=station_key_mask,
                )
            else:
                station_pooled = latents.new_zeros(B, self.n_station_latents, self.d_model)
                if per_sample_valid.any():
                    valid_latents = latents[per_sample_valid]
                    valid_tokens = station_tokens[per_sample_valid]
                    valid_mask = (
                        station_key_mask[per_sample_valid] if station_key_mask is not None else None
                    )
                    valid_pooled, _ = self.station_pool_attn(
                        valid_latents,
                        valid_tokens,
                        valid_tokens,
                        key_padding_mask=valid_mask,
                    )
                    station_pooled[per_sample_valid] = valid_pooled

            station_ctx = station_pooled.mean(dim=1)  # [B, d]
            station_valid_agg = per_sample_valid
        else:
            station_ctx = None
            station_valid_agg = None

        ctx_list = [enriched_sat, station_ctx, enriched_img]
        valid_list = [sat_valid, station_valid_agg, img_valid]

        tokens = []
        presence_flags = []
        for i, (ctx, valid) in enumerate(zip(ctx_list, valid_list)):
            miss_token = (
                self.miss_tokens[i].to(device=device, dtype=dtype).unsqueeze(0).expand(B, -1)
            )
            if ctx is None:
                token = miss_token
                is_present = torch.zeros(B, device=device, dtype=torch.long)
            else:
                token = ctx
                if valid is None:
                    is_present = torch.ones(B, device=device, dtype=torch.long)
                else:
                    valid_flat = valid.view(-1).to(device=device)
                    is_present = (
                        (valid_flat > 0).long()
                        if valid_flat.dtype != torch.bool
                        else valid_flat.long()
                    )
                if (is_present == 0).any():
                    token = torch.where(is_present.unsqueeze(-1).bool(), token, miss_token)

            mod_emb = self.modality_embed(torch.tensor(i, device=device, dtype=torch.long))
            pres_emb = self.presence_embed(is_present)
            token = token + mod_emb.unsqueeze(0) + pres_emb
            tokens.append(token)
            presence_flags.append(is_present)

        # 最后再把三路旧上下文拼成 [B, 3, d] 做一次注意力聚合。
        tokens = torch.stack(tokens, dim=1)
        presence_mask = torch.stack(presence_flags, dim=1)
        presence_bool = presence_mask > 0
        n_active = presence_bool.sum(dim=1)

        tokens_attn = tokens
        valid_idx = n_active >= 1
        if valid_idx.any():
            key_padding_mask = ~presence_bool[valid_idx]
            attn_out, _ = self.final_attn(
                tokens[valid_idx],
                tokens[valid_idx],
                tokens[valid_idx],
                key_padding_mask=key_padding_mask,
            )
            tokens_attn = tokens.clone()
            tokens_attn[valid_idx] = self.norm2(tokens[valid_idx] + self.dropout_layer(attn_out))

        mask = presence_mask.float()
        mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (tokens_attn * mask.unsqueeze(-1)).sum(dim=1) / mask_sum

        if (n_active <= 1).any():
            fast_out = tokens.mean(dim=1)
            for i in range(3):
                select = (n_active == 1) & presence_bool[:, i]
                if select.any():
                    fast_out[select] = tokens[select, i, :]
            pooled = pooled.clone()
            pooled[n_active <= 1] = self.norm2(fast_out[n_active <= 1])

        return pooled


class StationQualityGate(nn.Module):
    """站点质量三档单调门控。

    该模块本身仍保留可学习参数形式，便于兼容旧 checkpoint；
    但在新主架构中会被显式冻结，只作为只读 quality tier -> gate 映射。
    """

    def __init__(
        self,
        init_low: float = 0.3,
        init_usable: float = 0.6,
        init_healthy: float = 0.95,
    ) -> None:
        super().__init__()

        def _clamp_prob(p: float) -> float:
            return float(min(max(p, 1e-4), 1.0 - 1e-4))

        def _logit(p: float) -> float:
            p = _clamp_prob(p)
            return math.log(p / (1.0 - p))

        def _inv_softplus(x: float) -> float:
            if x <= 0:
                return -20.0
            if x < 1e-4:
                return math.log(x)
            return math.log(math.exp(x) - 1.0)

        logit_low = _logit(init_low)
        logit_usable = _logit(init_usable)
        logit_healthy = _logit(init_healthy)

        delta1 = logit_healthy - logit_usable
        delta2 = logit_usable - logit_low

        # Keep historical parameter names for checkpoint compatibility.
        self.base = nn.Parameter(torch.tensor(logit_usable, dtype=torch.float32))
        self.delta1 = nn.Parameter(torch.tensor(_inv_softplus(delta1), dtype=torch.float32))
        self.delta2 = nn.Parameter(torch.tensor(_inv_softplus(delta2), dtype=torch.float32))

    def forward(self, tier_idx: torch.Tensor) -> torch.Tensor:
        # tier_idx: 0=low, 1=usable, 2=healthy
        tier_idx = tier_idx.clamp(min=0, max=2).long()
        l_usable = self.base
        l_healthy = self.base + F.softplus(self.delta1)
        l_low = self.base - F.softplus(self.delta2)
        gates = torch.sigmoid(torch.stack([l_low, l_usable, l_healthy], dim=0))
        return gates[tier_idx]

    def gate_anchor_values(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """返回 low/usable/healthy 三档 gate 值，供 quality estimator 生成先验目标。"""
        tier_idx = torch.arange(3, device=device, dtype=torch.long)
        return self.forward(tier_idx).to(dtype=dtype)


# ===== Current structured path =====
# 下列模块属于当前正式实验主路径：
# - Satellite 提供 plot-date temporal context / contextual base prior
# - Image 提供 sample-specific visual residual/detail
# - Station 只输出 detached 的上下文与只读时间记忆


class StationMemoryReadout(nn.Module):
    """只读时间记忆库读取器。

    Query 可以来自 view_tokens 或图像细节分支，Key/Value 来自 detach 后的 station token memory。
    它只读取 station 的趋势/质量记忆，不让 station 分支重新回到主预测竞争路径。
    """

    def __init__(
        self,
        *,
        query_dim: int,
        memory_dim: int,
        n_heads: int,
        dropout: float = 0.0,
        max_tokens: int = 0,
        use_trend_tokens: bool = True,
        use_quality_tokens: bool = True,
    ) -> None:
        super().__init__()
        self.query_dim = int(query_dim)
        self.memory_dim = int(memory_dim)
        self.max_tokens = int(max(max_tokens, 0))
        self.use_trend_tokens = bool(use_trend_tokens)
        self.use_quality_tokens = bool(use_quality_tokens)

        self.query_norm = nn.LayerNorm(self.query_dim)
        self.memory_norm = nn.LayerNorm(self.query_dim)
        self.memory_proj = (
            nn.Identity()
            if self.query_dim == self.memory_dim
            else nn.Linear(self.memory_dim, self.query_dim)
        )
        self.trend_attn = nn.MultiheadAttention(
            self.query_dim,
            num_heads=max(int(n_heads), 1),
            dropout=dropout,
            batch_first=True,
        )
        self.quality_attn = nn.MultiheadAttention(
            self.query_dim,
            num_heads=max(int(n_heads), 1),
            dropout=dropout,
            batch_first=True,
        )
        self.usage_gate = nn.Sequential(
            nn.Linear(self.query_dim, self.query_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.query_dim, 2),
        )
        self.delta_proj = nn.Sequential(
            nn.Linear(self.query_dim, self.query_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.query_dim, self.query_dim),
        )
        self.output_norm = nn.LayerNorm(self.query_dim)

    def _truncate_memory(
        self,
        tokens: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """按配置裁剪 station memory 长度，避免 token 数无限增长。"""
        if tokens is None or mask is None or self.max_tokens <= 0:
            return tokens, mask
        if int(tokens.shape[1]) <= self.max_tokens:
            return tokens, mask
        return tokens[:, -self.max_tokens :, :], mask[:, -self.max_tokens :]

    @staticmethod
    def _attn_stats(
        attn_weights: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
        ref: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """从注意力权重中提取稳定的 mean/max 诊断。"""
        if attn_weights is None:
            zero = ref.new_zeros(())
            return zero, zero
        weights = attn_weights.detach().float()
        if weights.dim() == 4:
            weights = weights.mean(dim=1)
        weights = weights.reshape(weights.shape[0], -1, weights.shape[-1])
        if mask is not None:
            keep = mask.to(device=weights.device, dtype=weights.dtype).unsqueeze(1)
            weights = weights * keep
        flat = weights.reshape(-1)
        if flat.numel() == 0:
            zero = ref.new_zeros(())
            return zero, zero
        flat = torch.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0)
        return flat.mean().to(device=ref.device), flat.max().to(device=ref.device)

    def _read_single_memory(
        self,
        *,
        attn: nn.MultiheadAttention,
        query: torch.Tensor,
        tokens: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """对单一路 station memory 做一次单向读取。"""
        if tokens is None or mask is None or int(tokens.shape[1]) == 0:
            return query.new_zeros((query.shape[0], self.query_dim)), None
        valid = mask.sum(dim=1) > 0
        if not valid.any():
            return query.new_zeros((query.shape[0], self.query_dim)), None

        tokens_proj = self.memory_proj(tokens)
        tokens_proj = self.memory_norm(tokens_proj)
        readout = query.new_zeros((query.shape[0], self.query_dim))
        attn_weights_full: Optional[torch.Tensor] = None
        key_padding_mask = mask <= 0.0
        if valid.all():
            out, attn_weights = attn(
                query.unsqueeze(1),
                tokens_proj,
                tokens_proj,
                key_padding_mask=key_padding_mask,
                need_weights=True,
                average_attn_weights=False,
            )
            readout = out.squeeze(1)
            attn_weights_full = attn_weights
        else:
            out, attn_weights = attn(
                query[valid].unsqueeze(1),
                tokens_proj[valid],
                tokens_proj[valid],
                key_padding_mask=key_padding_mask[valid],
                need_weights=True,
                average_attn_weights=False,
            )
            readout[valid] = out.squeeze(1)
            attn_weights_full = query.new_zeros(
                (
                    query.shape[0],
                    attn_weights.shape[1],
                    attn_weights.shape[2],
                    attn_weights.shape[3],
                )
            )
            attn_weights_full[valid] = attn_weights
        return readout, attn_weights_full

    @staticmethod
    def _expand_memory_for_sequence(
        tokens: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
        query_count: int,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """把 sample 级 station memory 扩展到每个 view token query。

        这样同一个 station memory 可以在 view_tokens 级别被逐视角读取，
        但 station 仍然只是只读 provider，不会变成 image encoder 本体的一部分。
        """
        if tokens is None or mask is None or query_count <= 1:
            return tokens, mask
        expanded_tokens = tokens.unsqueeze(1).expand(
            tokens.shape[0],
            query_count,
            tokens.shape[1],
            tokens.shape[2],
        )
        expanded_mask = mask.unsqueeze(1).expand(
            mask.shape[0],
            query_count,
            mask.shape[1],
        )
        return (
            expanded_tokens.reshape(
                tokens.shape[0] * query_count, tokens.shape[1], tokens.shape[2]
            ),
            expanded_mask.reshape(mask.shape[0] * query_count, mask.shape[1]),
        )

    def forward(
        self,
        query_feat: torch.Tensor,
        *,
        trend_tokens: Optional[torch.Tensor] = None,
        trend_mask: Optional[torch.Tensor] = None,
        quality_tokens: Optional[torch.Tensor] = None,
        quality_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """从 detach 后的 station memory 中检索信息，增强图像表达。

        - `view_tokens` 级读取更适合在多视角聚合前补足细节；
        - `img_exec_feat` 级读取保留给旧兼容/更晚期 summary readout。
        """
        query = self.query_norm(query_feat)
        if query.dim() not in (2, 3):
            raise ValueError(
                f"StationMemoryReadout expects 2D/3D query_feat, got shape={tuple(query.shape)}"
            )
        query_is_sequence = query.dim() == 3
        if query_is_sequence:
            batch_size = int(query.shape[0])
            query_count = int(query.shape[1])
            query_raw_flat = query_feat.reshape(batch_size * query_count, self.query_dim)
            query_flat = query.reshape(batch_size * query_count, self.query_dim)
        else:
            batch_size = int(query.shape[0])
            query_count = 1
            query_raw_flat = query_feat
            query_flat = query

        trend_tokens, trend_mask = self._truncate_memory(trend_tokens, trend_mask)
        quality_tokens, quality_mask = self._truncate_memory(quality_tokens, quality_mask)
        trend_tokens_query, trend_mask_query = self._expand_memory_for_sequence(
            trend_tokens,
            trend_mask,
            query_count,
        )
        quality_tokens_query, quality_mask_query = self._expand_memory_for_sequence(
            quality_tokens,
            quality_mask,
            query_count,
        )

        trend_readout = query_flat.new_zeros((query_flat.shape[0], self.query_dim))
        quality_readout = query_flat.new_zeros((query_flat.shape[0], self.query_dim))
        trend_attn = None
        quality_attn = None

        if self.use_trend_tokens:
            trend_readout, trend_attn = self._read_single_memory(
                attn=self.trend_attn,
                query=query_flat,
                tokens=trend_tokens_query,
                mask=trend_mask_query,
            )
        if self.use_quality_tokens:
            quality_readout, quality_attn = self._read_single_memory(
                attn=self.quality_attn,
                query=query_flat,
                tokens=quality_tokens_query,
                mask=quality_mask_query,
            )

        usage = torch.sigmoid(self.usage_gate(query_flat))
        trend_usage = (
            usage[:, :1] if self.use_trend_tokens else usage.new_zeros((usage.shape[0], 1))
        )
        quality_usage = (
            usage[:, 1:2] if self.use_quality_tokens else usage.new_zeros((usage.shape[0], 1))
        )

        delta = trend_usage * trend_readout + quality_usage * quality_readout
        has_memory = False
        if trend_mask_query is not None and bool((trend_mask_query.sum(dim=1) > 0).any().item()):
            has_memory = True
        if quality_mask_query is not None and bool(
            (quality_mask_query.sum(dim=1) > 0).any().item()
        ):
            has_memory = True
        if has_memory:
            delta = self.delta_proj(delta)
            out_flat = self.output_norm(query_raw_flat + delta)
        else:
            delta = query_flat.new_zeros(query_flat.shape)
            out_flat = query_raw_flat

        if query_is_sequence:
            out = out_flat.reshape(batch_size, query_count, self.query_dim)
            delta_norm = (
                delta.detach()
                .float()
                .reshape(batch_size, query_count, self.query_dim)
                .norm(dim=-1)
                .mean(dim=1)
                .mean()
                .to(device=query_feat.device)
            )
            trend_usage_sample = (
                trend_usage.squeeze(-1).reshape(batch_size, query_count).mean(dim=1)
            )
            quality_usage_sample = (
                quality_usage.squeeze(-1).reshape(batch_size, query_count).mean(dim=1)
            )
        else:
            out = out_flat
            delta_norm = delta.detach().float().norm(dim=-1).mean().to(device=query_feat.device)
            trend_usage_sample = trend_usage.squeeze(-1)
            quality_usage_sample = quality_usage.squeeze(-1)

        trend_attn_mean, trend_attn_max = self._attn_stats(trend_attn, trend_mask_query, query_flat)
        quality_attn_mean, quality_attn_max = self._attn_stats(
            quality_attn, quality_mask_query, query_flat
        )
        attn_mean = 0.5 * (trend_attn_mean + quality_attn_mean)
        attn_max = torch.maximum(trend_attn_max, quality_attn_max)

        diagnostics = {
            "station_memory_attn_mean": attn_mean,
            "station_memory_attn_max": attn_max,
            "station_memory_delta_norm": delta_norm,
            # ?? sample-level usage ?????? usage ?????
            "trend_memory_usage_sample": trend_usage_sample,
            "quality_memory_usage_sample": quality_usage_sample,
            "trend_memory_usage": trend_usage.detach().float().mean().to(device=query_feat.device),
            "quality_memory_usage": quality_usage.detach()
            .float()
            .mean()
            .to(device=query_feat.device),
        }
        return out, diagnostics


class LocalResidualScaleHead(nn.Module):
    """样本级 residual 释放因子。

    该模块只读取图像细节特征，用于决定当前样本允许释放多少 residual。
    它不替代卫星给出的全局约束，而是和 global scale 相乘形成双因子 scale。
    """

    def __init__(
        self,
        *,
        in_dim: int,
        out_dim: int,
        hidden: Optional[int] = None,
        activation: str = "sigmoid",
        dropout: float = 0.0,
        init_value: float = 1.0,
        min_value: float = 0.5,
        max_value: float = 1.5,
    ) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.activation = str(activation).strip().lower()
        self.min_value = float(min_value)
        self.max_value = float(max(max_value, self.min_value + 1e-4))
        hidden_dim = hidden or in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.out_dim),
        )
        self._init_bias(init_value)

    def _init_bias(self, init_value: float) -> None:
        """把初始 local scale 调整到稳定的 1 附近，避免训练初期过强放大。"""
        last_linear = self.net[-1]
        if not isinstance(last_linear, nn.Linear) or last_linear.bias is None:
            return
        init_value = float(min(max(init_value, self.min_value), self.max_value))
        if self.activation == "sigmoid":
            ratio = (init_value - self.min_value) / max(self.max_value - self.min_value, 1e-6)
            ratio = min(max(ratio, 1e-4), 1.0 - 1e-4)
            bias = math.log(ratio / (1.0 - ratio))
        elif self.activation == "softplus":
            bias = math.log(math.expm1(max(init_value, 1e-4)))
        else:
            bias = math.log(max(init_value, 1e-4))
        nn.init.constant_(last_linear.bias, bias)

    def forward(self, img_detail_feat: torch.Tensor) -> torch.Tensor:
        """根据图像细节特征生成稳定的正值 local scale。"""
        raw = self.net(img_detail_feat)
        if self.activation == "softplus":
            scale = F.softplus(raw)
            scale = torch.clamp(scale, min=0.0, max=self.max_value)
        elif self.activation == "exp":
            scale = torch.exp(raw.clamp(min=-4.0, max=2.0))
            scale = torch.clamp(scale, min=self.min_value, max=self.max_value)
        else:
            scale = self.min_value + (self.max_value - self.min_value) * torch.sigmoid(raw)
        return scale


class StationQualityEstimator(nn.Module):
    """Station 质量估计器。

    输入只来自 detach 后的 station 质量摘要，因此主任务不会通过输入回流到 station 主分支。
    同时，主路径使用的 learned gate 会再次 detach，确保该估计器只由辅助损失训练。
    """

    def __init__(
        self,
        *,
        context_dim: int,
        hidden: Optional[int] = None,
        dropout: float = 0.0,
        num_tiers: int = 3,
        max_residual: float = 0.12,
        gate_mode: str = "delta",
    ) -> None:
        super().__init__()
        hidden_dim = hidden or context_dim
        input_dim = int(context_dim + 7)
        self.gate_mode = str(gate_mode).strip().lower()
        if self.gate_mode not in {"delta", "absolute"}:
            self.gate_mode = "delta"
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.logits_head = nn.Linear(hidden_dim, int(num_tiers))
        self.max_residual = float(max(max_residual, 0.0))
        if self.gate_mode == "delta":
            self.delta_head = nn.Linear(hidden_dim, 1)
            self.gate_head = None
        else:
            self.delta_head = None
            self.gate_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        *,
        quality_context: torch.Tensor,
        quality_energy: torch.Tensor,
        valid_ratio: torch.Tensor,
        static_gate: torch.Tensor,
        recent_days_norm: torch.Tensor,
        last_delta_norm: torch.Tensor,
        observed_mask: torch.Tensor,
        quality_tier_norm: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """输出可学习 gate 及其辅助监督头。"""
        features = torch.cat(
            [
                quality_context,
                quality_energy.unsqueeze(-1),
                valid_ratio.unsqueeze(-1),
                static_gate.unsqueeze(-1),
                recent_days_norm.unsqueeze(-1),
                last_delta_norm.unsqueeze(-1),
                observed_mask.unsqueeze(-1),
                quality_tier_norm.unsqueeze(-1),
            ],
            dim=-1,
        )
        hidden = self.trunk(features)
        quality_logits = self.logits_head(hidden)
        if self.gate_mode == "absolute":
            learned_gate = torch.sigmoid(self.gate_head(hidden)).squeeze(-1)
            gate_delta = learned_gate - static_gate
        else:
            gate_delta = torch.tanh(self.delta_head(hidden)).squeeze(-1) * self.max_residual
            learned_gate = (static_gate + gate_delta).clamp(0.0, 1.0)
        quality_score = learned_gate
        return {
            "quality_logits": quality_logits,
            "quality_score": quality_score,
            "learned_quality_gate": learned_gate,
            "quality_gate_delta": gate_delta,
        }


class StationTrendAuxHead(nn.Module):
    """Station ????????

    ??????????????????? station_trend_ctx?
    ?????? G ??????????????? detached ???
    """

    def __init__(
        self,
        *,
        context_dim: int,
        out_dim: int = 2,
        hidden: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = hidden or context_dim
        self.head = nn.Sequential(
            nn.Linear(int(context_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_dim), int(out_dim)),
        )

    def forward(self, station_trend_ctx: torch.Tensor) -> torch.Tensor:
        return self.head(station_trend_ctx)


class UnifiedHead(nn.Module):
    """仅为兼容旧实验保留的 unified 预测头。

    当前 structured path 可能使用 `pred = context_pred + visual_refinement`，
    因此该模块只允许在 legacy 路径中使用。
    """

    def __init__(
        self,
        d_model: int,
        task_type: str,
        num_classes: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.task_type = task_type

        if task_type == "regression":
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
        elif task_type == "classification":
            self.head = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, num_classes),
            )
        elif task_type == "hurdle":
            self.head_z = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
            self.head_pos = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, 1),
            )
        else:
            raise ValueError(f"Unknown task_type: {task_type}")

    def forward(self, context: torch.Tensor):
        if self.task_type == "hurdle":
            return (self.head_z(context).squeeze(-1), self.head_pos(context).squeeze(-1))
        return self.head(context).squeeze(-1)


class FiLM(nn.Module):
    def __init__(self, d_model: int, hidden: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = hidden or d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model * 2),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        gamma_beta = self.mlp(context)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        return x * (1.0 + gamma) + beta


class SatelliteConditionBlock(nn.Module):
    """卫星状态条件块。

    该模块只接受 detach 后的 station context 做轻量调制，不把 station 拉入主融合。
    Satellite 仍然保留自己的主状态表达，station 只提供趋势/质量侧条件。
    """

    def __init__(self, d_model: int, hidden: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = hidden or d_model
        self.input_norm = nn.LayerNorm(d_model)
        self.trend_film = FiLM(d_model, hidden=hidden_dim, dropout=dropout)
        self.quality_gate = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.quality_bias = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        sat_state: torch.Tensor,
        trend_context: Optional[torch.Tensor] = None,
        quality_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """对卫星状态做条件调制，但不改变其“主干由卫星承担”的语义。"""
        out = self.input_norm(sat_state)
        if trend_context is not None:
            out = self.trend_film(out, trend_context)
        if quality_context is not None:
            gate = torch.sigmoid(self.quality_gate(quality_context))
            bias = self.quality_bias(quality_context)
            out = out * (1.0 + gate) + bias
        return self.output_norm(out)


class _SatelliteCrossAttentionRefinementBranch(nn.Module):
    """Satellite 外挂补全分支。

    该分支只在 encoder 之后做 cross-attention，不允许把跨模态信息提前灌回单模态 encoder 本体。
    """

    def __init__(
        self,
        *,
        query_dim: int,
        memory_dim: int,
        gate_context_dim: int,
        n_heads: int,
        dropout: float = 0.0,
        gate_hidden: Optional[int] = None,
    ) -> None:
        super().__init__()
        hidden_dim = gate_hidden or query_dim
        self.query_norm = nn.LayerNorm(query_dim)
        self.memory_norm = nn.LayerNorm(memory_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=query_dim,
            num_heads=max(int(n_heads), 1),
            dropout=float(dropout),
            batch_first=True,
            kdim=memory_dim,
            vdim=memory_dim,
        )
        self.delta_proj = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(query_dim, query_dim),
        )
        self.delta_norm = nn.LayerNorm(query_dim)
        gate_in_dim = query_dim + max(int(gate_context_dim), 0)
        self.gate_mlp = nn.Sequential(
            nn.Linear(gate_in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        *,
        query_context: torch.Tensor,
        memory_tokens: Optional[torch.Tensor],
        memory_mask: Optional[torch.Tensor],
        gate_context: Optional[torch.Tensor] = None,
        query_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch_size = int(query_context.shape[0])
        delta = query_context.new_zeros(query_context.shape)
        gate = query_context.new_zeros((batch_size,))
        token_count = (
            int(memory_tokens.shape[1])
            if torch.is_tensor(memory_tokens) and memory_tokens.dim() >= 2
            else 0
        )
        attn_weights = query_context.new_zeros((batch_size, token_count))
        if (
            memory_tokens is None
            or memory_mask is None
            or memory_tokens.numel() == 0
            or memory_mask.numel() == 0
        ):
            return {
                "delta": delta,
                "gate": gate,
                "attn_weights": attn_weights,
            }

        sample_has_memory = memory_mask.sum(dim=1) > 0.0
        if query_valid is None:
            active = sample_has_memory
        else:
            active = query_valid.bool() & sample_has_memory
        if not bool(active.any().item()):
            return {
                "delta": delta,
                "gate": gate,
                "attn_weights": attn_weights,
            }

        query_seq = self.query_norm(query_context[active]).unsqueeze(1)
        memory_seq = self.memory_norm(memory_tokens[active])
        key_padding_mask = memory_mask[active] <= 0.0
        attn_out, attn = self.cross_attn(
            query_seq,
            memory_seq,
            memory_seq,
            key_padding_mask=key_padding_mask,
            need_weights=True,
        )
        active_delta = self.delta_norm(self.delta_proj(attn_out.squeeze(1)))
        if gate_context is not None:
            gate_input = torch.cat([query_context[active], gate_context[active]], dim=-1)
        else:
            gate_input = query_context[active]
        active_gate = torch.sigmoid(self.gate_mlp(gate_input)).squeeze(-1)

        delta[active] = active_delta
        gate[active] = active_gate
        if torch.is_tensor(attn):
            if attn.dim() == 3:
                attn = attn.squeeze(1)
            attn_weights[active] = attn
        return {
            "delta": delta,
            "gate": gate,
            "attn_weights": attn_weights,
        }


class SatelliteRefinementFromImage(nn.Module):
    """让 Satellite 主动读取 image 的多视角 token。

    关键语义：
    - query 固定来自纯 satellite 主状态；
    - 真正的内容读取必须来自 view_tokens，而不是退化成 pooled image feat；
    - pooled image feat 只用于算每样本 gate。
    """

    def __init__(
        self,
        *,
        sat_dim: int,
        image_dim: int,
        n_heads: int,
        dropout: float = 0.0,
        gate_hidden: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.branch = _SatelliteCrossAttentionRefinementBranch(
            query_dim=sat_dim,
            memory_dim=image_dim,
            gate_context_dim=image_dim,
            n_heads=n_heads,
            dropout=dropout,
            gate_hidden=gate_hidden,
        )

    def forward(
        self,
        *,
        sat_core_ctx: torch.Tensor,
        view_tokens: Optional[torch.Tensor],
        view_mask: Optional[torch.Tensor],
        img_core_feat_ctx: Optional[torch.Tensor],
        sat_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        branch_out = self.branch(
            query_context=sat_core_ctx,
            memory_tokens=view_tokens,
            memory_mask=view_mask,
            gate_context=img_core_feat_ctx,
            query_valid=sat_valid,
        )
        delta_sat_img = branch_out["delta"]
        gate_img = branch_out["gate"]
        sat_refined_img = sat_core_ctx + gate_img.unsqueeze(-1) * delta_sat_img
        return {
            "delta_sat_img": delta_sat_img,
            "gate_img": gate_img,
            "sat_refined_img": sat_refined_img,
            "attn_weights": branch_out["attn_weights"],
        }


class SatelliteRefinementFromStationMemory(nn.Module):
    """让 detached station token memory 补 Satellite 表征缺口。

    trend / quality 必须分开读；station 仍是只读 provider，不重新回到主预测竞争路径。
    """

    def __init__(
        self,
        *,
        sat_dim: int,
        station_dim: int,
        n_heads: int,
        dropout: float = 0.0,
        gate_hidden: Optional[int] = None,
        use_trend_tokens: bool = True,
        use_quality_tokens: bool = True,
    ) -> None:
        super().__init__()
        self.use_trend_tokens = bool(use_trend_tokens)
        self.use_quality_tokens = bool(use_quality_tokens)
        self.trend_branch = (
            _SatelliteCrossAttentionRefinementBranch(
                query_dim=sat_dim,
                memory_dim=station_dim,
                gate_context_dim=sat_dim,
                n_heads=n_heads,
                dropout=dropout,
                gate_hidden=gate_hidden,
            )
            if self.use_trend_tokens
            else None
        )
        self.quality_branch = (
            _SatelliteCrossAttentionRefinementBranch(
                query_dim=sat_dim,
                memory_dim=station_dim,
                gate_context_dim=sat_dim,
                n_heads=n_heads,
                dropout=dropout,
                gate_hidden=gate_hidden,
            )
            if self.use_quality_tokens
            else None
        )

    def forward(
        self,
        *,
        sat_core_ctx: torch.Tensor,
        trend_tokens: Optional[torch.Tensor],
        trend_mask: Optional[torch.Tensor],
        quality_tokens: Optional[torch.Tensor],
        quality_mask: Optional[torch.Tensor],
        trend_gate_context: Optional[torch.Tensor],
        quality_gate_context: Optional[torch.Tensor],
        sat_valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        batch_size = int(sat_core_ctx.shape[0])
        zero_delta = sat_core_ctx.new_zeros(sat_core_ctx.shape)
        zero_gate = sat_core_ctx.new_zeros((batch_size,))
        zero_trend_attn = sat_core_ctx.new_zeros(
            (batch_size, int(trend_tokens.shape[1]))
            if torch.is_tensor(trend_tokens)
            else (batch_size, 0)
        )
        zero_quality_attn = sat_core_ctx.new_zeros(
            (batch_size, int(quality_tokens.shape[1]))
            if torch.is_tensor(quality_tokens)
            else (batch_size, 0)
        )

        if self.trend_branch is not None:
            trend_out = self.trend_branch(
                query_context=sat_core_ctx,
                memory_tokens=trend_tokens,
                memory_mask=trend_mask,
                gate_context=trend_gate_context,
                query_valid=sat_valid,
            )
        else:
            trend_out = {
                "delta": zero_delta,
                "gate": zero_gate,
                "attn_weights": zero_trend_attn,
            }

        if self.quality_branch is not None:
            quality_out = self.quality_branch(
                query_context=sat_core_ctx,
                memory_tokens=quality_tokens,
                memory_mask=quality_mask,
                gate_context=quality_gate_context,
                query_valid=sat_valid,
            )
        else:
            quality_out = {
                "delta": zero_delta,
                "gate": zero_gate,
                "attn_weights": zero_quality_attn,
            }

        return {
            "delta_sat_sta_trend": trend_out["delta"],
            "gate_sta_trend": trend_out["gate"],
            "attn_weights_trend": trend_out["attn_weights"],
            "delta_sat_sta_quality": quality_out["delta"],
            "gate_sta_quality": quality_out["gate"],
            "attn_weights_quality": quality_out["attn_weights"],
        }


class ImageDetailConditionBlock(nn.Module):
    """图像细节条件块。

    图像分支负责样本级/rep 级差异，因此这里允许使用：
    1. 卫星状态上下文；
    2. detach 后的 station 趋势上下文；
    3. detach 后的 station 质量上下文。

    这些条件都只是辅助图像细节表达，不替代图像主干本身。
    """

    def __init__(
        self,
        img_dim: int,
        context_dim: int,
        hidden: Optional[int] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        hidden_dim = hidden or img_dim
        self.input_norm = nn.LayerNorm(img_dim)
        self.trend_to_img = nn.Linear(context_dim, img_dim)
        self.sat_gate = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, img_dim),
        )
        self.quality_gate = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, img_dim),
        )
        self.output_proj = nn.Sequential(
            nn.Linear(img_dim, img_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(img_dim)

    def forward(
        self,
        img_feat: torch.Tensor,
        sat_context: Optional[torch.Tensor] = None,
        trend_context: Optional[torch.Tensor] = None,
        quality_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """构造样本级细节特征，保持 residual 的主体来自图像。"""
        out = self.input_norm(img_feat)
        if trend_context is not None:
            out = out + self.trend_to_img(trend_context)
        if sat_context is not None:
            out = out * (1.0 + torch.sigmoid(self.sat_gate(sat_context)))
        if quality_context is not None:
            out = out * (1.0 + torch.sigmoid(self.quality_gate(quality_context)))
        return self.output_norm(self.output_proj(out))


class ResidualScaleHead(nn.Module):
    """全局 residual scale 头。

    residual 的主体来自 image branch，但其全局可放大量仍由卫星状态决定。
    可选地接入 detach 后的 station quality context，用于“观测质量修正”。
    """

    def __init__(
        self,
        *,
        state_dim: int,
        out_dim: int,
        mode: str = "learned",
        quality_dim: int = 0,
        trend_dim: int = 0,
        hidden: Optional[int] = None,
        dropout: float = 0.0,
        init_value: float = 1.0,
        max_value: float = 8.0,
    ) -> None:
        super().__init__()
        self.mode = str(mode).strip().lower()
        if self.mode not in {"none", "fixed", "learned", "mlp"}:
            self.mode = "learned"
        self.out_dim = int(out_dim)
        self.max_value = float(max_value)
        self.quality_dim = int(max(quality_dim, 0))
        self.trend_dim = int(max(trend_dim, 0))
        self.input_dim = int(state_dim + self.quality_dim + self.trend_dim)

        init_value = max(float(init_value), 1e-4)
        self._softplus_bias = float(math.log(math.expm1(init_value)))

        if self.mode == "fixed":
            fixed = torch.full((self.out_dim,), init_value, dtype=torch.float32)
            self.register_buffer("fixed_scale", fixed)
            self.scale_net = None
        elif self.mode in {"learned", "mlp"}:
            hidden_dim = hidden or state_dim
            if self.mode == "mlp":
                self.scale_net = nn.Sequential(
                    nn.Linear(self.input_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, self.out_dim),
                )
            else:
                self.scale_net = nn.Linear(self.input_dim, self.out_dim)
            self._init_last_bias(self.scale_net, self._softplus_bias)
            self.register_buffer("fixed_scale", None)
        else:
            self.scale_net = None
            self.register_buffer("fixed_scale", None)

    @staticmethod
    def _init_last_bias(module: nn.Module, bias_value: float) -> None:
        """把最后一层偏置初始化到指定值，便于稳定启动 residual scale。"""
        last_linear: Optional[nn.Linear] = None
        if isinstance(module, nn.Linear):
            last_linear = module
        elif isinstance(module, nn.Sequential):
            for sub_module in reversed(module):
                if isinstance(sub_module, nn.Linear):
                    last_linear = sub_module
                    break
        if last_linear is not None and last_linear.bias is not None:
            nn.init.constant_(last_linear.bias, bias_value)

    def forward(
        self,
        state_context: torch.Tensor,
        quality_context: Optional[torch.Tensor] = None,
        trend_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """根据卫星状态与质量侧条件生成正值 residual scale。"""
        if self.mode == "none":
            scale = state_context.new_ones((state_context.shape[0], self.out_dim))
        elif self.mode == "fixed":
            scale = self.fixed_scale.to(device=state_context.device, dtype=state_context.dtype)
            scale = scale.unsqueeze(0).expand(state_context.shape[0], -1)
        else:
            chunks = [state_context]
            if self.quality_dim > 0:
                if quality_context is None:
                    quality_context = state_context.new_zeros(
                        (state_context.shape[0], self.quality_dim)
                    )
                chunks.append(quality_context)
            if self.trend_dim > 0:
                if trend_context is None:
                    trend_context = state_context.new_zeros(
                        (state_context.shape[0], self.trend_dim)
                    )
                chunks.append(trend_context)
            scale_input = torch.cat(chunks, dim=-1) if len(chunks) > 1 else chunks[0]
            raw_scale = self.scale_net(scale_input)
            scale = F.softplus(raw_scale)

        if self.max_value > 0.0:
            scale = torch.clamp(scale, min=0.0, max=self.max_value)
        else:
            scale = torch.clamp(scale, min=0.0)
        return scale


class Gv2FrameQualityHead(nn.Module):
    """Estimate frame usability from visual tokens plus hour/light metadata."""

    def __init__(self, d_model: int, hidden: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = int(hidden or d_model)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model + 2),
            nn.Linear(d_model + 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, visual_token: torch.Tensor, hour_feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(torch.cat([visual_token, hour_feat], dim=-1))).squeeze(-1)


class Gv2ConfidenceHead(nn.Module):
    """Estimate sample-level confidence for the G visual state."""

    def __init__(self, d_model: int, hidden: Optional[int] = None, dropout: float = 0.0) -> None:
        super().__init__()
        hidden_dim = int(hidden or d_model)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model + 4),
            nn.Linear(d_model + 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor, coverage_feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(torch.cat([state, coverage_feat], dim=-1))).squeeze(-1)


class RiceRoleNet(nn.Module):
    """主模型：RiceRoleNet。

    新主路径采用 sample-level 语义：satellite/station 提供 context，
    smartphone multi-view image 提供 sample-specific detail。任何 base 都是
    contextual base / background prior，不是 final group-level prediction。
    """

    def __init__(self, cfg: Dict) -> None:
        super().__init__()
        model_cfg = cfg["model"]
        legacy_cfg = cfg.get("legacy", {}) or {}
        legacy_model_cfg = legacy_cfg.get("model", {}) or {}
        self.task_type = cfg["task_type"]
        self.num_classes = int(cfg.get("num_classes", 1))
        self.modalities = cfg.get("modalities", {"image": True, "satellite": True, "station": True})
        satellite_data_cfg = cfg.get("satellite", {}) or {}
        station_runtime_cfg = cfg.get("station", {}) or {}
        self.satellite_input_unit = (
            str(satellite_data_cfg.get("input_unit", "sample")).strip().lower()
        )
        self.station_input_unit = (
            str(station_runtime_cfg.get("input_unit", "sample")).strip().lower()
        )
        self._enable_satellite = bool(self.modalities.get("satellite", True))
        fusion_strategy_raw = model_cfg.get(
            "fusion_strategy",
            model_cfg.get(
                "integration_strategy", model_cfg.get("station_role_strategy", "role_aware")
            ),
        )
        self.fusion_strategy = (
            str(fusion_strategy_raw or "role_aware").strip().lower().replace("-", "_")
        )
        fusion_strategy_aliases = {
            "roleaware": "role_aware",
            "provider": "role_aware",
            "provider_only": "role_aware",
            "equal": "symmetric",
            "equal_fusion": "symmetric",
            "parallel": "parallel_g",
        }
        self.fusion_strategy = fusion_strategy_aliases.get(
            self.fusion_strategy,
            self.fusion_strategy,
        )
        if self.fusion_strategy not in {"role_aware", "concat", "symmetric", "parallel_g"}:
            raise ValueError(
                "model.fusion_strategy must be one of: role_aware, concat, symmetric, parallel_g"
            )

        d_model = int(model_cfg.get("d_model", 256))
        dropout = float(model_cfg.get("dropout", 0.1))

        station_images_cfg = cfg.get("station_images", {}) or {}
        self.station_window_days = int(station_images_cfg.get("window_days", 60) or 60)
        self.station_max_days = int(station_images_cfg.get("max_days", 60) or 60)
        self.station_frames_per_day = int(station_images_cfg.get("frames_per_day", 1) or 1)
        self.station_aggregate_per_day = bool(station_images_cfg.get("aggregate_per_day", False))
        # legacy 配置兼容项：当前 structured 主路径不会读取该开关，
        # 只保留给历史实验回放时的旧脚本配置。
        self.enable_station_ctx_scale_legacy = bool(
            legacy_model_cfg.get(
                "enable_station_ctx_scale",
                model_cfg.get("enable_station_ctx_scale", True),
            )
        )

        image_cfg = model_cfg["image"]
        self.img_d = int(model_cfg.get("img_d_model", d_model))
        self._enable_image = bool(self.modalities.get("image", True))

        if self._enable_image:
            self.image_backbone = ImageBackbone(
                name=str(image_cfg.get("backbone", "resnet18")),
                pretrained=bool(image_cfg.get("pretrained", False)),
                freeze=bool(image_cfg.get("freeze_backbone", True)),
                weights_url=image_cfg.get("weights_url") or None,
                download_retries=int(image_cfg.get("download_retries", 2) or 2),
                allow_insecure_download=bool(image_cfg.get("allow_insecure_download", False)),
                pretrained_required=bool(image_cfg.get("pretrained_required", False)),
            )
            self.image_view_proj = nn.Linear(self.image_backbone.out_dim, self.img_d)
        else:
            self.image_backbone = None
            self.image_view_proj = None
        self.image_proj = nn.Identity()

        self.view_encoding = str(image_cfg.get("view_encoding", "none")).lower()
        self.view_angles_source = str(image_cfg.get("view_angles_source", "path_cols")).lower()
        path_cols = list(
            image_cfg.get(
                "path_cols",
            )
        )
        cfg_angles = image_cfg.get("view_angles_deg")
        if self._enable_image:
            if self.view_angles_source == "path_cols":
                if not path_cols:
                    raise ValueError("view_angles_source=path_cols but path_cols is empty")
                inferred = self._infer_view_angles_from_path_cols(path_cols)
                if cfg_angles is not None:
                    cfg_list = [float(v) for v in cfg_angles]
                    if len(cfg_list) != len(inferred) or any(
                        abs(a - b) > 1e-6 for a, b in zip(cfg_list, inferred)
                    ):
                        raise ValueError(
                            "view_angles_deg and path_cols inferred angles mismatch: "
                            f"path_cols={path_cols} inferred={inferred} cfg={cfg_list}"
                        )
                self.view_angles_deg = inferred
            elif self.view_angles_source == "config":
                if not cfg_angles:
                    raise ValueError(
                        "view_angles_source=config 时必须显式提供 model.image.view_angles_deg"
                    )
                self.view_angles_deg = [float(v) for v in cfg_angles]
            else:
                raise ValueError(f"Unknown view_angles_source: {self.view_angles_source}")
        else:
            self.view_angles_deg = (
                [float(v) for v in cfg_angles] if cfg_angles else [0.0, 25.0, 50.0, 75.0]
            )

        self.view_embed_init_std = float(image_cfg.get("view_embed_init_std", 0.02))
        self.view_embed_dim = int(self.img_d)
        self.view_embed = None
        self.view_angle_fc = None
        self.view_pooling = str(image_cfg.get("view_pooling", "mean")).lower()
        self.view_attn_hidden_dim = int(image_cfg.get("view_attn_hidden_dim", 0))
        self.view_attn = None
        self.view_ctx_q = None
        self.view_ctx_k = None
        self.view_ctx_sat_q = None
        self.view_dropout_p = float(image_cfg.get("view_dropout_p", 0.0))

        self.use_cross_view = bool(image_cfg.get("use_cross_view", False)) and self._enable_image
        self.cross_view_layers = int(image_cfg.get("cross_view_layers", 1))
        self.cross_view_heads = int(image_cfg.get("cross_view_heads", 4))
        if self.use_cross_view:
            if self.view_embed_dim % self.cross_view_heads != 0:
                raise ValueError(
                    f"cross_view_heads must divide img_d (img_d={self.view_embed_dim}, "
                    f"heads={self.cross_view_heads})"
                )
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=self.view_embed_dim,
                nhead=self.cross_view_heads,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.cross_view_encoder = nn.TransformerEncoder(
                encoder_layer,
                num_layers=self.cross_view_layers,
                enable_nested_tensor=False,
            )
        else:
            self.cross_view_encoder = None

        if self._enable_image:
            if self.view_pooling == "attn":
                hidden_dim = self.view_attn_hidden_dim
                if hidden_dim > 0:
                    self.view_attn = nn.Sequential(
                        nn.Linear(self.view_embed_dim, hidden_dim),
                        nn.GELU(),
                        nn.Linear(hidden_dim, 1),
                    )
                else:
                    self.view_attn = nn.Linear(self.view_embed_dim, 1)
            elif self.view_pooling == "attn_ctx":
                self.view_ctx_q = nn.Linear(self.view_embed_dim, self.view_embed_dim)
                self.view_ctx_k = nn.Linear(self.view_embed_dim, self.view_embed_dim)
            elif self.view_pooling != "mean":
                raise ValueError(f"Unknown view_pooling: {self.view_pooling}")

            view_count = self._resolve_view_count(image_cfg)
            if self.view_encoding == "index":
                if view_count <= 0:
                    raise ValueError("view_encoding=index requires view count")
                self.view_embed = nn.Embedding(view_count, self.view_embed_dim)
                nn.init.normal_(self.view_embed.weight, mean=0.0, std=self.view_embed_init_std)
            elif self.view_encoding == "angle":
                if view_count <= 0:
                    raise ValueError("view_encoding=angle requires view count")
                if len(self.view_angles_deg) != view_count:
                    raise ValueError("view_angles_deg length mismatch with path_cols")
                angle_rad = (
                    torch.tensor(self.view_angles_deg, dtype=torch.float32) * math.pi / 180.0
                )
                angle_feat = torch.stack([torch.sin(angle_rad), torch.cos(angle_rad)], dim=1)
                self.register_buffer("view_angle_feat", angle_feat, persistent=False)
                self.view_angle_fc = nn.Linear(2, self.view_embed_dim)
                nn.init.normal_(self.view_angle_fc.weight, mean=0.0, std=self.view_embed_init_std)
                if self.view_angle_fc.bias is not None:
                    nn.init.zeros_(self.view_angle_fc.bias)
            elif self.view_encoding != "none":
                raise ValueError(f"Unknown view_encoding: {self.view_encoding}")

        sat_data_cfg = satellite_data_cfg
        tab_cfg = sat_data_cfg.get("tabular", {}) or {}
        numeric_cols = list(tab_cfg.get("numeric_cols") or [])
        categorical_cols = list(tab_cfg.get("categorical_cols") or [])
        num_dim = int(tab_cfg.get("num_dim", len(numeric_cols) * 2))
        cat_cardinalities = tab_cfg.get("cat_cardinalities") or [2] * len(categorical_cols)

        good_cfg = (model_cfg.get("satellite_good", {}) or {}).get("tabresnet", {}) or {}
        tab_d = int(good_cfg.get("d_model", 160))
        n_blocks = int(good_cfg.get("n_blocks", 2))
        tab_dropout = float(good_cfg.get("dropout", 0.45))
        tab_resid_scale = float(good_cfg.get("residual_scale", 0.4))
        cat_embed_dim = int(good_cfg.get("cat_embed_dim", 12))

        self.sat_tab_num_dim = int(num_dim)
        self.sat_tab_cat_dim = int(len(categorical_cols))
        self.sat_tab_cat_cardinalities = [int(v) for v in cat_cardinalities]
        self.sat_tab_d = int(tab_d)
        self.sat_tab_encoder = SatTabResNetEncoder(
            num_dim=self.sat_tab_num_dim,
            cat_cardinalities=self.sat_tab_cat_cardinalities,
            cat_embed_dim=cat_embed_dim,
            d_model=self.sat_tab_d,
            n_blocks=n_blocks,
            dropout=tab_dropout,
            residual_scale=tab_resid_scale,
        )

        station_cfg = model_cfg.get("station", {})
        g_v2_cfg = model_cfg.get("g_v2", {}) or {}
        if "enabled" in g_v2_cfg and not bool(g_v2_cfg.get("enabled", True)):
            warnings.warn(
                "model.g_v2.enabled=false is no longer supported; the station branch "
                "always uses G-v2.",
                UserWarning,
                stacklevel=2,
            )
        self.station_g_v2_enabled = True
        self.g_v2_recency_tau_days = float(
            max(float(g_v2_cfg.get("recency_tau_days", station_cfg.get("window_days", 30))), 1.0)
        )
        self.g_v2_quality_hidden = int(
            g_v2_cfg.get("quality_hidden", station_cfg.get("d_model", d_model))
        )
        self.g_v2_confidence_hidden = int(
            g_v2_cfg.get("confidence_hidden", station_cfg.get("d_model", d_model))
        )
        self.g_v2_aux_head_enabled = bool(g_v2_cfg.get("aux_head_enabled", True))
        self.g_v2_use_hour_for_quality = bool(g_v2_cfg.get("use_hour_for_quality", False))
        self.station_d = int(station_cfg.get("d_model", d_model))
        station_temporal_encoder_raw = station_cfg.get("temporal_encoder", "transformer")
        if station_temporal_encoder_raw is None:
            station_temporal_encoder_raw = "transformer"
        self.station_temporal_encoder = str(station_temporal_encoder_raw).strip().lower()
        if self.station_temporal_encoder not in {"transformer", "gru"}:
            raise ValueError("model.station.temporal_encoder must be one of: transformer, gru")
        station_hier_cfg = model_cfg.get("station_hier", {}) or {}
        # 站点层级分支主名改为 quality；旧 resid_* 配置仅作为兼容别名读取。
        station_quality_temporal_encoder_raw = station_hier_cfg.get("quality_temporal_encoder")
        if station_quality_temporal_encoder_raw is None:
            station_quality_temporal_encoder_raw = station_hier_cfg.get(
                "resid_temporal_encoder", self.station_temporal_encoder
            )
        if station_quality_temporal_encoder_raw is None:
            station_quality_temporal_encoder_raw = self.station_temporal_encoder
        self.station_quality_temporal_encoder = (
            str(station_quality_temporal_encoder_raw).strip().lower()
        )
        if self.station_quality_temporal_encoder not in {"transformer", "gru"}:
            raise ValueError(
                "model.station_hier.quality_temporal_encoder must be one of: transformer, gru"
            )
        station_data_cfg = cfg.get("station_images", {}) or {}
        station_prior_cfg = station_data_cfg.get("temporal_prior", {}) or {}
        default_station_prior_num_cols = ["sin_doy", "cos_doy", "st_delta_days"]
        station_prior_num_cols = list(
            station_prior_cfg.get("numeric_cols") or default_station_prior_num_cols
        )
        station_prior_delta_col = str(station_prior_cfg.get("st_delta_col", "st_delta_days"))
        station_prior_delta_add_missing_flag = bool(
            station_prior_cfg.get("st_delta_add_missing_flag", True)
        )
        prior_dropout_p = float(station_prior_cfg.get("dropout", 0.1))
        prior_dropout_p = float(min(max(prior_dropout_p, 0.0), 1.0))
        prior_alpha_init = float(station_prior_cfg.get("alpha_init", 0.0))
        self.station_prior_sample_dropout_p = float(station_prior_cfg.get("sample_dropout", 0.35))
        self.station_prior_sample_dropout_p = float(
            min(max(self.station_prior_sample_dropout_p, 0.0), 1.0)
        )
        self.station_prior_fallback_context_enabled = bool(
            station_prior_cfg.get("fallback_context_on_missing", False)
        )
        self.station_prior_fallback_blend_power = float(
            max(float(station_prior_cfg.get("fallback_context_blend_power", 1.0)), 0.0)
        )
        self.station_prior_alpha_min = float(station_prior_cfg.get("alpha_min", 0.0))
        self.station_prior_alpha_frame_max = float(station_prior_cfg.get("alpha_frame_max", 0.03))
        self.station_prior_alpha_day_max = float(station_prior_cfg.get("alpha_day_max", 0.03))
        self.station_prior_alpha_day_to_frame_max_ratio = float(
            station_prior_cfg.get("alpha_day_to_frame_max_ratio", 1.5)
        )
        self.station_prior_alpha_day_to_frame_max_ratio = float(
            max(self.station_prior_alpha_day_to_frame_max_ratio, 0.0)
        )
        self.station_prior_coverage_adaptive = bool(
            station_prior_cfg.get("coverage_adaptive", True)
        )
        self.station_prior_coverage_min_scale = float(
            station_prior_cfg.get("coverage_min_scale", 0.15)
        )
        self.station_prior_coverage_min_scale = float(
            min(max(self.station_prior_coverage_min_scale, 0.0), 1.0)
        )
        self.station_prior_coverage_power = float(station_prior_cfg.get("coverage_power", 1.0))
        self.station_prior_coverage_power = float(max(self.station_prior_coverage_power, 0.0))
        if self.station_prior_alpha_frame_max < self.station_prior_alpha_min:
            self.station_prior_alpha_frame_max = self.station_prior_alpha_min
        if self.station_prior_alpha_day_max < self.station_prior_alpha_min:
            self.station_prior_alpha_day_max = self.station_prior_alpha_min
        prior_reg_cfg = (cfg.get("training", {}) or {}).get(
            "station_prior_regularization", {}
        ) or {}
        self.enable_station_prior_regularization = bool(prior_reg_cfg.get("enabled", True))
        self.station_prior_reg_l2_weight = float(
            max(float(prior_reg_cfg.get("l2_weight", 0.02)), 0.0)
        )
        self.station_prior_reg_day_over_frame_weight = float(
            max(float(prior_reg_cfg.get("day_over_frame_weight", 0.10)), 0.0)
        )
        self.station_prior_reg_day_over_frame_margin = float(
            max(float(prior_reg_cfg.get("day_over_frame_margin", 0.0)), 0.0)
        )
        self.station_prior_global_scale = 1.0
        self._enable_station = bool(self.modalities.get("station", True))

        if self._enable_station:
            self.station_backbone = ImageBackbone(
                name=str(station_cfg.get("backbone", "resnet18")),
                pretrained=bool(station_cfg.get("pretrained", False)),
                freeze=bool(station_cfg.get("freeze_backbone", True)),
                weights_url=station_cfg.get("weights_url") or None,
                download_retries=int(station_cfg.get("download_retries", 2) or 2),
                allow_insecure_download=bool(station_cfg.get("allow_insecure_download", False)),
                pretrained_required=bool(station_cfg.get("pretrained_required", False)),
            )
            self.station_proj = nn.Linear(self.station_backbone.out_dim, self.station_d)
            self.station_encoder = TemporalEncoder(
                d_model=self.station_d,
                n_layers=int(station_cfg.get("n_layers", 2)),
                n_heads=int(station_cfg.get("n_heads", 4)),
                dropout=dropout,
                encoder_type=self.station_temporal_encoder,
            )
            if self.station_g_v2_enabled:
                self.station_time_embed = None
                self.enable_station_hier = False
                self.enable_station_quality_hier_branch = False
                self.station_hour_embed = None
                self.station_quality_encoder = None
                self.station_branch_gate = None
                self.station_branch_norm = nn.LayerNorm(self.station_d)
                self.g_v2_frame_quality_head = Gv2FrameQualityHead(
                    self.station_d,
                    hidden=self.g_v2_quality_hidden,
                    dropout=dropout,
                )
                self.g_v2_confidence_head = Gv2ConfidenceHead(
                    self.station_d,
                    hidden=self.g_v2_confidence_hidden,
                    dropout=dropout,
                )
            else:
                self.station_time_embed = ScalarEmbed(self.station_d, hidden=self.station_d)
                self.enable_station_hier = bool(station_hier_cfg.get("enabled", True))
                self.enable_station_quality_hier_branch = bool(
                    station_hier_cfg.get(
                        "quality_enabled",
                        station_hier_cfg.get("residual_enabled", True),
                    )
                )
                self.station_hour_embed = nn.Embedding(25, self.station_d, padding_idx=0)
                self.station_quality_encoder = TemporalEncoder(
                    d_model=self.station_d,
                    n_layers=int(
                        station_hier_cfg.get(
                            "quality_n_layers",
                            station_hier_cfg.get("resid_n_layers", 1),
                        )
                    ),
                    n_heads=int(
                        station_hier_cfg.get(
                            "quality_n_heads",
                            station_hier_cfg.get(
                                "resid_n_heads",
                                max(int(station_cfg.get("n_heads", 4)), 1),
                            ),
                        )
                    ),
                    dropout=dropout,
                    encoder_type=self.station_quality_temporal_encoder,
                )
                gate_hidden = int(station_hier_cfg.get("gate_hidden", self.station_d))
                self.station_branch_gate = nn.Sequential(
                    nn.Linear(self.station_d * 2 + 1, gate_hidden),
                    nn.GELU(),
                    nn.Linear(gate_hidden, 1),
                )
                gate_init_bias = float(station_hier_cfg.get("gate_init_bias", -1.0))
                final_layer = self.station_branch_gate[-1]
                if isinstance(final_layer, nn.Linear):
                    nn.init.constant_(final_layer.bias, gate_init_bias)
                self.station_branch_norm = nn.LayerNorm(self.station_d)
                self.g_v2_frame_quality_head = None
                self.g_v2_confidence_head = None

            self.enable_station_temporal_prior = (
                bool(station_prior_cfg.get("enabled", True)) and not self.station_g_v2_enabled
            )
            self.station_prior_num_dim = int(len(station_prior_num_cols))
            if (
                station_prior_delta_add_missing_flag
                and station_prior_delta_col in station_prior_num_cols
            ):
                self.station_prior_num_dim += 1
            self.station_prior_site_buckets = int(
                station_prior_cfg.get("site_code_hash_buckets", 256)
            )
            if self.station_prior_site_buckets < 1:
                self.station_prior_site_buckets = 1
            prior_hidden = int(station_prior_cfg.get("hidden_dim", self.station_d))
            if self.enable_station_temporal_prior and self.station_prior_num_dim > 0:
                self.station_prior_num_proj = nn.Sequential(
                    nn.Linear(self.station_prior_num_dim, prior_hidden),
                    nn.GELU(),
                    nn.Linear(prior_hidden, self.station_d),
                )
            else:
                self.station_prior_num_proj = None
            if self.enable_station_temporal_prior:
                self.station_prior_site_embed = nn.Embedding(
                    self.station_prior_site_buckets + 1, self.station_d, padding_idx=0
                )
                self.station_prior_norm = nn.LayerNorm(self.station_d)
                self.station_prior_dropout = nn.Dropout(prior_dropout_p)
                self.station_prior_alpha_frame = nn.Parameter(
                    torch.tensor(prior_alpha_init, dtype=torch.float32)
                )
                self.station_prior_alpha_day = nn.Parameter(
                    torch.tensor(prior_alpha_init, dtype=torch.float32)
                )
            else:
                self.station_prior_site_embed = None
                self.station_prior_norm = None
                self.station_prior_dropout = None
                self.station_prior_alpha_frame = None
                self.station_prior_alpha_day = None
        else:
            self.station_backbone = None
            self.station_proj = None
            self.station_time_embed = None
            self.station_encoder = None
            self.station_temporal_encoder = "none"
            self.enable_station_hier = False
            self.enable_station_quality_hier_branch = False
            self.station_hour_embed = None
            self.station_quality_encoder = None
            self.station_quality_temporal_encoder = "none"
            self.station_branch_gate = None
            self.station_branch_norm = None
            self.enable_station_temporal_prior = False
            self.station_prior_num_dim = 0
            self.station_prior_site_buckets = 1
            self.station_prior_num_proj = None
            self.station_prior_site_embed = None
            self.station_prior_norm = None
            self.station_prior_dropout = None
            self.station_prior_alpha_frame = None
            self.station_prior_alpha_day = None
            self.g_v2_frame_quality_head = None
            self.g_v2_confidence_head = None

        fusion_cfg = legacy_model_cfg.get("fusion", model_cfg.get("fusion", {}))
        self.context_d = int(fusion_cfg.get("d_model", d_model))
        if self._enable_station:
            self.station_to_context = nn.Linear(self.station_d, self.context_d)
        else:
            self.station_to_context = None
        self.sat_tab_to_context = nn.Linear(self.sat_tab_d, self.context_d)
        if self._enable_image:
            self.img_to_context = nn.Linear(self.img_d, self.context_d)
            if self.view_pooling == "attn_ctx":
                self.view_ctx_sat_q = nn.Linear(self.context_d, self.view_embed_dim)
        else:
            self.img_to_context = None

        # Station 只作为 side-condition 使用；新架构强制离开 station branch 后立刻 detach。
        station_context_cfg = model_cfg.get("station_context", {}) or {}
        self.ignored_station_context_keys = tuple(
            sorted(str(k) for k in station_context_cfg.keys())
        )
        if self.ignored_station_context_keys:
            warnings.warn(
                "model.station_context.* is deprecated in the structured path and will be ignored; "
                "station provider routing is now inferred from active modalities.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.detach_station_context = True
        self.station_condition_hidden = int(station_context_cfg.get("hidden_dim", self.context_d))
        self.station_condition_dropout = float(station_context_cfg.get("dropout", 0.0))
        station_legacy_cfg = model_cfg.get("station_legacy_equivalent", {}) or {}
        self.enable_station_legacy_equivalent_core = (
            bool(station_legacy_cfg.get("enabled", True)) and not self.station_g_v2_enabled
        )
        self.station_legacy_use_static_quality_gate = bool(
            station_legacy_cfg.get("use_static_quality_gate", True)
        )
        self.station_legacy_gate_threshold = float(
            station_legacy_cfg.get("valid_gate_threshold", 0.5)
        )
        self.station_legacy_gate_threshold = min(max(self.station_legacy_gate_threshold, 0.0), 1.0)
        self.forward_mode = "structured_base_residual"
        self.legacy_forward_enabled = (
            bool(
                legacy_cfg.get(
                    "forward_enabled",
                    model_cfg.get("legacy_forward_enabled", False),
                )
            )
            and not self.station_g_v2_enabled
        )
        self._legacy_forward_warning_emitted = False
        image_conditioning_cfg = model_cfg.get("image_conditioning", {}) or {}
        self.use_image_film = bool(image_conditioning_cfg.get("use_film", False))
        self.use_sat_context_in_detail_block = bool(
            image_conditioning_cfg.get("use_sat_context_in_detail_block", True)
        )
        station_memory_cfg = model_cfg.get("station_memory", {}) or {}
        rep_completion_cfg = model_cfg.get("multimodal_rep_completion", {}) or {}
        image_to_sat_cfg = rep_completion_cfg.get("image_to_sat", {}) or {}
        station_to_sat_cfg = rep_completion_cfg.get("station_to_sat", {}) or {}
        station_to_image_cfg = rep_completion_cfg.get("station_to_image", {}) or {}
        residual_scale_context_cfg = rep_completion_cfg.get("residual_scale_context", {}) or {}
        self.multimodal_rep_completion_enabled = bool(rep_completion_cfg.get("enabled", False))
        self.use_sat_context_for_view_pool = bool(
            rep_completion_cfg.get("use_sat_context_for_view_pool", True)
        )
        self.sat_context_detach_for_view_pool = bool(
            rep_completion_cfg.get("sat_context_detach_for_view_pool", True)
        )
        if (
            self.multimodal_rep_completion_enabled
            and self.use_sat_context_for_view_pool
            and not self.sat_context_detach_for_view_pool
        ):
            warnings.warn(
                "multimodal_rep_completion.sat_context_detach_for_view_pool=false is ignored in the structured path; "
                "sat_core_ctx.detach() is always used for attn_ctx pooling.",
                UserWarning,
                stacklevel=2,
            )
            self.sat_context_detach_for_view_pool = True
        self.enable_station_memory = (
            bool(station_memory_cfg.get("enabled", True))
            and self._enable_station
            and not self.station_g_v2_enabled
        )
        self.station_memory_use_trend_tokens = bool(
            station_memory_cfg.get("use_trend_tokens", True)
        )
        self.station_memory_use_quality_tokens = bool(
            station_memory_cfg.get("use_quality_tokens", True)
        )
        self.station_memory_max_tokens = int(station_memory_cfg.get("max_tokens", 0) or 0)
        quality_aux_model_cfg = model_cfg.get("station_quality_aux", {}) or {}
        trend_aux_model_cfg = model_cfg.get("station_trend_aux", {}) or {}
        station_quality_cfg = model_cfg.get("station_quality", {}) or {}
        self.enable_station_quality_branch = (
            bool(station_quality_cfg.get("enabled", True)) and not self.station_g_v2_enabled
        )
        self.station_quality_reg_weight = float(
            max(float(station_quality_cfg.get("reg_weight", 1e-3)), 0.0)
        )
        if self._enable_station:
            self.station_quality_to_context = nn.Linear(self.station_d, self.context_d)
        else:
            self.station_quality_to_context = None

        # 新主干语义：
        # 1. Satellite 负责 contextual base / background prior；
        # 2. Image 负责 sample-specific residual/detail；
        # 3. Station 仅提供 detach 后的趋势/质量条件。
        self.sat_state_block = SatelliteConditionBlock(
            d_model=self.context_d,
            hidden=self.station_condition_hidden,
            dropout=self.station_condition_dropout,
        )
        self.image_detail_block = ImageDetailConditionBlock(
            img_dim=self.img_d,
            context_dim=self.context_d,
            hidden=self.station_condition_hidden,
            dropout=self.station_condition_dropout,
        )
        self.image_to_sat_use_view_tokens = bool(image_to_sat_cfg.get("use_view_tokens", True))
        if (
            self.multimodal_rep_completion_enabled
            and self._enable_satellite
            and self._enable_image
            and not self.image_to_sat_use_view_tokens
        ):
            warnings.warn(
                "multimodal_rep_completion.image_to_sat.use_view_tokens=false is ignored; "
                "SatelliteRefinementFromImage must read view_tokens.",
                UserWarning,
                stacklevel=2,
            )
            self.image_to_sat_use_view_tokens = True
        # 默认必须先切断 final/base loss 通过 image->sat refinement 回流到 image encoder。
        # 这样 strict image-only 主干先被保护住；若用户把它改成 false，就是显式允许联合优化的 ablation。
        self.image_to_sat_detach_view_tokens = bool(
            image_to_sat_cfg.get("detach_view_tokens", True)
        )
        self.enable_image_to_sat_refinement = bool(
            self.multimodal_rep_completion_enabled
            and self._enable_satellite
            and self._enable_image
            and image_to_sat_cfg.get("enabled", True)
            and self.image_to_sat_use_view_tokens
        )
        if self.enable_image_to_sat_refinement:
            self.satellite_refinement_from_image = SatelliteRefinementFromImage(
                sat_dim=self.context_d,
                image_dim=self.img_d,
                n_heads=int(image_to_sat_cfg.get("n_heads", 4)),
                dropout=float(image_to_sat_cfg.get("dropout", 0.0)),
                gate_hidden=int(image_to_sat_cfg.get("gate_hidden", self.context_d)),
            )
        else:
            self.satellite_refinement_from_image = None
        # Station->Satellite 的 pooled conditioning 与 token refinement 需要分开开关：
        # - pooled conditioning 仍是轻量条件调制；
        # - token refinement 才是显式的 token memory 补全。
        self.station_to_sat_use_pooled_conditioning = bool(
            station_to_sat_cfg.get("use_pooled_conditioning", True)
        )
        station_to_sat_master_enabled = bool(station_to_sat_cfg.get("enabled", True))
        self.station_to_sat_use_token_refinement = bool(
            station_to_sat_cfg.get("use_token_refinement", station_to_sat_master_enabled)
        )
        self.station_to_sat_detach_tokens = bool(station_to_sat_cfg.get("detach_tokens", True))
        if (
            self.multimodal_rep_completion_enabled
            and self._enable_satellite
            and self._enable_station
            and not self.station_to_sat_detach_tokens
        ):
            warnings.warn(
                "multimodal_rep_completion.station_to_sat.detach_tokens=false is ignored in the structured path; "
                "station->satellite refinement always reads detached provider tokens.",
                UserWarning,
                stacklevel=2,
            )
            self.station_to_sat_detach_tokens = True
        self.enable_station_to_sat_refinement = bool(
            self.multimodal_rep_completion_enabled
            and self._enable_satellite
            and self._enable_station
            and station_to_sat_master_enabled
            and self.station_to_sat_use_token_refinement
        )
        if self.enable_station_to_sat_refinement:
            self.satellite_refinement_from_station_memory = SatelliteRefinementFromStationMemory(
                sat_dim=self.context_d,
                station_dim=self.station_d,
                n_heads=int(station_to_sat_cfg.get("n_heads", 4)),
                dropout=float(station_to_sat_cfg.get("dropout", 0.0)),
                gate_hidden=int(station_to_sat_cfg.get("gate_hidden", self.context_d)),
                use_trend_tokens=bool(station_to_sat_cfg.get("use_trend_tokens", True)),
                use_quality_tokens=bool(station_to_sat_cfg.get("use_quality_tokens", True)),
            )
        else:
            self.satellite_refinement_from_station_memory = None
        # Station->Image 的 read_stage 只属于 rep_completion 新框架：
        # 新框架开启时，默认前移到 view_tokens，让 station memory 更早参与多视角细节补全；
        # 新框架关闭时，必须退回旧 structured path 的晚期 img_exec_feat readout，
        # 不能让挂在 multimodal_rep_completion 下的新路径偷偷生效。
        self.station_to_image_enabled = bool(station_to_image_cfg.get("enabled", True))
        self.station_to_image_read_stage = (
            str(station_to_image_cfg.get("read_stage", "view_tokens")).strip().lower()
        )
        if self.station_to_image_read_stage not in {"view_tokens", "img_exec_feat"}:
            warnings.warn(
                "multimodal_rep_completion.station_to_image.read_stage must be "
                "'view_tokens' or 'img_exec_feat'; fallback to 'view_tokens'.",
                UserWarning,
                stacklevel=2,
            )
            self.station_to_image_read_stage = "view_tokens"
        # rep_completion 版 station->image 是新框架的一部分，
        # 必须受 multimodal_rep_completion.enabled 总开关统一控制；
        # 否则在“新框架默认关闭”时，view_tokens 级 readout 仍会悄悄混入旧路径。
        self.enable_station_to_image_rep_completion_readout = bool(
            self.multimodal_rep_completion_enabled
            and self.enable_station_memory
            and self._enable_image
            and self.station_to_image_enabled
        )
        # 旧 structured path 的兼容行为仍保留在 img_exec_feat 晚期 readout；
        # 当 rep_completion 总开关关闭时，应明确退回这里，而不是继续走新路径。
        self.enable_station_to_image_legacy_readout = bool(
            (not self.multimodal_rep_completion_enabled)
            and self.enable_station_memory
            and self._enable_image
        )
        self.enable_station_to_image_readout = bool(
            self.enable_station_to_image_rep_completion_readout
            or self.enable_station_to_image_legacy_readout
        )
        if self.enable_station_to_image_readout:
            self.station_memory_readout = StationMemoryReadout(
                query_dim=self.img_d,
                memory_dim=self.station_d,
                n_heads=int(
                    station_memory_cfg.get("n_heads", max(int(station_cfg.get("n_heads", 4)), 1))
                ),
                dropout=float(station_memory_cfg.get("dropout", 0.0)),
                max_tokens=self.station_memory_max_tokens,
                use_trend_tokens=self.station_memory_use_trend_tokens,
                use_quality_tokens=self.station_memory_use_quality_tokens,
            )
        else:
            self.station_memory_readout = None
        # residual_scale 默认应跟 base_final 一样读补全后的 Satellite 状态，
        # 否则会出现“base 已经是 refined，而 residual_scale 还停留在旧状态”的语义错位。
        self.residual_scale_context_source = (
            str(residual_scale_context_cfg.get("source", "sat_refined_ctx")).strip().lower()
        )
        if self.residual_scale_context_source not in {"sat_exec_ctx", "sat_refined_ctx"}:
            warnings.warn(
                "multimodal_rep_completion.residual_scale_context.source must be "
                "'sat_exec_ctx' or 'sat_refined_ctx'; fallback to 'sat_refined_ctx'.",
                UserWarning,
                stacklevel=2,
            )
            self.residual_scale_context_source = "sat_refined_ctx"

        # ===== Legacy / backward compatibility =====
        # 下面这些模块明确不属于当前 structured 主路径，
        # 仅在 `legacy_forward_enabled=true` 时参与旧实验回放。
        self.fusion = AdaptiveFusion(
            d_model=self.context_d,
            n_heads=int(fusion_cfg.get("n_heads", 4)),
            dropout=dropout,
            num_modalities=3,  # sat=0, station=1, image=2
        )

        # legacy StationAwareFusion 仅保留给旧实验；新主 forward 不再依赖它做最终预测。
        if self._enable_station:
            self.station_aware_fusion = StationAwareFusion(
                d_model=self.context_d,
                n_heads=int(fusion_cfg.get("n_heads", 4)),
                n_station_latents=int(fusion_cfg.get("n_station_latents", 4)),
                dropout=dropout,
            )
        else:
            self.station_aware_fusion = None

        # Station quality gate 仅作为只读 side-condition 置信度映射使用。
        # 这里显式冻结，避免它处于“被优化器追踪但拿不到主任务梯度”的不一致状态。
        gate_cfg = model_cfg.get("station_quality_gate", {}) or {}
        if bool(gate_cfg.get("trainable", False)):
            raise ValueError(
                "model.station_quality_gate.trainable is unsupported in the new architecture: "
                "station quality gate must remain read-only"
            )
        self.enable_station_quality_gate = (
            bool(gate_cfg.get("enabled", True)) and not self.station_g_v2_enabled
        )
        self.station_quality_gate_mode = str(gate_cfg.get("mode", "static_prior")).strip().lower()
        init_low = float(gate_cfg.get("init_low", 0.30))
        init_usable = float(gate_cfg.get("init_usable", 0.60))
        init_healthy = float(gate_cfg.get("init_healthy", 0.95))
        self.station_quality_gate_observed_only = bool(gate_cfg.get("observed_only", False))
        self.station_quality_gate_enforce_ordering = bool(gate_cfg.get("enforce_ordering", True))
        min_gap = min(init_usable - init_low, init_healthy - init_usable)
        max_residual_bound = max((min_gap / 2.0) - 1e-4, 0.0)
        configured_max_residual = float(gate_cfg.get("max_residual", 0.12))
        if self.station_quality_gate_enforce_ordering:
            self.station_quality_gate_max_residual = min(
                max(configured_max_residual, 0.0), max_residual_bound
            )
        else:
            self.station_quality_gate_max_residual = max(configured_max_residual, 0.0)
        if self.enable_station_quality_gate:
            self.station_quality_gate = StationQualityGate(
                init_low=init_low,
                init_usable=init_usable,
                init_healthy=init_healthy,
            )
            self.station_quality_gate.requires_grad_(False)
            self.station_quality_gate_trainable = False
            # soft-missing 上下文同样保持只读，避免进入无效训练路径。
            self.station_missing_context = nn.Parameter(
                torch.randn(self.context_d) * 0.02,
                requires_grad=False,
            )
        else:
            self.station_quality_gate = None
            self.station_quality_gate_trainable = False
            self.station_missing_context = None
        self.enable_learned_quality_gate = (
            bool(quality_aux_model_cfg.get("enabled", True))
            and self._enable_station
            and not self.station_g_v2_enabled
        )
        self.quality_gate_blend_static = bool(quality_aux_model_cfg.get("blend_static_gate", True))
        self.quality_gate_static_blend_alpha = float(
            min(
                max(float(quality_aux_model_cfg.get("static_blend_alpha", 0.5)), 0.0),
                1.0,
            )
        )
        if self.enable_learned_quality_gate:
            self.station_quality_estimator = StationQualityEstimator(
                context_dim=self.context_d,
                hidden=int(quality_aux_model_cfg.get("hidden_dim", self.station_condition_hidden)),
                dropout=float(quality_aux_model_cfg.get("dropout", 0.0)),
                num_tiers=3,
                max_residual=self.station_quality_gate_max_residual,
                gate_mode="delta",
            )
        else:
            self.station_quality_estimator = None
        station_prediction_gate_cfg = model_cfg.get("station_prediction_gate", {}) or {}
        self.enable_station_prediction_gate = (
            bool(station_prediction_gate_cfg.get("enabled", True))
            and self._enable_station
            and not self.station_g_v2_enabled
        )
        self.station_prediction_gate_mode = (
            str(station_prediction_gate_cfg.get("mode", "dynamic")).strip().lower()
        )
        if self.station_prediction_gate_mode not in {"static", "dynamic", "blend"}:
            warnings.warn(
                "model.station_prediction_gate.mode must be one of: static, dynamic, blend; "
                "fallback to 'dynamic'.",
                UserWarning,
                stacklevel=2,
            )
            self.station_prediction_gate_mode = "dynamic"
        self.station_prediction_gate_blend_alpha = float(
            min(
                max(float(station_prediction_gate_cfg.get("blend_alpha", 0.5)), 0.0),
                1.0,
            )
        )
        self.station_prediction_gate_supervise_observed_only = bool(
            station_prediction_gate_cfg.get("supervise_observed_only", True)
        )
        if self.enable_station_prediction_gate and self.station_prediction_gate_mode in {
            "dynamic",
            "blend",
        }:
            self.station_pred_quality_estimator = StationQualityEstimator(
                context_dim=self.context_d,
                hidden=int(
                    station_prediction_gate_cfg.get("hidden_dim", self.station_condition_hidden)
                ),
                dropout=float(station_prediction_gate_cfg.get("dropout", 0.0)),
                num_tiers=3,
                max_residual=0.0,
                gate_mode="absolute",
            )
        else:
            self.station_pred_quality_estimator = None
        availability_cfg = model_cfg.get("station_availability", {}) or {}
        self.enable_station_availability = (
            bool(availability_cfg.get("enabled", True))
            and self._enable_station
            and not self.station_g_v2_enabled
        )
        self.station_availability_num_classes = max(int(availability_cfg.get("num_classes", 3)), 3)
        self.station_use_separate_missing_embeddings = bool(
            availability_cfg.get("use_separate_missing_embeddings", True)
        )
        if self.enable_station_availability:
            self.station_availability_embed = nn.Embedding(
                self.station_availability_num_classes, self.context_d
            )
            self.station_availability_head = nn.Linear(
                self.context_d, self.station_availability_num_classes
            )
        else:
            self.station_availability_embed = None
            self.station_availability_head = None
        availability_runtime_cfg = station_cfg.get("availability", {}) or {}
        self.station_presence_window_days = float(
            availability_runtime_cfg.get(
                "window_days_for_presence", station_cfg.get("window_days", 30)
            )
        )
        if (
            not math.isfinite(self.station_presence_window_days)
            or self.station_presence_window_days <= 0.0
        ):
            self.station_presence_window_days = 30.0
        self.enable_station_trend_aux_head = (
            bool(trend_aux_model_cfg.get("enabled", True))
            and self._enable_station
            and not self.station_g_v2_enabled
        )
        if self.enable_station_trend_aux_head:
            self.station_trend_aux_head = StationTrendAuxHead(
                context_dim=self.context_d,
                out_dim=int(trend_aux_model_cfg.get("out_dim", 2)),
                hidden=int(trend_aux_model_cfg.get("hidden_dim", self.station_condition_hidden)),
                dropout=float(trend_aux_model_cfg.get("dropout", 0.0)),
            )
        else:
            self.station_trend_aux_head = None

        # 兼容旧实验而保留的 unified head；新主 forward 不再依赖它生成最终预测。
        self.unified_head = UnifiedHead(
            d_model=self.context_d,
            task_type=self.task_type,
            num_classes=self.num_classes,
            dropout=dropout,
        )

        resid_cfg = model_cfg.get("residual", {}) or {}
        self.residual_enabled = bool(resid_cfg.get("enabled", True))
        self.residual_reg_weight = float(max(float(resid_cfg.get("reg_weight", 1e-3)), 0.0))
        visual_refinement_cfg = model_cfg.get("visual_refinement", {}) or {}
        visual_refinement_mode_raw = model_cfg.get(
            "visual_refinement_mode",
            visual_refinement_cfg.get(
                "mode",
                resid_cfg.get("visual_refinement_mode", "legacy"),
            ),
        )
        self.visual_refinement_mode = str(visual_refinement_mode_raw or "legacy").strip().lower()
        if self.visual_refinement_mode not in {"raw", "scaled", "legacy"}:
            raise ValueError("model.visual_refinement_mode must be one of: raw, scaled, legacy")
        if self.context_d == self.img_d:
            self.context_to_img = nn.Identity()
        else:
            self.context_to_img = nn.Linear(self.context_d, self.img_d)
        self.film = FiLM(
            d_model=self.img_d,
            hidden=int(resid_cfg.get("film_hidden", self.img_d)),
            dropout=float(resid_cfg.get("film_dropout", 0.0)),
        )
        self.resid_dropout = nn.Dropout(float(resid_cfg.get("dropout", 0.0)))
        self.resid_prenorm_enabled = bool(resid_cfg.get("prenorm", True))
        self.resid_prenorm = (
            nn.LayerNorm(self.img_d) if self.resid_prenorm_enabled else nn.Identity()
        )
        self.resid_head_type = str(resid_cfg.get("head", "mlp")).lower()
        self.resid_head_hidden = int(resid_cfg.get("head_hidden", 256))
        self.resid_head_dropout = float(resid_cfg.get("head_dropout", 0.0))
        scale_mode_raw = resid_cfg.get("scale_mode")
        if scale_mode_raw is None and "resid_scale" in resid_cfg:
            legacy = str(resid_cfg.get("resid_scale", "none")).lower()
            scale_mode_raw = "learned" if legacy in ("sigmoid", "softplus") else legacy
        self.resid_scale_mode = str(scale_mode_raw or "learned").lower()
        if self.resid_scale_mode not in ("none", "fixed", "learned", "mlp"):
            self.resid_scale_mode = "learned"
        self.resid_scale_init = float(resid_cfg.get("scale_init", 2.0))
        self.resid_scale_max = float(resid_cfg.get("scale_max", 8.0))
        self.resid_scale_size = 2 if self.task_type == "hurdle" else 1
        self.resid_scale_param = None
        self.resid_scale_value = None
        resid_scale_cfg = model_cfg.get("residual_scale", {}) or {}
        self.use_local_scale = bool(resid_scale_cfg.get("use_local_scale", True))
        self.local_scale_hidden = int(resid_scale_cfg.get("local_scale_hidden", self.img_d))
        self.local_scale_activation = (
            str(resid_scale_cfg.get("local_scale_activation", "sigmoid")).strip().lower()
        )
        self.global_scale_use_station_quality = bool(
            resid_scale_cfg.get("global_scale_use_station_quality", True)
        )
        self.global_scale_use_station_trend = bool(
            resid_scale_cfg.get("global_scale_use_station_trend", False)
        )
        self.global_residual_scale_head = ResidualScaleHead(
            state_dim=self.context_d,
            out_dim=self.resid_scale_size,
            mode=self.resid_scale_mode,
            quality_dim=(
                self.context_d
                if self.enable_station_quality_branch and self.global_scale_use_station_quality
                else 0
            ),
            trend_dim=(self.context_d if self.global_scale_use_station_trend else 0),
            hidden=int(resid_cfg.get("scale_hidden", self.context_d)),
            dropout=float(resid_cfg.get("scale_dropout", 0.0)),
            init_value=self.resid_scale_init,
            max_value=self.resid_scale_max,
        )
        self.residual_scale_head = self.global_residual_scale_head
        if self.use_local_scale:
            self.local_residual_scale_head = LocalResidualScaleHead(
                in_dim=self.img_d,
                out_dim=self.resid_scale_size,
                hidden=self.local_scale_hidden,
                activation=self.local_scale_activation,
                dropout=float(
                    resid_scale_cfg.get("local_scale_dropout", resid_cfg.get("dropout", 0.0))
                ),
                init_value=float(resid_scale_cfg.get("local_scale_init", 1.0)),
                min_value=float(resid_scale_cfg.get("local_scale_min", 0.5)),
                max_value=float(resid_scale_cfg.get("local_scale_max", 1.5)),
            )
        else:
            self.local_residual_scale_head = None

        # Satellite-only head 与 final Satellite head 必须拆开：
        # sat_only_pred 需要是真正“纯 satellite context + 独立 head”，
        # 不能再和多模态 final/base 共用同一套参数。
        sat_head_template = self._build_satellite_prediction_head()
        self.sat_only_head = copy.deepcopy(sat_head_template)
        self.sat_final_head = copy.deepcopy(sat_head_template)
        # legacy 兼容：base_head 继续指向 final satellite head。
        # 当前正式语义名是 context head（contextual growth prior）。
        self.base_head = self.sat_final_head
        if self.task_type == "regression":
            self.resid_head = self._build_resid_head(1)
        elif self.task_type == "classification":
            self.resid_head = self._build_resid_head(self.num_classes)
        elif self.task_type == "hurdle":
            self.resid_head = nn.ModuleList([self._build_resid_head(1), self._build_resid_head(1)])
        else:
            raise ValueError(f"Unknown task_type: {self.task_type}")

        if self._enable_image:
            self.image_main_head = UnifiedHead(
                d_model=self.img_d,
                task_type=self.task_type,
                num_classes=self.num_classes,
                dropout=self.resid_head_dropout,
            )
        else:
            self.image_main_head = None

        if self._enable_station and not self._enable_satellite and not self._enable_image:
            self.station_main_head = UnifiedHead(
                d_model=self.context_d,
                task_type=self.task_type,
                num_classes=self.num_classes,
                dropout=dropout,
            )
        else:
            self.station_main_head = None
        if self._enable_station and self.g_v2_aux_head_enabled:
            self.g_aux_head = UnifiedHead(
                d_model=self.context_d,
                task_type=self.task_type,
                num_classes=self.num_classes,
                dropout=dropout,
            )
        else:
            self.g_aux_head = None
        self.structured_fusion_head = UnifiedHead(
            d_model=self.context_d,
            task_type=self.task_type,
            num_classes=self.num_classes,
            dropout=dropout,
        )
        self.concat_fusion_proj = nn.Sequential(
            nn.LayerNorm(self.context_d * 3),
            nn.Linear(self.context_d * 3, self.context_d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.context_d, self.context_d),
        )

        self.structured_branch_plan = self._resolve_structured_branch_plan()

    def _resolve_structured_branch_plan(self) -> Dict[str, object]:
        has_satellite = bool(self._enable_satellite)
        has_image = bool(self._enable_image)
        has_station = bool(self._enable_station)
        if not (has_satellite or has_image or has_station):
            raise ValueError("At least one modality must be enabled for the structured path")

        if self.fusion_strategy in {"concat", "symmetric"}:
            if sum([has_satellite, has_image, has_station]) < 2:
                raise ValueError(
                    f"model.fusion_strategy={self.fusion_strategy!r} requires at least two active modalities"
                )
            primary_predictor = "fusion"
            role_name = "equal_concat" if self.fusion_strategy == "concat" else "equal_symmetric"
            branch_roles = {
                "satellite": role_name if has_satellite else "disabled",
                "image": role_name if has_image else "disabled",
                "station": role_name if has_station else "disabled",
            }
            prediction_form = (
                "pred = unified_fusion_head(concat(S_ctx, I_ctx, G_ctx))"
                if self.fusion_strategy == "concat"
                else "pred = unified_fusion_head(symmetric_attention(S_ctx, I_ctx, G_ctx))"
            )
        elif self.fusion_strategy == "parallel_g":
            if not (has_satellite and has_image and has_station):
                raise ValueError(
                    "model.fusion_strategy='parallel_g' requires satellite, image, and station modalities"
                )
            primary_predictor = "satellite"
            branch_roles = {
                "satellite": "contextual_base",
                "image": "visual_refinement",
                "station": "parallel_feature",
            }
            prediction_form = (
                "contextual_base = satellite_head(symmetric_attention(sat_refined_ctx, station_ctx)); "
                "visual_refinement = image_refinement_head(img_exec_feat); "
                "sample_pred = contextual_base + visual_refinement"
            )
        elif has_satellite:
            primary_predictor = "satellite"
            branch_roles = {
                "satellite": "contextual_base",
                "image": "visual_refinement" if has_image else "disabled",
                "station": "provider" if has_station else "disabled",
            }
            prediction_form = (
                "contextual_base = satellite_head(sat_refined_ctx); "
                "visual_refinement = image_refinement_head(img_exec_feat); "
                "sample_pred = contextual_base + visual_refinement"
                if has_image
                else "sample_pred = satellite_head(sat_refined_ctx)"
            )
        elif has_image:
            primary_predictor = "image"
            branch_roles = {
                "satellite": "disabled",
                "image": "main",
                "station": "provider" if has_station else "disabled",
            }
            prediction_form = "pred = image_main_head(img_exec_feat)"
        else:
            primary_predictor = "station"
            branch_roles = {
                "satellite": "disabled",
                "image": "disabled",
                "station": "contextual_base",
            }
            prediction_form = "sample_pred = station_main_head(station_pred_ctx)"

        if self.fusion_strategy == "role_aware":
            station_provider_channels = {
                "satellite": bool(
                    has_station and has_satellite and self.station_to_sat_use_pooled_conditioning
                ),
                "image": bool(has_station and has_image),
                "memory": bool(has_station and has_image and self.enable_station_to_image_readout),
                "residual_scale": bool(
                    has_station
                    and has_satellite
                    and has_image
                    and (
                        self.global_scale_use_station_quality or self.global_scale_use_station_trend
                    )
                ),
            }
        else:
            station_provider_channels = {
                "satellite": False,
                "image": False,
                "memory": False,
                "residual_scale": False,
            }

        return {
            "primary_predictor": primary_predictor,
            "fusion_strategy": self.fusion_strategy,
            "branch_roles": branch_roles,
            "prediction_form": prediction_form,
            "uses_residual_path": bool(primary_predictor in {"satellite", "station"} and has_image),
            "satellite_active": has_satellite,
            "image_active": has_image,
            "station_active": has_station,
            "station_provider_channels": station_provider_channels,
            "station_role": branch_roles["station"],
            "image_role": branch_roles["image"],
            "satellite_role": branch_roles["satellite"],
        }

    def _structured_provider_enabled(self, branch: str) -> bool:
        channels = self.structured_branch_plan.get("station_provider_channels", {})
        return bool(channels.get(branch, False))

    def _effective_visual_refinement_mode(self, primary_predictor: str) -> str:
        if self.visual_refinement_mode != "legacy":
            return self.visual_refinement_mode
        if primary_predictor == "satellite" and self.task_type in {"regression", "classification"}:
            return "raw"
        return "scaled"

    def _zero_prediction_like(self, ref: torch.Tensor):
        if self.task_type == "regression":
            return ref.new_zeros((ref.shape[0],))
        if self.task_type == "classification":
            return ref.new_zeros((ref.shape[0], self.num_classes))
        if self.task_type == "hurdle":
            zeros = ref.new_zeros((ref.shape[0],))
            return zeros, zeros.clone()
        raise ValueError(f"Unknown task_type: {self.task_type}")

    def _group_mean(
        self, value: torch.Tensor, group_index: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if group_index.dim() != 1:
            raise ValueError("group_index must be 1D")
        unique_groups, inverse = torch.unique(group_index, sorted=True, return_inverse=True)
        out_shape = (int(unique_groups.shape[0]),) + tuple(value.shape[1:])
        out = value.new_zeros(out_shape)
        counts = value.new_zeros((int(unique_groups.shape[0]),), dtype=value.dtype)
        out.index_add_(0, inverse, value)
        counts.index_add_(0, inverse, value.new_ones((value.shape[0],), dtype=value.dtype))
        view_shape = (int(unique_groups.shape[0]),) + (1,) * max(value.dim() - 1, 0)
        out = out / counts.clamp(min=1.0).view(view_shape)
        return out, inverse

    def _group_mean_and_broadcast(self, value, group_index: Optional[torch.Tensor]):
        if group_index is None:
            return None, value
        if isinstance(value, tuple):
            group_parts = []
            broadcast_parts = []
            inverse_ref: Optional[torch.Tensor] = None
            for part in value:
                group_part, inverse = self._group_mean(part, group_index)
                group_parts.append(group_part)
                broadcast_parts.append(group_part.index_select(0, inverse))
                inverse_ref = inverse
            return tuple(group_parts), tuple(broadcast_parts)
        group_value, inverse = self._group_mean(value, group_index)
        return group_value, group_value.index_select(0, inverse)

    def _forward_main_head(self, head: nn.Module, context: torch.Tensor):
        pred = head(context)
        if self.task_type == "regression":
            if pred.dim() > 1:
                pred = pred.view(pred.shape[0], -1)[:, 0]
            return pred
        if self.task_type == "classification":
            return pred
        if self.task_type == "hurdle":
            pred_z, pred_pos = pred
            if pred_z.dim() > 1:
                pred_z = pred_z.view(pred_z.shape[0], -1)[:, 0]
            if pred_pos.dim() > 1:
                pred_pos = pred_pos.view(pred_pos.shape[0], -1)[:, 0]
            return pred_z, pred_pos
        raise ValueError(f"Unknown task_type: {self.task_type}")

    def _build_satellite_prediction_head(self) -> nn.Module:
        if self.task_type == "regression":
            return nn.Linear(self.context_d, 1)
        if self.task_type == "classification":
            return nn.Linear(self.context_d, self.num_classes)
        if self.task_type == "hurdle":
            return nn.ModuleList([nn.Linear(self.context_d, 1), nn.Linear(self.context_d, 1)])
        raise ValueError(f"Unknown task_type: {self.task_type}")

    def _forward_satellite_head(self, head: nn.Module, context: torch.Tensor):
        if self.task_type == "regression":
            return head(context).squeeze(-1)
        if self.task_type == "classification":
            return head(context)
        if self.task_type == "hurdle":
            return (
                head[0](context).squeeze(-1),
                head[1](context).squeeze(-1),
            )
        raise ValueError(f"Unknown task_type: {self.task_type}")

    def _forward_satellite_only_head(self, context: torch.Tensor):
        return self._forward_satellite_head(self.sat_only_head, context)

    def _forward_satellite_final_head(self, context: torch.Tensor):
        return self._forward_satellite_head(self.sat_final_head, context)

    def _forward_satellite_base_head(self, context: torch.Tensor):
        return self._forward_satellite_final_head(context)

    def _build_resid_head(self, out_dim: int) -> nn.Module:
        """构建 visual refinement 预测头（legacy 名 residual head）。"""
        if self.resid_head_type == "linear" or self.resid_head_hidden <= 0:
            return nn.Linear(self.img_d, out_dim)
        if self.resid_head_type != "mlp":
            raise ValueError(f"Unknown residual.head: {self.resid_head_type}")
        return nn.Sequential(
            nn.Linear(self.img_d, self.resid_head_hidden),
            nn.GELU(),
            nn.Dropout(self.resid_head_dropout),
            nn.Linear(self.resid_head_hidden, out_dim),
        )

    def _resolve_resid_scale_legacy(self, ref: torch.Tensor) -> torch.Tensor:
        """兼容旧路径的 residual scale 解析逻辑。"""
        if self.resid_scale_mode == "none":
            scale = ref.new_full((self.resid_scale_size,), 1.0)
        elif self.resid_scale_mode == "fixed":
            scale = self.resid_scale_value.to(device=ref.device, dtype=ref.dtype)
        else:
            scale = self.resid_scale_param.to(device=ref.device, dtype=ref.dtype)
        if self.resid_scale_max > 0:
            scale = torch.clamp(scale, min=0.0, max=self.resid_scale_max)
        else:
            scale = torch.clamp(scale, min=0.0)
        return scale

    def _resolve_resid_scale(
        self,
        sat_state_ctx: torch.Tensor,
        img_detail_feat: torch.Tensor,
        station_quality_ctx: Optional[torch.Tensor] = None,
        station_trend_ctx: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """生成 global/local/final 三个 residual scale。

        global scale 由 Satellite 状态主干负责，local scale 由 Image 细节特征负责。
        二者相乘后才是最终作用在 residual_raw 上的 scale。
        """
        quality_ctx = (
            station_quality_ctx
            if self.enable_station_quality_branch and self.global_scale_use_station_quality
            else None
        )
        trend_ctx = station_trend_ctx if self.global_scale_use_station_trend else None
        global_scale = self.global_residual_scale_head(
            sat_state_ctx,
            quality_ctx,
            trend_ctx,
        )
        if self.use_local_scale and self.local_residual_scale_head is not None:
            local_scale = self.local_residual_scale_head(img_detail_feat)
        else:
            local_scale = global_scale.new_ones(global_scale.shape)
        final_scale = global_scale * local_scale
        return global_scale, local_scale, final_scale

    def _estimate_quality_gate(
        self,
        *,
        ref_tensor: torch.Tensor,
        station_quality_ctx: Optional[torch.Tensor],
        station_quality_energy: Optional[torch.Tensor],
        station_valid_ratio: Optional[torch.Tensor],
        static_quality_gate: Optional[torch.Tensor],
        station_recent_days: Optional[torch.Tensor],
        station_last_delta_days: Optional[torch.Tensor],
        station_observed_mask: Optional[torch.Tensor],
        station_quality_observed_code: Optional[torch.Tensor],
    ) -> Dict[str, Optional[torch.Tensor]]:
        """估计质量 gate，并切断其到主任务的梯度通路。

        这里有两层边界：
        1. 输入只来自 detach 后的 station 摘要，避免主任务回流到 station 主分支；
        2. 主路径实际使用的 learned gate 会再次 detach，确保 quality estimator 只由辅助损失训练。
        """
        batch_size = int(ref_tensor.shape[0])
        quality_ctx = (
            station_quality_ctx
            if station_quality_ctx is not None
            else ref_tensor.new_zeros((batch_size, self.context_d))
        )
        quality_energy = (
            station_quality_energy
            if station_quality_energy is not None
            else ref_tensor.new_zeros((batch_size,))
        )
        valid_ratio = (
            station_valid_ratio
            if station_valid_ratio is not None
            else ref_tensor.new_zeros((batch_size,))
        )
        static_gate = (
            static_quality_gate
            if static_quality_gate is not None
            else ref_tensor.new_ones((batch_size,))
        )
        recent_days = (
            station_recent_days
            if station_recent_days is not None
            else ref_tensor.new_zeros((batch_size,))
        )
        last_delta_days = (
            station_last_delta_days
            if station_last_delta_days is not None
            else ref_tensor.new_full((batch_size,), float(self.station_presence_window_days))
        )
        observed_mask = (
            station_observed_mask if station_observed_mask is not None else (valid_ratio > 0.0)
        )
        quality_tier = (
            station_quality_observed_code
            if station_quality_observed_code is not None
            else torch.ones((batch_size,), device=ref_tensor.device, dtype=torch.long)
        )
        presence_window = max(float(self.station_presence_window_days), 1.0)
        recent_days_norm = recent_days.clamp(min=0.0, max=presence_window) / presence_window
        last_delta_norm = torch.log1p(
            last_delta_days.clamp(min=0.0, max=presence_window)
        ) / math.log1p(presence_window)
        observed_mask_f = observed_mask.to(device=ref_tensor.device, dtype=ref_tensor.dtype).view(
            -1
        )
        quality_tier_norm = (
            quality_tier.to(device=ref_tensor.device, dtype=ref_tensor.dtype).clamp(
                min=0.0, max=2.0
            )
            / 2.0
        )

        learned_gate = None
        quality_logits = None
        quality_score = None
        quality_gate_delta = None
        if self.station_quality_estimator is not None:
            estimator_outputs = self.station_quality_estimator(
                quality_context=quality_ctx,
                quality_energy=quality_energy,
                valid_ratio=valid_ratio,
                static_gate=static_gate,
                recent_days_norm=recent_days_norm,
                last_delta_norm=last_delta_norm,
                observed_mask=observed_mask_f,
                quality_tier_norm=quality_tier_norm,
            )
            quality_logits = estimator_outputs["quality_logits"]
            quality_score = estimator_outputs["quality_score"]
            learned_gate = estimator_outputs["learned_quality_gate"]
            quality_gate_delta = estimator_outputs.get("quality_gate_delta")
            learned_gate_for_main = learned_gate.detach()
        else:
            learned_gate_for_main = static_gate

        if self.quality_gate_blend_static:
            final_gate = (
                self.quality_gate_static_blend_alpha * static_gate
                + (1.0 - self.quality_gate_static_blend_alpha) * learned_gate_for_main
            )
        else:
            final_gate = learned_gate_for_main
        final_gate = final_gate.clamp(0.0, 1.0)
        if self.station_quality_gate_observed_only:
            passthrough_gate = final_gate.new_ones(final_gate.shape)
            final_gate = torch.where(observed_mask_f > 0.5, final_gate, passthrough_gate)
            if learned_gate is not None:
                learned_gate = torch.where(observed_mask_f > 0.5, learned_gate, passthrough_gate)
            if quality_score is not None:
                quality_score = torch.where(observed_mask_f > 0.5, quality_score, passthrough_gate)
            if quality_gate_delta is not None:
                zero_delta = quality_gate_delta.new_zeros(quality_gate_delta.shape)
                quality_gate_delta = torch.where(
                    observed_mask_f > 0.5, quality_gate_delta, zero_delta
                )

        return {
            "static_quality_gate": static_gate,
            "learned_quality_gate": learned_gate,
            "final_quality_gate": final_gate,
            "quality_logits": quality_logits,
            "quality_score": quality_score,
            "quality_gate_delta": quality_gate_delta,
        }

    def _resolve_station_quality_tier_inputs(
        self,
        *,
        ref_tensor: torch.Tensor,
        station_quality_observed_code: Optional[torch.Tensor],
        station_quality_tier: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        tier_source = (
            station_quality_observed_code
            if station_quality_observed_code is not None
            else station_quality_tier
        )
        if tier_source is None:
            return None, None
        tier = tier_source.to(device=ref_tensor.device, dtype=torch.long)
        if tier.dim() > 1:
            tier = tier.view(tier.shape[0], -1)[:, 0]
        valid_tier = tier >= 0
        return tier.clamp(min=0, max=2), valid_tier

    def _compute_station_static_quality_gate(
        self,
        *,
        ref_tensor: Optional[torch.Tensor],
        station_quality_observed_code: Optional[torch.Tensor],
        station_quality_tier: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if (
            ref_tensor is None
            or (not self.enable_station_quality_gate)
            or self.station_quality_gate is None
        ):
            return None
        tier_clamped, valid_tier = self._resolve_station_quality_tier_inputs(
            ref_tensor=ref_tensor,
            station_quality_observed_code=station_quality_observed_code,
            station_quality_tier=station_quality_tier,
        )
        if tier_clamped is None:
            return None
        static_gate = self.station_quality_gate(tier_clamped).clamp(0.0, 1.0)
        if torch.is_tensor(valid_tier) and bool((~valid_tier).any().item()):
            static_gate = torch.where(
                valid_tier,
                static_gate,
                static_gate.new_ones(static_gate.shape),
            )
        return static_gate

    def _build_station_legacy_equivalent_core(
        self,
        *,
        station_tokens_day: Optional[torch.Tensor],
        station_mask_day: Optional[torch.Tensor],
        station_quality_ctx: Optional[torch.Tensor],
        station_quality_energy: Optional[torch.Tensor],
        station_valid_ratio: Optional[torch.Tensor],
        station_recent_days: Optional[torch.Tensor],
        station_last_delta_days: Optional[torch.Tensor],
        station_observed_mask: Optional[torch.Tensor],
        station_quality_observed_code: Optional[torch.Tensor],
        station_quality_tier: Optional[torch.Tensor],
        station_prior_ctx: Optional[torch.Tensor],
        ref_tensor: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        batch_size = int(ref_tensor.shape[0])
        station_tokens_proj = None
        station_valid = None
        station_pred_ctx = None
        if station_tokens_day is not None and self.station_to_context is not None:
            station_tokens_proj = self.station_to_context(station_tokens_day)
            if station_mask_day is not None:
                station_valid = station_mask_day.sum(dim=1) > 0
                station_pred_ctx = self._pool_masked_tokens(station_tokens_proj, station_mask_day)

        gate_ref = station_pred_ctx if station_pred_ctx is not None else station_prior_ctx
        static_gate = self._compute_station_static_quality_gate(
            ref_tensor=gate_ref,
            station_quality_observed_code=station_quality_observed_code,
            station_quality_tier=station_quality_tier,
        )
        pred_gate_outputs = self._estimate_station_prediction_gate(
            ref_tensor=gate_ref,
            station_quality_ctx=station_quality_ctx,
            station_quality_energy=station_quality_energy,
            station_valid_ratio=station_valid_ratio,
            static_quality_gate=static_gate,
            station_recent_days=station_recent_days,
            station_last_delta_days=station_last_delta_days,
            station_observed_mask=station_observed_mask,
            station_quality_observed_code=station_quality_observed_code,
            station_quality_tier=station_quality_tier,
        )
        pred_static_gate = pred_gate_outputs["station_pred_static_gate"]
        pred_dynamic_gate = pred_gate_outputs["station_pred_dynamic_gate"]
        pred_final_gate = pred_gate_outputs["station_pred_final_gate"]
        gate_for_context = pred_final_gate if pred_final_gate is not None else pred_static_gate

        station_missing_ctx = None
        if self.station_missing_context is not None and gate_ref is not None:
            station_missing_ctx = self.station_missing_context.to(
                device=gate_ref.device, dtype=gate_ref.dtype
            )

        station_quality_ctx_effective = station_quality_ctx
        if (
            self.enable_station_legacy_equivalent_core
            and self.station_legacy_use_static_quality_gate
            and gate_for_context is not None
            and station_missing_ctx is not None
        ):
            gate_token = gate_for_context.view(-1, 1, 1)
            gate_ctx = gate_for_context.view(-1, 1)
            if station_tokens_proj is not None:
                station_tokens_proj = gate_token * station_tokens_proj + (
                    1.0 - gate_token
                ) * station_missing_ctx.view(1, 1, -1)
                if station_mask_day is not None:
                    station_pred_ctx = self._pool_masked_tokens(
                        station_tokens_proj, station_mask_day
                    )
            if station_pred_ctx is not None:
                station_pred_ctx = gate_ctx * station_pred_ctx + (
                    1.0 - gate_ctx
                ) * station_missing_ctx.view(1, -1)
            if station_quality_ctx_effective is not None:
                station_quality_ctx_effective = gate_ctx * station_quality_ctx_effective + (
                    1.0 - gate_ctx
                ) * station_missing_ctx.view(1, -1)
            if station_valid is not None:
                station_valid = station_valid & (
                    gate_for_context > self.station_legacy_gate_threshold
                )

        if station_prior_ctx is not None and self.station_prior_fallback_context_enabled:
            if station_valid_ratio is None:
                prior_mix = station_prior_ctx.new_ones((station_prior_ctx.shape[0], 1))
            else:
                prior_mix = (1.0 - station_valid_ratio).clamp(0.0, 1.0)
                if self.station_prior_fallback_blend_power != 1.0:
                    prior_mix = torch.pow(prior_mix, self.station_prior_fallback_blend_power)
                prior_mix = prior_mix.unsqueeze(-1)
            if station_pred_ctx is None:
                station_pred_ctx = station_prior_ctx
            else:
                station_pred_ctx = (
                    1.0 - prior_mix
                ) * station_pred_ctx + prior_mix * station_prior_ctx
            if station_quality_ctx_effective is None:
                station_quality_ctx_effective = station_prior_ctx
            else:
                station_quality_ctx_effective = (
                    1.0 - prior_mix
                ) * station_quality_ctx_effective + prior_mix * station_prior_ctx
            if station_valid is None:
                station_valid = torch.ones(
                    (station_prior_ctx.shape[0],),
                    dtype=torch.bool,
                    device=station_prior_ctx.device,
                )
            else:
                station_valid = station_valid | (prior_mix.squeeze(-1) > 0.0)

        if station_pred_ctx is None:
            station_pred_ctx = ref_tensor.new_zeros((batch_size, self.context_d))
        station_core_summary = station_pred_ctx
        if station_quality_ctx_effective is None:
            station_quality_ctx_effective = station_core_summary.new_zeros(
                station_core_summary.shape
            )
        return {
            "station_pred_ctx": station_pred_ctx,
            "station_pred_static_gate": pred_static_gate,
            "station_pred_dynamic_gate": pred_dynamic_gate,
            "station_pred_final_gate": pred_final_gate,
            "station_tokens_proj": station_tokens_proj,
            "station_valid": station_valid,
            "station_core_summary": station_core_summary,
            "station_quality_ctx_effective": station_quality_ctx_effective,
        }

    def _estimate_station_prediction_gate(
        self,
        *,
        ref_tensor: Optional[torch.Tensor],
        station_quality_ctx: Optional[torch.Tensor],
        station_quality_energy: Optional[torch.Tensor],
        station_valid_ratio: Optional[torch.Tensor],
        static_quality_gate: Optional[torch.Tensor],
        station_recent_days: Optional[torch.Tensor],
        station_last_delta_days: Optional[torch.Tensor],
        station_observed_mask: Optional[torch.Tensor],
        station_quality_observed_code: Optional[torch.Tensor],
        station_quality_tier: Optional[torch.Tensor],
    ) -> Dict[str, Optional[torch.Tensor]]:
        if ref_tensor is None:
            return {
                "station_pred_static_gate": None,
                "station_pred_dynamic_gate": None,
                "station_pred_final_gate": None,
            }
        batch_size = int(ref_tensor.shape[0])
        static_gate = (
            static_quality_gate
            if static_quality_gate is not None
            else ref_tensor.new_ones((batch_size,))
        )
        quality_ctx = (
            station_quality_ctx
            if station_quality_ctx is not None
            else ref_tensor.new_zeros((batch_size, self.context_d))
        )
        quality_energy = (
            station_quality_energy
            if station_quality_energy is not None
            else ref_tensor.new_zeros((batch_size,))
        )
        valid_ratio = (
            station_valid_ratio
            if station_valid_ratio is not None
            else ref_tensor.new_zeros((batch_size,))
        )
        recent_days = (
            station_recent_days
            if station_recent_days is not None
            else ref_tensor.new_zeros((batch_size,))
        )
        last_delta_days = (
            station_last_delta_days
            if station_last_delta_days is not None
            else ref_tensor.new_full((batch_size,), float(self.station_presence_window_days))
        )
        observed_mask = (
            station_observed_mask if station_observed_mask is not None else (valid_ratio > 0.0)
        )
        tier_clamped, _ = self._resolve_station_quality_tier_inputs(
            ref_tensor=ref_tensor,
            station_quality_observed_code=station_quality_observed_code,
            station_quality_tier=station_quality_tier,
        )
        if tier_clamped is None:
            quality_tier_norm = ref_tensor.new_full((batch_size,), 0.5)
        else:
            quality_tier_norm = (
                tier_clamped.to(device=ref_tensor.device, dtype=ref_tensor.dtype) / 2.0
            )
        presence_window = max(float(self.station_presence_window_days), 1.0)
        recent_days_norm = recent_days.clamp(min=0.0, max=presence_window) / presence_window
        last_delta_norm = torch.log1p(
            last_delta_days.clamp(min=0.0, max=presence_window)
        ) / math.log1p(presence_window)
        observed_mask_f = observed_mask.to(device=ref_tensor.device, dtype=ref_tensor.dtype).view(
            -1
        )

        dynamic_gate = None
        if (
            self.enable_station_prediction_gate
            and self.station_prediction_gate_mode in {"dynamic", "blend"}
            and self.station_pred_quality_estimator is not None
        ):
            estimator_outputs = self.station_pred_quality_estimator(
                quality_context=quality_ctx,
                quality_energy=quality_energy,
                valid_ratio=valid_ratio,
                static_gate=static_gate,
                recent_days_norm=recent_days_norm,
                last_delta_norm=last_delta_norm,
                observed_mask=observed_mask_f,
                quality_tier_norm=quality_tier_norm,
            )
            dynamic_gate = estimator_outputs["quality_score"].clamp(0.0, 1.0)

        mode = (
            self.station_prediction_gate_mode if self.enable_station_prediction_gate else "static"
        )
        if mode == "dynamic":
            final_gate = dynamic_gate if dynamic_gate is not None else static_gate
        elif mode == "blend":
            if dynamic_gate is None:
                final_gate = static_gate
            else:
                alpha = self.station_prediction_gate_blend_alpha
                final_gate = alpha * static_gate + (1.0 - alpha) * dynamic_gate
        else:
            final_gate = static_gate
        final_gate = final_gate.clamp(0.0, 1.0)
        if self.station_prediction_gate_supervise_observed_only:
            passthrough_gate = final_gate.new_ones(final_gate.shape)
            final_gate = torch.where(observed_mask_f > 0.5, final_gate, passthrough_gate)
            static_gate = torch.where(observed_mask_f > 0.5, static_gate, passthrough_gate)
            if dynamic_gate is not None:
                dynamic_gate = torch.where(observed_mask_f > 0.5, dynamic_gate, passthrough_gate)

        return {
            "station_pred_static_gate": static_gate,
            "station_pred_dynamic_gate": dynamic_gate,
            "station_pred_final_gate": final_gate,
        }

    def _build_station_pred_context(
        self,
        *,
        station_tokens_day: Optional[torch.Tensor],
        station_mask_day: Optional[torch.Tensor],
        station_quality_ctx: Optional[torch.Tensor],
        station_quality_energy: Optional[torch.Tensor],
        station_valid_ratio: Optional[torch.Tensor],
        station_recent_days: Optional[torch.Tensor],
        station_last_delta_days: Optional[torch.Tensor],
        station_observed_mask: Optional[torch.Tensor],
        station_quality_observed_code: Optional[torch.Tensor],
        station_quality_tier: Optional[torch.Tensor],
        station_prior_ctx: Optional[torch.Tensor],
    ) -> Dict[str, Optional[torch.Tensor]]:
        station_tokens_proj = None
        station_valid = None
        pooled_prelim = None
        if station_tokens_day is not None and self.station_to_context is not None:
            station_tokens_proj = self.station_to_context(station_tokens_day)
            if station_mask_day is not None:
                station_valid = station_mask_day.sum(dim=1) > 0
                pooled_prelim = self._pool_masked_tokens(station_tokens_proj, station_mask_day)

        pred_ref_tensor = pooled_prelim
        if pred_ref_tensor is None and station_quality_ctx is not None:
            pred_ref_tensor = station_quality_ctx
        if pred_ref_tensor is None and station_prior_ctx is not None:
            pred_ref_tensor = station_prior_ctx

        static_quality_gate = self._compute_station_static_quality_gate(
            ref_tensor=pred_ref_tensor,
            station_quality_observed_code=station_quality_observed_code,
            station_quality_tier=station_quality_tier,
        )
        pred_gate_outputs = self._estimate_station_prediction_gate(
            ref_tensor=pred_ref_tensor,
            station_quality_ctx=station_quality_ctx,
            station_quality_energy=station_quality_energy,
            station_valid_ratio=station_valid_ratio,
            static_quality_gate=static_quality_gate,
            station_recent_days=station_recent_days,
            station_last_delta_days=station_last_delta_days,
            station_observed_mask=station_observed_mask,
            station_quality_observed_code=station_quality_observed_code,
            station_quality_tier=station_quality_tier,
        )
        pred_final_gate = pred_gate_outputs["station_pred_final_gate"]

        station_missing_ctx = None
        if self.station_missing_context is not None and pred_ref_tensor is not None:
            station_missing_ctx = self.station_missing_context.to(
                device=pred_ref_tensor.device, dtype=pred_ref_tensor.dtype
            )

        station_tokens_pred = station_tokens_proj
        if (
            station_tokens_pred is not None
            and station_missing_ctx is not None
            and pred_final_gate is not None
        ):
            gate = pred_final_gate.view(-1, 1, 1)
            station_tokens_pred = gate * station_tokens_pred + (
                1.0 - gate
            ) * station_missing_ctx.view(1, 1, -1)
            if station_valid is not None:
                station_valid = station_valid & (pred_final_gate > 0.5)

        station_pred_ctx = None
        if station_tokens_pred is not None and station_mask_day is not None:
            station_pred_ctx = self._pool_masked_tokens(station_tokens_pred, station_mask_day)

        if (
            station_pred_ctx is not None
            and station_missing_ctx is not None
            and pred_final_gate is not None
        ):
            gate = pred_final_gate.view(-1, 1)
            station_pred_ctx = gate * station_pred_ctx + (1.0 - gate) * station_missing_ctx.view(
                1, -1
            )

        if station_prior_ctx is not None and self.station_prior_fallback_context_enabled:
            if station_valid_ratio is None:
                prior_mix = station_prior_ctx.new_ones((station_prior_ctx.shape[0], 1))
            else:
                prior_mix = (1.0 - station_valid_ratio).clamp(0.0, 1.0)
                if self.station_prior_fallback_blend_power != 1.0:
                    prior_mix = torch.pow(prior_mix, self.station_prior_fallback_blend_power)
                prior_mix = prior_mix.unsqueeze(-1)
            if station_pred_ctx is None:
                station_pred_ctx = station_prior_ctx
            else:
                station_pred_ctx = (
                    1.0 - prior_mix
                ) * station_pred_ctx + prior_mix * station_prior_ctx
            if station_valid is None:
                station_valid = torch.ones(
                    (station_prior_ctx.shape[0],),
                    dtype=torch.bool,
                    device=station_prior_ctx.device,
                )
            else:
                station_valid = station_valid | (prior_mix.squeeze(-1) > 0.0)

        if station_pred_ctx is None and pred_ref_tensor is not None:
            station_pred_ctx = pred_ref_tensor.new_zeros((pred_ref_tensor.shape[0], self.context_d))

        return {
            "station_pred_ctx": station_pred_ctx,
            "station_pred_static_gate": pred_gate_outputs["station_pred_static_gate"],
            "station_pred_dynamic_gate": pred_gate_outputs["station_pred_dynamic_gate"],
            "station_pred_final_gate": pred_gate_outputs["station_pred_final_gate"],
            "station_tokens_proj": station_tokens_proj,
            "station_valid": station_valid,
        }

    @staticmethod
    def _pool_masked_tokens(
        tokens: Optional[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """对带 mask 的 token 做稳定池化，避免空窗口产生异常值。"""
        if tokens is None or mask is None:
            return None
        mask_f = mask.to(device=tokens.device, dtype=tokens.dtype)
        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        pooled = (tokens * mask_f.unsqueeze(-1)).sum(dim=1) / denom
        valid = (mask_f.sum(dim=1, keepdim=True) > 0).to(dtype=tokens.dtype)
        return pooled * valid

    def _maybe_detach_station_context(
        self, context: Optional[torch.Tensor]
    ) -> Optional[torch.Tensor]:
        """对 station side-condition 强制执行硬 detach。"""
        if context is None:
            return None
        return context.detach()

    @staticmethod
    def _flatten_monitor_tensor(
        value: Optional[torch.Tensor | Tuple[torch.Tensor, ...]],
    ) -> Optional[torch.Tensor]:
        """把不同任务形态的输出拍平成一维张量，便于做稳健诊断统计。"""
        if value is None:
            return None
        if torch.is_tensor(value):
            if value.numel() == 0:
                return None
            return torch.nan_to_num(
                value.detach().float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).reshape(-1)
        if isinstance(value, (tuple, list)):
            chunks = []
            for item in value:
                flat = RiceRoleNet._flatten_monitor_tensor(item)
                if flat is not None:
                    chunks.append(flat)
            if not chunks:
                return None
            return torch.cat(chunks, dim=0)
        return None

    def _build_structured_diagnostics(
        self,
        *,
        ref_tensor: torch.Tensor,
        base: Optional[torch.Tensor | Tuple[torch.Tensor, ...]],
        residual_raw: Optional[torch.Tensor | Tuple[torch.Tensor, ...]],
        residual: Optional[torch.Tensor | Tuple[torch.Tensor, ...]],
        residual_global_scale: Optional[torch.Tensor],
        residual_local_scale: Optional[torch.Tensor],
        residual_scale: Optional[torch.Tensor],
        station_quality_gate: Optional[torch.Tensor] = None,
        station_quality_branch_gate: Optional[torch.Tensor] = None,
        station_quality_energy: Optional[torch.Tensor] = None,
        static_quality_gate: Optional[torch.Tensor] = None,
        learned_quality_gate: Optional[torch.Tensor] = None,
        final_quality_gate: Optional[torch.Tensor] = None,
        station_memory_attn_mean: Optional[torch.Tensor] = None,
        station_memory_attn_max: Optional[torch.Tensor] = None,
        station_memory_delta_norm: Optional[torch.Tensor] = None,
        trend_memory_usage: Optional[torch.Tensor] = None,
        quality_memory_usage: Optional[torch.Tensor] = None,
        sat_core_ctx: Optional[torch.Tensor] = None,
        sat_exec_ctx: Optional[torch.Tensor] = None,
        sat_refined_ctx: Optional[torch.Tensor] = None,
        img_core_feat: Optional[torch.Tensor] = None,
        img_core_feat_ctx: Optional[torch.Tensor] = None,
        img_exec_feat: Optional[torch.Tensor] = None,
        station_core_summary: Optional[torch.Tensor] = None,
        station_pred_ctx: Optional[torch.Tensor] = None,
        station_pred_final_gate: Optional[torch.Tensor] = None,
        sat_refine_gate_img: Optional[torch.Tensor] = None,
        sat_refine_gate_station_trend: Optional[torch.Tensor] = None,
        sat_refine_gate_station_quality: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """构建结构化主路径诊断标量，供训练和评估阶段直接聚合。"""

        def _abs_mean(value) -> torch.Tensor:
            flat = self._flatten_monitor_tensor(value)
            if flat is None:
                return ref_tensor.new_zeros(())
            return flat.to(device=ref_tensor.device).abs().mean()

        def _mean(value) -> torch.Tensor:
            flat = self._flatten_monitor_tensor(value)
            if flat is None:
                return ref_tensor.new_zeros(())
            return flat.to(device=ref_tensor.device).mean()

        def _std(value) -> torch.Tensor:
            flat = self._flatten_monitor_tensor(value)
            if flat is None or flat.numel() <= 1:
                return ref_tensor.new_zeros(())
            return flat.to(device=ref_tensor.device).std(unbiased=False)

        def _max(value) -> torch.Tensor:
            flat = self._flatten_monitor_tensor(value)
            if flat is None:
                return ref_tensor.new_zeros(())
            return flat.to(device=ref_tensor.device).max()

        def _feature_norm(value) -> torch.Tensor:
            if not torch.is_tensor(value) or value.numel() == 0:
                return ref_tensor.new_zeros(())
            tensor = value.to(device=ref_tensor.device)
            if tensor.dim() == 0:
                return tensor.abs()
            if tensor.dim() == 1:
                return tensor.abs().mean()
            flat = tensor.reshape(tensor.shape[0], -1)
            return flat.norm(dim=1).mean()

        base_abs_mean = _abs_mean(base)
        residual_raw_abs_mean = _abs_mean(residual_raw)
        residual_abs_mean = _abs_mean(residual)
        residual_to_base_ratio = residual_abs_mean / base_abs_mean.clamp(min=1e-6)
        quality_gate_ref = (
            station_quality_gate
            if torch.is_tensor(station_quality_gate)
            else station_quality_branch_gate
        )
        final_gate_ref = (
            final_quality_gate if torch.is_tensor(final_quality_gate) else quality_gate_ref
        )
        sat_exec_delta = (
            sat_exec_ctx - sat_core_ctx
            if torch.is_tensor(sat_exec_ctx) and torch.is_tensor(sat_core_ctx)
            else None
        )
        sat_refined_delta = (
            sat_refined_ctx - sat_core_ctx
            if torch.is_tensor(sat_refined_ctx) and torch.is_tensor(sat_core_ctx)
            else None
        )
        img_core_ctx_delta = (
            img_core_feat_ctx - img_core_feat
            if torch.is_tensor(img_core_feat_ctx) and torch.is_tensor(img_core_feat)
            else None
        )
        img_exec_delta = (
            img_exec_feat - img_core_feat
            if torch.is_tensor(img_exec_feat) and torch.is_tensor(img_core_feat)
            else None
        )

        return {
            "base_abs_mean": base_abs_mean,
            "residual_raw_abs_mean": residual_raw_abs_mean,
            "residual_abs_mean": residual_abs_mean,
            "residual_to_base_ratio": residual_to_base_ratio,
            "sat_core_norm": _feature_norm(sat_core_ctx),
            "sat_exec_norm": _feature_norm(sat_exec_ctx),
            "sat_refined_norm": _feature_norm(sat_refined_ctx),
            "img_core_norm": _feature_norm(img_core_feat),
            "img_core_ctx_norm": _feature_norm(img_core_feat_ctx),
            "img_exec_norm": _feature_norm(img_exec_feat),
            "station_core_norm": _feature_norm(station_core_summary),
            "station_pred_ctx_norm": _feature_norm(station_pred_ctx),
            "sat_exec_delta_norm": _feature_norm(sat_exec_delta),
            "sat_refined_delta_norm": _feature_norm(sat_refined_delta),
            "img_core_ctx_delta_norm": _feature_norm(img_core_ctx_delta),
            "img_exec_delta_norm": _feature_norm(img_exec_delta),
            "sat_refine_gate_img_mean": _mean(sat_refine_gate_img),
            "sat_refine_gate_img_max": _max(sat_refine_gate_img),
            "sat_refine_gate_station_trend_mean": _mean(sat_refine_gate_station_trend),
            "sat_refine_gate_station_trend_max": _max(sat_refine_gate_station_trend),
            "sat_refine_gate_station_quality_mean": _mean(sat_refine_gate_station_quality),
            "sat_refine_gate_station_quality_max": _max(sat_refine_gate_station_quality),
            "station_quality_gate_mean": _mean(final_gate_ref),
            "station_quality_gate_max": _max(quality_gate_ref),
            "station_quality_energy_mean": _mean(station_quality_energy),
            "residual_global_scale_mean": _mean(residual_global_scale),
            "residual_local_scale_mean": _mean(residual_local_scale),
            "residual_scale_mean": _mean(residual_scale),
            "residual_scale_std": _std(residual_scale),
            "station_memory_attn_mean": _mean(station_memory_attn_mean),
            "station_memory_attn_max": _max(station_memory_attn_max),
            "station_memory_delta_norm": _mean(station_memory_delta_norm),
            "trend_memory_usage": _mean(trend_memory_usage),
            "quality_memory_usage": _mean(quality_memory_usage),
            "static_quality_gate_mean": _mean(static_quality_gate),
            "learned_quality_gate_mean": _mean(learned_quality_gate),
            "final_quality_gate_mean": _mean(final_gate_ref),
            "station_pred_gate_mean": _mean(station_pred_final_gate),
            "station_pred_gate_max": _max(station_pred_final_gate),
        }

    def _resolve_view_count(self, image_cfg: dict) -> int:
        path_cols = image_cfg.get("path_cols", [])
        if path_cols:
            return len(path_cols)
        if self.view_angles_deg:
            return len(self.view_angles_deg)
        return 0

    @staticmethod
    def _infer_view_angles_from_path_cols(path_cols: List[str]) -> List[float]:
        """从图像路径列名中推断数值化视角角度。"""
        angles: List[float] = []
        for col in path_cols:
            matches = re.findall(r"(\d+)", str(col))
            if not matches:
                raise ValueError(f"Cannot infer view angle from path column: {col}")
            angle = float(matches[-1])
            angles.append(angle)
        return angles

    def _get_view_embedding(
        self, num_views: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        if self.view_encoding == "index":
            if self.view_embed is None:
                raise RuntimeError("view_embed not initialized")
            if num_views != self.view_embed.num_embeddings:
                raise ValueError("view count mismatch with view_embed")
            view_ids = torch.arange(num_views, device=device)
            return self.view_embed(view_ids).to(dtype)
        if self.view_encoding == "angle":
            if self.view_angle_fc is None or not hasattr(self, "view_angle_feat"):
                raise RuntimeError("view_angle_fc not initialized")
            if num_views != int(self.view_angle_feat.shape[0]):
                raise ValueError("view count mismatch with view_angles_deg")
            angle_feat = self.view_angle_feat.to(device=device, dtype=dtype)
            return self.view_angle_fc(angle_feat)
        raise ValueError(f"Unknown view_encoding: {self.view_encoding}")

    def _apply_view_encoding(self, feats: torch.Tensor, img_mask: torch.Tensor) -> torch.Tensor:
        if self.view_encoding == "none":
            return feats
        b, v, _ = feats.shape
        view_emb = self._get_view_embedding(v, feats.device, feats.dtype)
        view_emb = view_emb.unsqueeze(0).expand(b, -1, -1)
        if img_mask is not None:
            view_emb = view_emb * img_mask.unsqueeze(-1)
        return feats + view_emb

    def _apply_view_dropout(self, img_mask: torch.Tensor) -> torch.Tensor:
        if not self.training or self.view_dropout_p <= 0.0:
            return img_mask
        if img_mask is None:
            return img_mask
        keep_mask = img_mask.clone()
        # 结构性阻塞修补：
        # img_mask 在部分路径下是 bool / 整型 mask，直接 rand_like(mask) 在 CUDA 上会触发非法参数。
        # 这里显式用 float32 采样随机数，不改变 view dropout 数学语义，只消除 dtype 依赖。
        rand = torch.rand(
            keep_mask.shape,
            device=keep_mask.device,
            dtype=torch.float32,
        )
        drop = (rand < self.view_dropout_p) & (keep_mask > 0)
        keep_mask[drop] = 0.0
        valid = img_mask.sum(dim=1)
        dropped = keep_mask.sum(dim=1) <= 0
        if dropped.any() and (valid > 0).any():
            for i in torch.where(dropped & (valid > 0))[0].tolist():
                valid_idx = torch.where(img_mask[i] > 0)[0]
                if len(valid_idx) > 0:
                    keep_mask[i, valid_idx[0]] = 1.0
        return keep_mask

    def _encode_image_view_tokens(
        self,
        images: torch.Tensor,
        img_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """先得到纯 image encoder 的 per-view token，不在这里引入跨模态上下文。"""
        b, v, c, h, w = images.shape
        img_mask = self._apply_view_dropout(img_mask)

        flat = images.view(b * v, c, h, w)
        mask_flat = img_mask.view(-1)
        feats_cb = flat.new_zeros((b * v, self.image_backbone.out_dim))
        if mask_flat.any().item():
            valid_idx = mask_flat > 0.5
            feats_valid = self.image_backbone(flat[valid_idx])
            feats_cb = feats_valid.new_zeros((b * v, self.image_backbone.out_dim))
            feats_cb[valid_idx] = feats_valid
        feats_cb = feats_cb.view(b, v, -1)

        view_tokens = self.image_view_proj(feats_cb)
        view_tokens = self._apply_view_encoding(view_tokens, img_mask)

        if self.use_cross_view and self.cross_view_encoder is not None:
            valid = img_mask.sum(dim=1) > 0
            if valid.any():
                if valid.all():
                    key_padding_mask = img_mask <= 0.0
                    view_tokens = self.cross_view_encoder(
                        view_tokens, src_key_padding_mask=key_padding_mask
                    )
                else:
                    tokens_out = view_tokens.new_zeros(view_tokens.shape)
                    key_padding_mask = img_mask[valid] <= 0.0
                    tokens_out[valid] = self.cross_view_encoder(
                        view_tokens[valid], src_key_padding_mask=key_padding_mask
                    )
                    view_tokens = tokens_out
            else:
                view_tokens = view_tokens * 0.0
        return view_tokens, img_mask

    def _pool_image_view_tokens(
        self,
        view_tokens: torch.Tensor,
        img_mask: torch.Tensor,
        img_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """对纯 image 的 view token 做聚合。

        attn_ctx 在这里最多只做“Satellite 引导的视角权重分配”，
        不允许把其他模态塞回 image encoder 本体。
        """
        b = int(view_tokens.shape[0])
        mask_2d = img_mask.to(dtype=view_tokens.dtype)
        mask_sum = mask_2d.sum(dim=1, keepdim=True)

        if self.view_pooling == "attn":
            if self.view_attn is None:
                raise RuntimeError("view_attn not initialized")
            scores = self.view_attn(view_tokens).squeeze(-1)
            scores = scores.masked_fill(mask_2d <= 0.0, -1e4)
            weights = torch.softmax(scores, dim=1)
            weights = weights * mask_2d
            weights_sum = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
            weights = weights / weights_sum
            pooled = (view_tokens * weights.unsqueeze(-1)).sum(dim=1)
        elif self.view_pooling == "attn_ctx":
            if self.view_ctx_q is None or self.view_ctx_k is None:
                raise RuntimeError("view_ctx_q/view_ctx_k not initialized")
            if img_context is None:
                img_context = view_tokens.new_zeros((b, self.view_embed_dim))
            if int(img_context.shape[-1]) == self.view_embed_dim:
                q = self.view_ctx_q(img_context)
            elif self.view_ctx_sat_q is not None and int(img_context.shape[-1]) == self.context_d:
                q = self.view_ctx_sat_q(img_context)
            else:
                raise RuntimeError(
                    f"attn_ctx img_context dim mismatch: got {int(img_context.shape[-1])}, "
                    f"expected {self.view_embed_dim} or {self.context_d}"
                )
            k = self.view_ctx_k(view_tokens)
            scores = (k * q.unsqueeze(1)).sum(dim=-1) / math.sqrt(self.view_embed_dim)
            scores = scores.masked_fill(mask_2d <= 0.0, -1e4)
            weights = torch.softmax(scores, dim=1)
            weights = weights * mask_2d
            weights_sum = weights.sum(dim=1, keepdim=True).clamp(min=1.0)
            weights = weights / weights_sum
            pooled = (view_tokens * weights.unsqueeze(-1)).sum(dim=1)
        else:
            masked = view_tokens * mask_2d.unsqueeze(-1)
            denom = mask_sum.clamp(min=1.0)
            pooled = masked.sum(dim=1) / denom
            weights = mask_2d / denom

        img_emb = self.image_proj(pooled)
        valid = (mask_sum > 0).float()
        img_emb = img_emb * valid
        return img_emb, weights

    def _encode_images(
        self,
        images: torch.Tensor,
        img_mask: torch.Tensor,
        img_context: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """编码样本级多视角图像，并返回聚合后的图像特征与诊断中间量。"""
        view_tokens, img_mask = self._encode_image_view_tokens(images, img_mask)
        img_emb, view_weights = self._pool_image_view_tokens(
            view_tokens,
            img_mask,
            img_context=img_context,
        )
        return img_emb, view_tokens, img_mask, view_weights

    def _encode_satellite_tabular(
        self,
        sat_tab_num: Optional[torch.Tensor],
        sat_tab_cat: Optional[torch.Tensor],
        sat_present: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """编码卫星表格输入，并返回特征向量与存在性掩码。"""
        if not self.modalities.get("satellite", True):
            return None, None
        if sat_tab_num is None:
            return None, None

        sat_emb = self.sat_tab_encoder(sat_tab_num, sat_tab_cat)
        if sat_present is None:
            present = (sat_tab_num.abs().sum(dim=1) > 0).float().unsqueeze(1)
        else:
            present = sat_present.float()
            if present.ndim == 1:
                present = present.unsqueeze(1)
        sat_emb = sat_emb * present
        return sat_emb, present

    def _run_temporal_encoder(
        self,
        encoder: TemporalEncoder,
        tokens: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """只对有效样本运行时序编码器，避免全空 mask 触发 NaN。"""
        valid = mask.sum(dim=1) > 0
        if valid.any():
            if valid.all():
                return encoder(tokens, mask)
            out = tokens.new_zeros(tokens.shape)
            out[valid] = encoder(tokens[valid], mask[valid])
            return out
        return tokens * 0.0

    def set_station_prior_global_scale(self, scale: float) -> None:
        self.station_prior_global_scale = float(min(max(float(scale), 0.0), 1.0))

    def _effective_station_prior_alphas(
        self,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.station_prior_alpha_frame is None or self.station_prior_alpha_day is None:
            return None, None
        alpha_frame = self.station_prior_alpha_frame.clamp(
            min=self.station_prior_alpha_min,
            max=self.station_prior_alpha_frame_max,
        )
        alpha_day = self.station_prior_alpha_day.clamp(
            min=self.station_prior_alpha_min,
            max=self.station_prior_alpha_day_max,
        )
        if self.station_prior_alpha_day_to_frame_max_ratio > 0.0:
            ratio_cap = torch.clamp(
                alpha_frame * self.station_prior_alpha_day_to_frame_max_ratio,
                min=self.station_prior_alpha_min,
                max=self.station_prior_alpha_day_max,
            )
            alpha_day = torch.minimum(alpha_day, ratio_cap)
        prior_scale = float(min(max(getattr(self, "station_prior_global_scale", 1.0), 0.0), 1.0))
        alpha_frame = alpha_frame * prior_scale
        alpha_day = alpha_day * prior_scale
        return alpha_frame, alpha_day

    def _station_prior_coverage_scale(self, mask: torch.Tensor) -> torch.Tensor:
        if not self.station_prior_coverage_adaptive:
            return mask.new_ones((mask.shape[0], 1))
        valid_ratio = mask.float().mean(dim=1, keepdim=True).clamp(0.0, 1.0)
        attenuation = torch.pow(
            1.0 - valid_ratio,
            self.station_prior_coverage_power,
        )
        min_scale = self.station_prior_coverage_min_scale
        return min_scale + (1.0 - min_scale) * attenuation

    def _encode_station_legacy(
        self,
        images: torch.Tensor,
        delta_days: torch.Tensor,
        mask: torch.Tensor,
        station_hour: Optional[torch.Tensor] = None,
        station_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """兼容旧路径：编码站点图像并返回日级与帧级 token。"""
        if not self.modalities.get("station", True):
            return None, None, None, None
        b, t, c, h, w = images.shape
        flat = images.view(b * t, c, h, w)
        mask_flat = mask.view(-1)
        feats = flat.new_zeros((b * t, self.station_backbone.out_dim))
        if mask_flat.any().item():
            valid_idx = mask_flat > 0.5
            feats_valid = self.station_backbone(flat[valid_idx])
            feats = feats_valid.new_zeros((b * t, self.station_backbone.out_dim))
            feats[valid_idx] = feats_valid
        feats = feats.view(b, t, -1)
        feats = self.station_proj(feats)

        # 按窗口长度归一化站点相对天数。
        denom = float(max(int(getattr(self, "station_window_days", 60)), 1))
        delta_norm = (delta_days / denom).clamp(0.0, 1.0)

        # frame-level token (pre-aggregation)
        frame_tokens_pre = feats + self.station_time_embed(delta_norm)
        frame_mask = mask
        alpha_frame_eff, alpha_day_eff = self._effective_station_prior_alphas()
        if station_prior is not None and alpha_frame_eff is not None:
            frame_prior_scale = self._station_prior_coverage_scale(frame_mask).unsqueeze(-1)
            frame_tokens_pre = frame_tokens_pre + (
                alpha_frame_eff
                * station_prior.unsqueeze(1)
                * frame_prior_scale
                * frame_mask.unsqueeze(-1)
            )

        station_tokens_day: Optional[torch.Tensor] = None
        station_mask_day: Optional[torch.Tensor] = None

        if self.station_aggregate_per_day:
            # Expect T == max_days * frames_per_day when day aggregation is enabled.
            expected = int(self.station_max_days) * int(self.station_frames_per_day)
            if t != expected:
                raise ValueError(
                    f"station_aggregate_per_day=True but T={t} != max_days*frames_per_day={expected}"
                )

            max_days = int(self.station_max_days)
            fpd = int(self.station_frames_per_day)
            feats_day = feats.view(b, max_days, fpd, -1)
            mask_day = mask.view(b, max_days, fpd)
            delta_day = delta_norm.view(b, max_days, fpd)
            if station_hour is not None:
                hour_day = station_hour.view(b, max_days, fpd)
            else:
                hour_day = torch.full(
                    (b, max_days, fpd),
                    -1,
                    dtype=torch.long,
                    device=images.device,
                )

            station_mask_day = (mask_day.sum(dim=2) > 0).float()
            mask_exp = mask_day.unsqueeze(-1)
            denom_day = mask_day.sum(dim=2, keepdim=True).clamp(min=1.0)
            day_feats = (feats_day * mask_exp).sum(dim=2) / denom_day

            delta_work = delta_day.masked_fill(mask_day <= 0.0, 1e9)
            day_delta = delta_work.min(dim=2).values
            day_delta = torch.where(station_mask_day > 0.0, day_delta, day_delta * 0.0)

            day_tokens_pre = day_feats + self.station_time_embed(day_delta)
            if station_prior is not None and alpha_day_eff is not None:
                day_prior_scale = self._station_prior_coverage_scale(station_mask_day).unsqueeze(-1)
                day_tokens_pre = day_tokens_pre + (
                    alpha_day_eff
                    * station_prior.unsqueeze(1)
                    * day_prior_scale
                    * station_mask_day.unsqueeze(-1)
                )
            trend_tokens = self._run_temporal_encoder(
                self.station_encoder, day_tokens_pre, station_mask_day
            )

            if (
                self.enable_station_hier
                and self.enable_station_quality_hier_branch
                and self.station_quality_encoder is not None
                and self.station_hour_embed is not None
                and self.station_branch_gate is not None
                and self.station_branch_norm is not None
                and fpd > 1
            ):
                hour_idx = torch.where(
                    mask_day > 0.0,
                    hour_day.clamp(min=0, max=23) + 1,
                    torch.zeros_like(hour_day),
                ).long()
                hour_emb = self.station_hour_embed(hour_idx)
                frame_tokens_hour = feats_day + self.station_time_embed(delta_day) + hour_emb

                frame_center = (frame_tokens_hour * mask_exp).sum(dim=2) / denom_day
                intra_day_delta = (frame_tokens_hour - frame_center.unsqueeze(2)) * mask_exp
                day_quality = torch.sqrt(
                    (intra_day_delta.pow(2).sum(dim=2) / denom_day).clamp(min=1e-8)
                )
                quality_tokens_pre = day_quality + self.station_time_embed(day_delta)
                quality_tokens = self._run_temporal_encoder(
                    self.station_quality_encoder, quality_tokens_pre, station_mask_day
                )

                valid_ratio = (mask_day.sum(dim=2) / float(max(fpd, 1))).clamp(0.0, 1.0)
                gate_input = torch.cat(
                    [trend_tokens, quality_tokens, valid_ratio.unsqueeze(-1)],
                    dim=-1,
                )
                gate = torch.sigmoid(self.station_branch_gate(gate_input)).squeeze(-1)
                gate = gate * station_mask_day

                station_tokens_day = self.station_branch_norm(
                    trend_tokens + gate.unsqueeze(-1) * quality_tokens
                )
                station_tokens_day = station_tokens_day * station_mask_day.unsqueeze(-1)
            else:
                station_tokens_day = trend_tokens
        else:
            station_mask_day = mask
            station_tokens_day = self._run_temporal_encoder(
                self.station_encoder, frame_tokens_pre, mask
            )

        return station_tokens_day, station_mask_day, frame_tokens_pre, frame_mask

    def _g_v2_hour_features(
        self,
        station_hour: Optional[torch.Tensor],
        ref: torch.Tensor,
    ) -> torch.Tensor:
        if station_hour is None or not self.g_v2_use_hour_for_quality:
            return ref.new_zeros((*ref.shape[:-1], 2))
        hour = station_hour.to(device=ref.device, dtype=ref.dtype).clamp(min=0.0, max=23.0)
        angle = hour * (2.0 * math.pi / 24.0)
        return torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)

    def _g_v2_frame_quality(
        self,
        frame_tokens: torch.Tensor,
        frame_mask: torch.Tensor,
        station_hour: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.g_v2_frame_quality_head is None:
            return frame_mask.to(dtype=frame_tokens.dtype)
        hour_feat = self._g_v2_hour_features(station_hour, frame_tokens)
        quality = self.g_v2_frame_quality_head(frame_tokens, hour_feat)
        return quality * frame_mask.to(dtype=quality.dtype)

    def _build_g_v2_summary(
        self,
        *,
        state_tokens: torch.Tensor,
        state_mask: torch.Tensor,
        day_delta_days: torch.Tensor,
        quality: torch.Tensor,
        frame_quality: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> Dict[str, Optional[torch.Tensor]]:
        mask_f = state_mask.to(dtype=state_tokens.dtype)
        quality_f = quality.to(device=state_tokens.device, dtype=state_tokens.dtype) * mask_f
        recency = torch.exp(
            -day_delta_days.to(device=state_tokens.device, dtype=state_tokens.dtype).clamp(min=0.0)
            / float(max(self.g_v2_recency_tau_days, 1.0))
        )
        recency = recency * mask_f
        state_weight = quality_f * recency
        denom = state_weight.sum(dim=1, keepdim=True).clamp(min=1e-6)
        valid = (mask_f.sum(dim=1, keepdim=True) > 0).to(dtype=state_tokens.dtype)
        g_state_station = (state_tokens * state_weight.unsqueeze(-1)).sum(dim=1) / denom
        g_state_station = g_state_station * valid
        g_state = (
            self.station_to_context(g_state_station)
            if self.station_to_context is not None
            else None
        )
        valid_ratio = (mask_f.sum(dim=1) / float(max(int(mask_f.shape[1]), 1))).clamp(0.0, 1.0)
        quality_mean = quality_f.sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        recency_mean = recency.sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)
        recent_delta = day_delta_days.to(device=state_tokens.device, dtype=state_tokens.dtype)
        recent_delta = recent_delta.masked_fill(mask_f <= 0.0, float(self.g_v2_recency_tau_days))
        last_delta_norm = recent_delta.min(dim=1).values.clamp(
            min=0.0, max=float(self.g_v2_recency_tau_days)
        ) / float(max(self.g_v2_recency_tau_days, 1.0))
        coverage_feat = torch.stack(
            [valid_ratio, quality_mean, recency_mean, last_delta_norm],
            dim=-1,
        )
        if self.g_v2_confidence_head is not None:
            g_confidence = self.g_v2_confidence_head(g_state_station, coverage_feat)
        else:
            g_confidence = valid_ratio
        g_confidence = g_confidence.clamp(0.0, 1.0) * valid.squeeze(-1)
        return {
            "g_state": g_state,
            "g_state_station": g_state_station,
            "g_confidence": g_confidence,
            "g_day_quality": quality_f,
            "g_frame_quality": frame_quality,
            "g_frame_mask": frame_mask,
            "g_valid_ratio": valid_ratio,
            "g_recency_weight": recency,
            "g_state_weight": state_weight,
            "g_quality_mean": quality_mean,
            "g_recency_mean": recency_mean,
            "g_last_delta_norm": last_delta_norm,
        }

    def _encode_station_g_v2(
        self,
        images: torch.Tensor,
        delta_days: torch.Tensor,
        mask: torch.Tensor,
        station_hour: Optional[torch.Tensor] = None,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, Optional[torch.Tensor]],
    ]:
        b, t, c, h, w = images.shape
        flat = images.view(b * t, c, h, w)
        mask_flat = mask.view(-1)
        feats = flat.new_zeros((b * t, self.station_backbone.out_dim))
        if mask_flat.any().item():
            valid_idx = mask_flat > 0.5
            feats_valid = self.station_backbone(flat[valid_idx])
            feats = feats_valid.new_zeros((b * t, self.station_backbone.out_dim))
            feats[valid_idx] = feats_valid
        frame_tokens = self.station_proj(feats).view(b, t, -1)
        frame_tokens = frame_tokens * mask.unsqueeze(-1)
        frame_quality = self._g_v2_frame_quality(frame_tokens, mask, station_hour)

        if self.station_aggregate_per_day:
            expected = int(self.station_max_days) * int(self.station_frames_per_day)
            if t != expected:
                raise ValueError(
                    f"station_aggregate_per_day=True but T={t} != max_days*frames_per_day={expected}"
                )
            max_days = int(self.station_max_days)
            fpd = int(self.station_frames_per_day)
            feats_day = frame_tokens.view(b, max_days, fpd, -1)
            mask_day = mask.view(b, max_days, fpd)
            quality_day = frame_quality.view(b, max_days, fpd)
            delta_day = delta_days.view(b, max_days, fpd)
            station_mask_day = (mask_day.sum(dim=2) > 0).float()
            quality_weight = quality_day * mask_day
            denom_day = quality_weight.sum(dim=2, keepdim=True).clamp(min=1e-6)
            day_tokens = (feats_day * quality_weight.unsqueeze(-1)).sum(dim=2) / denom_day
            day_tokens = day_tokens * station_mask_day.unsqueeze(-1)
            day_quality = quality_weight.sum(dim=2) / mask_day.sum(dim=2).clamp(min=1.0)
            delta_work = delta_day.masked_fill(mask_day <= 0.0, 1e9)
            day_delta = delta_work.min(dim=2).values
            day_delta = torch.where(station_mask_day > 0.0, day_delta, day_delta * 0.0)
        else:
            station_mask_day = mask
            day_tokens = frame_tokens
            day_quality = frame_quality
            day_delta = delta_days

        trend_tokens = self._run_temporal_encoder(
            self.station_encoder,
            day_tokens,
            station_mask_day,
        )
        if self.station_branch_norm is not None:
            trend_tokens = self.station_branch_norm(trend_tokens)
        trend_tokens = trend_tokens * station_mask_day.unsqueeze(-1)
        quality_tokens = trend_tokens.new_zeros(trend_tokens.shape)
        g_diag = self._build_g_v2_summary(
            state_tokens=trend_tokens,
            state_mask=station_mask_day,
            day_delta_days=day_delta,
            quality=day_quality,
            frame_quality=frame_quality,
            frame_mask=mask,
        )
        return (
            trend_tokens,
            station_mask_day,
            frame_tokens,
            mask,
            trend_tokens,
            quality_tokens,
            day_quality * station_mask_day,
            g_diag,
        )

    def _encode_station(
        self,
        images: torch.Tensor,
        delta_days: torch.Tensor,
        mask: torch.Tensor,
        station_hour: Optional[torch.Tensor] = None,
        station_prior: Optional[torch.Tensor] = None,
    ) -> Tuple[
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        """编码 station，并显式拆分趋势上下文与质量/日内扰动上下文。

        返回值依次为：
        1. 融合后的日级 station token（仅用于诊断，不再作为主融合输入）；
        2. 日级 mask；
        3. 帧级 token；
        4. 帧级 mask；
        5. 趋势 token；
        6. 质量 token；
        7. 质量分支 gate。
        """
        self._last_g_v2_outputs = {}
        if not self.modalities.get("station", True):
            return None, None, None, None, None, None, None
        if self.station_g_v2_enabled:
            (
                station_tokens_day,
                station_mask_day,
                station_tokens_frame,
                station_mask_frame,
                station_trend_tokens,
                station_quality_tokens,
                station_quality_branch_gate,
                g_diag,
            ) = self._encode_station_g_v2(
                images,
                delta_days,
                mask,
                station_hour=station_hour,
            )
            self._last_g_v2_outputs = g_diag
            return (
                station_tokens_day,
                station_mask_day,
                station_tokens_frame,
                station_mask_frame,
                station_trend_tokens,
                station_quality_tokens,
                station_quality_branch_gate,
            )

        b, t, c, h, w = images.shape
        flat = images.view(b * t, c, h, w)
        mask_flat = mask.view(-1)
        feats = flat.new_zeros((b * t, self.station_backbone.out_dim))
        if mask_flat.any().item():
            valid_idx = mask_flat > 0.5
            feats_valid = self.station_backbone(flat[valid_idx])
            feats = feats_valid.new_zeros((b * t, self.station_backbone.out_dim))
            feats[valid_idx] = feats_valid
        feats = feats.view(b, t, -1)
        feats = self.station_proj(feats)

        # 以观测窗口为尺度做归一化，避免时间编码随窗口长度漂移。
        denom = float(max(int(getattr(self, "station_window_days", 60)), 1))
        delta_norm = (delta_days / denom).clamp(0.0, 1.0)

        frame_tokens_pre = feats + self.station_time_embed(delta_norm)
        frame_mask = mask
        alpha_frame_eff, alpha_day_eff = self._effective_station_prior_alphas()
        if station_prior is not None and alpha_frame_eff is not None:
            frame_prior_scale = self._station_prior_coverage_scale(frame_mask).unsqueeze(-1)
            frame_tokens_pre = frame_tokens_pre + (
                alpha_frame_eff
                * station_prior.unsqueeze(1)
                * frame_prior_scale
                * frame_mask.unsqueeze(-1)
            )

        if not self.station_aggregate_per_day:
            station_mask_day = mask
            trend_tokens = self._run_temporal_encoder(self.station_encoder, frame_tokens_pre, mask)
            trend_tokens = trend_tokens * station_mask_day.unsqueeze(-1)
            quality_tokens = torch.zeros_like(trend_tokens)
            quality_gate = station_mask_day * 0.0
            return (
                trend_tokens,
                station_mask_day,
                frame_tokens_pre,
                frame_mask,
                trend_tokens,
                quality_tokens,
                quality_gate,
            )

        expected = int(self.station_max_days) * int(self.station_frames_per_day)
        if t != expected:
            raise ValueError(
                f"station_aggregate_per_day=True but T={t} != max_days*frames_per_day={expected}"
            )

        max_days = int(self.station_max_days)
        fpd = int(self.station_frames_per_day)
        feats_day = feats.view(b, max_days, fpd, -1)
        mask_day = mask.view(b, max_days, fpd)
        delta_day = delta_norm.view(b, max_days, fpd)
        if station_hour is not None:
            hour_day = station_hour.view(b, max_days, fpd)
        else:
            hour_day = torch.full(
                (b, max_days, fpd),
                -1,
                dtype=torch.long,
                device=images.device,
            )

        station_mask_day = (mask_day.sum(dim=2) > 0).float()
        mask_exp = mask_day.unsqueeze(-1)
        denom_day = mask_day.sum(dim=2, keepdim=True).clamp(min=1.0)
        day_feats = (feats_day * mask_exp).sum(dim=2) / denom_day

        delta_work = delta_day.masked_fill(mask_day <= 0.0, 1e9)
        day_delta = delta_work.min(dim=2).values
        day_delta = torch.where(station_mask_day > 0.0, day_delta, day_delta * 0.0)

        day_tokens_pre = day_feats + self.station_time_embed(day_delta)
        if station_prior is not None and alpha_day_eff is not None:
            day_prior_scale = self._station_prior_coverage_scale(station_mask_day).unsqueeze(-1)
            day_tokens_pre = day_tokens_pre + (
                alpha_day_eff
                * station_prior.unsqueeze(1)
                * day_prior_scale
                * station_mask_day.unsqueeze(-1)
            )

        # 趋势分支表达阶段/日序趋势。
        trend_tokens = self._run_temporal_encoder(
            self.station_encoder, day_tokens_pre, station_mask_day
        )
        trend_tokens = trend_tokens * station_mask_day.unsqueeze(-1)

        quality_tokens = torch.zeros_like(trend_tokens)
        quality_gate = station_mask_day * 0.0
        station_tokens_day = trend_tokens

        # hierarchical residual branch 被保留，但语义改成“日内扰动/观测质量修正”。
        if (
            self.enable_station_hier
            and self.enable_station_quality_hier_branch
            and self.station_quality_encoder is not None
            and self.station_hour_embed is not None
            and self.station_branch_gate is not None
            and self.station_branch_norm is not None
            and fpd > 1
            and self.enable_station_quality_branch
        ):
            hour_idx = torch.where(
                mask_day > 0.0,
                hour_day.clamp(min=0, max=23) + 1,
                torch.zeros_like(hour_day),
            ).long()
            hour_emb = self.station_hour_embed(hour_idx)
            frame_tokens_hour = feats_day + self.station_time_embed(delta_day) + hour_emb

            frame_center = (frame_tokens_hour * mask_exp).sum(dim=2) / denom_day
            frame_residual = (frame_tokens_hour - frame_center.unsqueeze(2)) * mask_exp
            intra_day_energy = torch.sqrt(
                (frame_residual.pow(2).sum(dim=2) / denom_day).clamp(min=1e-8)
            )
            quality_tokens_pre = intra_day_energy + self.station_time_embed(day_delta)
            quality_tokens = self._run_temporal_encoder(
                self.station_quality_encoder,
                quality_tokens_pre,
                station_mask_day,
            )

            valid_ratio = (mask_day.sum(dim=2) / float(max(fpd, 1))).clamp(0.0, 1.0)
            gate_input = torch.cat(
                [trend_tokens, quality_tokens, valid_ratio.unsqueeze(-1)],
                dim=-1,
            )
            quality_gate = torch.sigmoid(self.station_branch_gate(gate_input)).squeeze(-1)
            quality_gate = quality_gate * station_mask_day

            station_tokens_day = self.station_branch_norm(
                trend_tokens + quality_gate.unsqueeze(-1) * quality_tokens
            )
            station_tokens_day = station_tokens_day * station_mask_day.unsqueeze(-1)
            quality_tokens = quality_tokens * station_mask_day.unsqueeze(-1)

        return (
            station_tokens_day,
            station_mask_day,
            frame_tokens_pre,
            frame_mask,
            trend_tokens,
            quality_tokens,
            quality_gate,
        )

    def _forward_legacy(
        self,
        *,
        sat_tab_num: Optional[torch.Tensor] = None,
        sat_tab_cat: Optional[torch.Tensor] = None,
        sat_present: Optional[torch.Tensor] = None,
        station_images: torch.Tensor,
        station_delta_days: torch.Tensor,
        station_mask: torch.Tensor,
        station_hour: Optional[torch.Tensor] = None,
        station_prior_num: Optional[torch.Tensor] = None,
        station_prior_site_code: Optional[torch.Tensor] = None,
        station_quality_tier: Optional[torch.Tensor] = None,
        station_availability_code: Optional[torch.Tensor] = None,
        station_quality_observed_code: Optional[torch.Tensor] = None,
        station_recent_days_30: Optional[torch.Tensor] = None,
        station_last_delta_30: Optional[torch.Tensor] = None,
        station_observed_mask: Optional[torch.Tensor] = None,
        images: torch.Tensor,
        img_mask: torch.Tensor,
        base_group_index: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """仅用于历史兼容，不得用于新实验。

        该路径仍保留旧式多模态融合和 `unified_head` 单头预测，
        只允许用于回放历史实验结果，不能作为当前新实验的主路径。
        """
        # ===== Legacy / backward compatibility =====
        # 该区域的语义与当前 structured 主路径完全不同，只用于旧实验复现。

        # ========== Legacy Stage 1: 按旧实验方式编码三模态 ==========
        if not self._legacy_forward_warning_emitted:
            warnings.warn(
                "[Warning] Using legacy forward path. This path is for backward compatibility only and must not be used for new experiments.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._legacy_forward_warning_emitted = True

        sat_emb, sat_present_mask = self._encode_satellite_tabular(
            sat_tab_num, sat_tab_cat, sat_present
        )
        if sat_emb is not None and sat_present_mask is not None:
            sat_ctx = self.sat_tab_to_context(sat_emb)  # [B, context_d]
            sat_valid = sat_present_mask.view(-1) > 0.0
        else:
            sat_ctx = None
            sat_valid = None

        station_prior = None
        station_prior_ctx = None
        if self._enable_station and self.enable_station_temporal_prior:
            batch_size = int(station_images.shape[0])

            if self.station_prior_num_dim > 0:
                if station_prior_num is None:
                    num_input = station_images.new_zeros((batch_size, self.station_prior_num_dim))
                else:
                    num_input = station_prior_num.to(
                        device=station_images.device, dtype=station_images.dtype
                    )
                    if num_input.dim() == 1:
                        num_input = num_input.unsqueeze(0)
                    if int(num_input.shape[0]) != batch_size:
                        raise ValueError(
                            f"station_prior_num batch mismatch: got={int(num_input.shape[0])}, expected={batch_size}"
                        )
                    if int(num_input.shape[1]) < self.station_prior_num_dim:
                        pad = num_input.new_zeros(
                            (batch_size, self.station_prior_num_dim - int(num_input.shape[1]))
                        )
                        num_input = torch.cat([num_input, pad], dim=1)
                    elif int(num_input.shape[1]) > self.station_prior_num_dim:
                        num_input = num_input[:, : self.station_prior_num_dim]
                if self.station_prior_num_proj is not None:
                    station_prior_num_emb = self.station_prior_num_proj(num_input)
                else:
                    station_prior_num_emb = station_images.new_zeros((batch_size, self.station_d))
            else:
                station_prior_num_emb = station_images.new_zeros((batch_size, self.station_d))

            if station_prior_site_code is None:
                site_idx = torch.zeros(
                    (batch_size,), dtype=torch.long, device=station_images.device
                )
            else:
                site_idx = station_prior_site_code.to(
                    device=station_images.device, dtype=torch.long
                ).view(-1)
                if int(site_idx.shape[0]) != batch_size:
                    raise ValueError(
                        f"station_prior_site_code batch mismatch: got={int(site_idx.shape[0])}, expected={batch_size}"
                    )
                site_idx = site_idx.clamp(min=0, max=self.station_prior_site_buckets)
            if self.station_prior_site_embed is not None:
                station_prior_site_emb = self.station_prior_site_embed(site_idx)
            else:
                station_prior_site_emb = station_images.new_zeros((batch_size, self.station_d))

            station_prior = station_prior_num_emb + station_prior_site_emb
            if self.station_prior_norm is not None:
                station_prior = self.station_prior_norm(station_prior)
            if self.station_prior_dropout is not None:
                station_prior = self.station_prior_dropout(station_prior)
            if self.training and self.station_prior_sample_dropout_p > 0.0:
                keep_mask = (
                    torch.rand(
                        (batch_size, 1),
                        device=station_prior.device,
                        dtype=station_prior.dtype,
                    )
                    >= self.station_prior_sample_dropout_p
                ).to(dtype=station_prior.dtype)
                station_prior = station_prior * keep_mask
            if self.station_to_context is not None:
                station_prior_ctx = self.station_to_context(station_prior)

        (
            station_tokens_day,
            station_mask_day,
            station_tokens_frame,
            station_mask_frame,
        ) = self._encode_station_legacy(
            station_images,
            station_delta_days,
            station_mask,
            station_hour=station_hour,
            station_prior=station_prior,
        )

        station_valid_ratio = None
        if station_mask_day is not None:
            total_days = int(station_mask_day.shape[1])
            if total_days > 0:
                station_valid_ratio = (station_mask_day.sum(dim=1) / float(total_days)).clamp(
                    0.0, 1.0
                )
            else:
                station_valid_ratio = station_mask_day.sum(dim=1) * 0.0
        station_pred_info = self._build_station_pred_context(
            station_tokens_day=station_tokens_day,
            station_mask_day=station_mask_day,
            station_quality_ctx=None,
            station_quality_energy=None,
            station_valid_ratio=station_valid_ratio,
            station_recent_days=None,
            station_last_delta_days=None,
            station_observed_mask=None,
            station_quality_observed_code=None,
            station_quality_tier=station_quality_tier,
            station_prior_ctx=station_prior_ctx,
        )
        station_tokens_proj = station_pred_info["station_tokens_proj"]
        station_valid = station_pred_info["station_valid"]
        station_quality_gate = station_pred_info["station_pred_final_gate"]
        station_ctx_prelim = station_pred_info["station_pred_ctx"]
        station_pred_static_gate = station_pred_info["station_pred_static_gate"]
        station_pred_dynamic_gate = station_pred_info["station_pred_dynamic_gate"]

        if sat_ctx is not None or station_ctx_prelim is not None:
            prelim_context = self.fusion(
                [
                    sat_ctx,
                    station_ctx_prelim,
                    None,
                ],  # legacy: 先用 sat + station 形成 image 预条件上下文
                [sat_valid, station_valid, None],
            )
        else:
            prelim_context = None

        # legacy Stage 1.4: 用 prelim_context 条件化 image 分支，得到旧路径图像上下文。
        if self._enable_image:
            img_context = (
                self.context_to_img(prelim_context) if prelim_context is not None else None
            )
            img_emb, view_tokens, view_mask, view_weights = self._encode_images(
                images, img_mask, img_context=img_context
            )
            img_valid = view_mask.sum(dim=1) > 0  # [B] bool
            if img_valid.any():
                img_ctx = self.img_to_context(img_emb)  # [B, context_d]
            else:
                img_ctx = None
                img_valid = None
        else:
            batch = images.shape[0]
            view_tokens = images.new_zeros(batch, images.shape[1], self.view_embed_dim)
            view_weights = images.new_zeros(batch, images.shape[1])
            img_emb = images.new_zeros(batch, self.img_d)
            view_mask = img_mask
            img_ctx = None
            img_valid = None

        # ========== Legacy Stage 2: 旧式多模态融合（仅兼容旧实验） ==========
        if self.station_aware_fusion is not None and station_tokens_proj is not None:
            # legacy 路径：使用 StationAwareFusion 做旧式 station-aware 融合。
            context = self.station_aware_fusion(
                sat_ctx=sat_ctx,
                sat_valid=sat_valid,
                station_tokens=station_tokens_proj,  # [B, T, d] legacy station token 序列
                station_mask=station_mask_day,  # [B, T]
                img_ctx=img_ctx,
                img_valid=img_valid,
            )
        else:
            # legacy fallback：直接用 AdaptiveFusion 聚合旧三路上下文。
            context = self.fusion(
                [sat_ctx, station_ctx_prelim, img_ctx],
                [sat_valid, station_valid, img_valid],
            )

        # ========== Legacy Stage 3: unified_head 单头输出（仅兼容旧实验） ==========
        pred = self.unified_head(context)
        alpha_frame_eff, alpha_day_eff = self._effective_station_prior_alphas()
        station_prior_reg_loss: Optional[torch.Tensor] = None
        if (
            self.training
            and self.enable_station_temporal_prior
            and self.enable_station_prior_regularization
            and alpha_frame_eff is not None
            and alpha_day_eff is not None
        ):
            reg_loss = context.new_zeros(())
            if self.station_prior_reg_l2_weight > 0.0:
                reg_loss = reg_loss + self.station_prior_reg_l2_weight * (
                    alpha_frame_eff.pow(2) + alpha_day_eff.pow(2)
                )
            if self.station_prior_reg_day_over_frame_weight > 0.0:
                overflow = F.relu(
                    alpha_day_eff - alpha_frame_eff - self.station_prior_reg_day_over_frame_margin
                )
                reg_loss = reg_loss + (
                    self.station_prior_reg_day_over_frame_weight * overflow.pow(2)
                )
            station_prior_reg_loss = reg_loss

        # ========== Legacy Stage 4: 兼容旧实验的输出字典 ==========
        outputs = {
            "pred": pred,
            "context": context,
            # legacy 路径没有真实 base/residual 分解，这里继续保留占位字段给旧脚本使用。
            "base": pred,
            "residual": pred.new_zeros(pred.shape)
            if not isinstance(pred, tuple)
            else (pred[0].new_zeros(pred[0].shape), pred[1].new_zeros(pred[1].shape)),
            "residual_raw": pred.new_zeros(pred.shape)
            if not isinstance(pred, tuple)
            else (pred[0].new_zeros(pred[0].shape), pred[1].new_zeros(pred[1].shape)),
            "residual_effect": pred.new_zeros(pred.shape)
            if not isinstance(pred, tuple)
            else (pred[0].new_zeros(pred[0].shape), pred[1].new_zeros(pred[1].shape)),
            "residual_global_scale": pred.new_ones(1)
            if not isinstance(pred, tuple)
            else pred[0].new_ones(2),
            "residual_local_scale": pred.new_ones(1)
            if not isinstance(pred, tuple)
            else pred[0].new_ones(2),
            "residual_scale": pred.new_ones(1)
            if not isinstance(pred, tuple)
            else pred[0].new_ones(2),
            # day-level token
            "station_tokens": station_tokens_day,
            "station_tokens_day": station_tokens_day,
            "station_mask_day": station_mask_day,
            # frame-level token
            "station_tokens_frame": station_tokens_frame,
            "station_mask_frame": station_mask_frame,
            "station_pred_ctx": station_ctx_prelim,
            "station_pred_static_gate": station_pred_static_gate,
            "station_pred_dynamic_gate": station_pred_dynamic_gate,
            "station_pred_final_gate": station_quality_gate,
            "view_tokens": view_tokens,
            "view_mask": view_mask,
            "view_weights": view_weights,
        }
        # 当前评估链在 group-hurdle 下统一读取 final_zero_logit/final_pos/y_hat。
        # legacy forward 仍然走旧式 unified_head，并把 hurdle 结果放在 pred=(logit_z, pred_pos)；
        # 为了让“旧模型路径 + 当前 group 评估器”可以直接对接，这里显式补齐同语义字段。
        # 这只是输出契约兼容，不改变 legacy 路径本身的训练或预测语义。
        if self.task_type == "hurdle" and isinstance(pred, tuple):
            legacy_zero_logit, legacy_pos = pred
            outputs["final_zero_logit"] = legacy_zero_logit
            outputs["final_pos"] = legacy_pos
            outputs["y_hat"] = torch.sigmoid(legacy_zero_logit) * torch.expm1(legacy_pos).clamp(
                min=0.0
            )
        if station_valid_ratio is not None:
            outputs["station_valid_ratio"] = station_valid_ratio
        if station_quality_gate is not None:
            outputs["station_quality_gate"] = station_quality_gate
        if self.station_prior_alpha_frame is not None:
            outputs["station_prior_alpha_frame_raw"] = self.station_prior_alpha_frame
        if self.station_prior_alpha_day is not None:
            outputs["station_prior_alpha_day_raw"] = self.station_prior_alpha_day
        if alpha_frame_eff is not None:
            outputs["station_prior_alpha_frame_eff"] = alpha_frame_eff
        if alpha_day_eff is not None:
            outputs["station_prior_alpha_day_eff"] = alpha_day_eff
        if station_prior_reg_loss is not None:
            outputs["station_prior_reg_loss"] = station_prior_reg_loss
        outputs.update(
            self._build_structured_diagnostics(
                ref_tensor=context,
                base=outputs["base"],
                residual_raw=outputs["residual_raw"],
                residual=outputs["residual"],
                residual_global_scale=outputs["residual_global_scale"],
                residual_local_scale=outputs["residual_local_scale"],
                residual_scale=outputs["residual_scale"],
                station_quality_gate=station_quality_gate,
                station_pred_ctx=station_ctx_prelim,
                station_pred_final_gate=station_quality_gate,
            )
        )
        return outputs

    def forward(
        self,
        *,
        sat_tab_num: Optional[torch.Tensor] = None,
        sat_tab_cat: Optional[torch.Tensor] = None,
        sat_present: Optional[torch.Tensor] = None,
        station_images: torch.Tensor,
        station_delta_days: torch.Tensor,
        station_mask: torch.Tensor,
        station_hour: Optional[torch.Tensor] = None,
        station_prior_num: Optional[torch.Tensor] = None,
        station_prior_site_code: Optional[torch.Tensor] = None,
        station_quality_tier: Optional[torch.Tensor] = None,
        station_availability_code: Optional[torch.Tensor] = None,
        station_quality_observed_code: Optional[torch.Tensor] = None,
        station_recent_days_30: Optional[torch.Tensor] = None,
        station_last_delta_30: Optional[torch.Tensor] = None,
        station_observed_mask: Optional[torch.Tensor] = None,
        images: torch.Tensor,
        img_mask: torch.Tensor,
        base_group_index: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """新主路径。

        语义约束：
        1. Station 只生成 detached side-condition，不参与最终答案竞争；
        2. Satellite 负责 `context_pred = context_head(sat_state_ctx)`；
        3. Image 负责 `visual_refinement = residual_global_scale * residual_local_scale * refinement_head(img_detail_feat)`；
        4. Station 还会以 detached token memory 形式供 Image 单向读取一次；
        5. 最终 `sample_pred = context_pred + visual_refinement`。
        """
        if self.legacy_forward_enabled:
            return self._forward_legacy(
                sat_tab_num=sat_tab_num,
                sat_tab_cat=sat_tab_cat,
                sat_present=sat_present,
                station_images=station_images,
                station_delta_days=station_delta_days,
                station_mask=station_mask,
                station_hour=station_hour,
                station_prior_num=station_prior_num,
                station_prior_site_code=station_prior_site_code,
                station_quality_tier=station_quality_tier,
                station_availability_code=station_availability_code,
                station_quality_observed_code=station_quality_observed_code,
                station_recent_days_30=station_recent_days_30,
                station_last_delta_30=station_last_delta_30,
                station_observed_mask=station_observed_mask,
                images=images,
                img_mask=img_mask,
            )

        # ===== Current structured path =====
        # 语义约束：
        # - station-only: Station 可直接预测；
        # - 任意多模态（含 image/satellite）: Station 仅提供 context/provider，不作为主预测器。
        batch_size = int(images.shape[0])
        structured_plan = self.structured_branch_plan
        primary_predictor = str(structured_plan["primary_predictor"])
        uses_residual_path = bool(structured_plan["uses_residual_path"])
        base_group_index_tensor = None
        if base_group_index is not None:
            base_group_index_tensor = base_group_index.to(
                device=images.device,
                dtype=torch.long,
            ).view(-1)
            if int(base_group_index_tensor.shape[0]) != batch_size:
                raise ValueError(
                    "base_group_index batch mismatch: "
                    f"got={int(base_group_index_tensor.shape[0])}, expected={batch_size}"
                )
        sat_provider_enabled = self._structured_provider_enabled("satellite")
        img_provider_enabled = self._structured_provider_enabled("image")
        memory_provider_enabled = self._structured_provider_enabled("memory")
        residual_scale_provider_enabled = self._structured_provider_enabled("residual_scale")
        station_availability_code_tensor = None
        if station_availability_code is not None:
            station_availability_code_tensor = station_availability_code.to(
                device=images.device, dtype=torch.long
            ).view(-1)
            if int(station_availability_code_tensor.shape[0]) != batch_size:
                raise ValueError(
                    "station_availability_code batch mismatch: "
                    f"got={int(station_availability_code_tensor.shape[0])}, expected={batch_size}"
                )
            station_availability_code_tensor = station_availability_code_tensor.clamp(
                min=0, max=max(self.station_availability_num_classes - 1, 2)
            )
        station_quality_observed_code_tensor = None
        if station_quality_observed_code is not None:
            station_quality_observed_code_tensor = station_quality_observed_code.to(
                device=images.device, dtype=torch.long
            ).view(-1)
            if int(station_quality_observed_code_tensor.shape[0]) != batch_size:
                raise ValueError(
                    "station_quality_observed_code batch mismatch: "
                    f"got={int(station_quality_observed_code_tensor.shape[0])}, expected={batch_size}"
                )
        station_recent_days_tensor = None
        if station_recent_days_30 is not None:
            station_recent_days_tensor = station_recent_days_30.to(
                device=images.device, dtype=images.dtype
            ).view(-1)
        station_last_delta_tensor = None
        if station_last_delta_30 is not None:
            station_last_delta_tensor = station_last_delta_30.to(
                device=images.device, dtype=images.dtype
            ).view(-1)
        station_observed_mask_tensor = None
        if station_observed_mask is not None:
            station_observed_mask_tensor = (
                station_observed_mask.to(device=images.device).view(-1).bool()
            )

        # 1. 构造 station temporal prior。该 prior 仍只服务于 station 自身编码。
        station_prior = None
        station_prior_ctx = None
        if self._enable_station and self.enable_station_temporal_prior:
            if self.station_prior_num_dim > 0:
                if station_prior_num is None:
                    num_input = station_images.new_zeros((batch_size, self.station_prior_num_dim))
                else:
                    num_input = station_prior_num.to(
                        device=station_images.device,
                        dtype=station_images.dtype,
                    )
                    if num_input.dim() == 1:
                        num_input = num_input.unsqueeze(0)
                    if int(num_input.shape[0]) != batch_size:
                        raise ValueError(
                            "station_prior_num batch mismatch: "
                            f"got={int(num_input.shape[0])}, expected={batch_size}"
                        )
                    if int(num_input.shape[1]) < self.station_prior_num_dim:
                        pad = num_input.new_zeros(
                            (
                                batch_size,
                                self.station_prior_num_dim - int(num_input.shape[1]),
                            )
                        )
                        num_input = torch.cat([num_input, pad], dim=1)
                    elif int(num_input.shape[1]) > self.station_prior_num_dim:
                        num_input = num_input[:, : self.station_prior_num_dim]
                if self.station_prior_num_proj is not None:
                    station_prior_num_emb = self.station_prior_num_proj(num_input)
                else:
                    station_prior_num_emb = station_images.new_zeros((batch_size, self.station_d))
            else:
                station_prior_num_emb = station_images.new_zeros((batch_size, self.station_d))

            if station_prior_site_code is None:
                site_idx = torch.zeros(
                    (batch_size,), dtype=torch.long, device=station_images.device
                )
            else:
                site_idx = station_prior_site_code.to(
                    device=station_images.device, dtype=torch.long
                ).view(-1)
                if int(site_idx.shape[0]) != batch_size:
                    raise ValueError(
                        "station_prior_site_code batch mismatch: "
                        f"got={int(site_idx.shape[0])}, expected={batch_size}"
                    )
                site_idx = site_idx.clamp(min=0, max=self.station_prior_site_buckets)

            if self.station_prior_site_embed is not None:
                station_prior_site_emb = self.station_prior_site_embed(site_idx)
            else:
                station_prior_site_emb = station_images.new_zeros((batch_size, self.station_d))

            station_prior = station_prior_num_emb + station_prior_site_emb
            if self.station_prior_norm is not None:
                station_prior = self.station_prior_norm(station_prior)
            if self.station_prior_dropout is not None:
                station_prior = self.station_prior_dropout(station_prior)
            if self.training and self.station_prior_sample_dropout_p > 0.0:
                keep_mask = (
                    torch.rand(
                        (batch_size, 1),
                        device=station_prior.device,
                        dtype=station_prior.dtype,
                    )
                    >= self.station_prior_sample_dropout_p
                ).to(dtype=station_prior.dtype)
                station_prior = station_prior * keep_mask
            if self.station_to_context is not None:
                station_prior_ctx = self.station_to_context(station_prior)

        # 2. Station 只产生趋势/质量上下文与 token memory，并在离开该分支时显式 detach。
        # 质量分支语义是“日内扰动/观测质量修正”，不再承担样本级生长 residual。
        (
            station_tokens_day,
            station_mask_day,
            station_tokens_frame,
            station_mask_frame,
            station_trend_tokens,
            station_quality_tokens,
            station_quality_branch_gate,
        ) = self._encode_station(
            station_images,
            station_delta_days,
            station_mask,
            station_hour=station_hour,
            station_prior=station_prior,
        )
        g_v2_outputs = dict(getattr(self, "_last_g_v2_outputs", {}) or {})
        g_state = g_v2_outputs.get("g_state")
        g_confidence = g_v2_outputs.get("g_confidence")

        station_valid_ratio = None
        if station_mask_day is not None:
            total_days = int(station_mask_day.shape[1])
            if total_days > 0:
                station_valid_ratio = (station_mask_day.sum(dim=1) / float(total_days)).clamp(
                    0.0, 1.0
                )
            else:
                station_valid_ratio = station_mask_day.sum(dim=1) * 0.0

        station_trend_ctx = None
        station_quality_ctx = None
        static_quality_gate = None
        learned_quality_gate = None
        final_quality_gate = None
        quality_logits = None
        quality_score = None
        quality_gate_delta = None
        trend_aux_pred = None
        station_quality_energy = None
        station_pred_ctx = None
        station_pred_static_gate = None
        station_pred_dynamic_gate = None
        station_pred_final_gate = None
        if (
            station_trend_tokens is not None
            and station_mask_day is not None
            and self.station_to_context is not None
        ):
            station_trend_ctx = self._pool_masked_tokens(
                self.station_to_context(station_trend_tokens),
                station_mask_day,
            )
            if station_trend_ctx is not None and self.station_trend_aux_head is not None:
                trend_aux_pred = self.station_trend_aux_head(station_trend_ctx)
            if station_quality_tokens is not None and self.station_quality_to_context is not None:
                station_quality_ctx = self._pool_masked_tokens(
                    self.station_quality_to_context(station_quality_tokens),
                    station_mask_day,
                )
                energy = station_quality_tokens.norm(dim=-1) * station_mask_day
                station_quality_energy = energy.sum(dim=1) / station_mask_day.sum(dim=1).clamp(
                    min=1.0
                )
            else:
                station_quality_ctx = station_trend_ctx.new_zeros(station_trend_ctx.shape)

        if self.enable_station_legacy_equivalent_core:
            station_pred_info = self._build_station_legacy_equivalent_core(
                station_tokens_day=station_tokens_day,
                station_mask_day=station_mask_day,
                station_quality_ctx=station_quality_ctx,
                station_quality_energy=station_quality_energy,
                station_valid_ratio=station_valid_ratio,
                station_recent_days=station_recent_days_tensor,
                station_last_delta_days=station_last_delta_tensor,
                station_observed_mask=station_observed_mask_tensor,
                station_quality_observed_code=station_quality_observed_code_tensor,
                station_quality_tier=station_quality_tier,
                station_prior_ctx=station_prior_ctx,
                ref_tensor=images,
            )
        else:
            station_pred_info = self._build_station_pred_context(
                station_tokens_day=station_tokens_day,
                station_mask_day=station_mask_day,
                station_quality_ctx=station_quality_ctx,
                station_quality_energy=station_quality_energy,
                station_valid_ratio=station_valid_ratio,
                station_recent_days=station_recent_days_tensor,
                station_last_delta_days=station_last_delta_tensor,
                station_observed_mask=station_observed_mask_tensor,
                station_quality_observed_code=station_quality_observed_code_tensor,
                station_quality_tier=station_quality_tier,
                station_prior_ctx=station_prior_ctx,
            )
        station_pred_ctx = station_pred_info["station_pred_ctx"]
        station_pred_static_gate = station_pred_info["station_pred_static_gate"]
        station_pred_dynamic_gate = station_pred_info["station_pred_dynamic_gate"]
        station_pred_final_gate = station_pred_info["station_pred_final_gate"]
        static_quality_gate = station_pred_static_gate
        station_core_summary = station_pred_info.get("station_core_summary")
        station_quality_ctx_effective = station_pred_info.get("station_quality_ctx_effective")

        # 显式切断 station -> 主任务的梯度路径；这是硬隔离的核心。
        station_trend_ctx_detached = (
            station_trend_ctx.detach() if station_trend_ctx is not None else None
        )
        station_quality_ctx_detached = (
            station_quality_ctx.detach() if station_quality_ctx is not None else None
        )
        station_trend_tokens_detached = (
            station_trend_tokens.detach() if station_trend_tokens is not None else None
        )
        station_quality_tokens_detached = (
            station_quality_tokens.detach()
            if station_quality_tokens is not None and self.enable_station_quality_branch
            else None
        )
        if torch.is_tensor(station_quality_energy):
            station_quality_energy = station_quality_energy.detach()

        # 质量估计器只使用 detach 后的 station 摘要，且主路径使用再次 detach 的 gate。
        # 这样可以保证 quality estimator 只由辅助损失训练，不吃主任务梯度。
        if station_trend_ctx_detached is not None:
            quality_gate_outputs = self._estimate_quality_gate(
                ref_tensor=station_trend_ctx_detached,
                station_quality_ctx=station_quality_ctx_detached,
                station_quality_energy=station_quality_energy,
                station_valid_ratio=(
                    station_valid_ratio.detach()
                    if torch.is_tensor(station_valid_ratio)
                    else station_valid_ratio
                ),
                static_quality_gate=(
                    static_quality_gate.detach()
                    if torch.is_tensor(static_quality_gate)
                    else static_quality_gate
                ),
                station_recent_days=(
                    station_recent_days_tensor.detach()
                    if torch.is_tensor(station_recent_days_tensor)
                    else station_recent_days_tensor
                ),
                station_last_delta_days=(
                    station_last_delta_tensor.detach()
                    if torch.is_tensor(station_last_delta_tensor)
                    else station_last_delta_tensor
                ),
                station_observed_mask=station_observed_mask_tensor,
                station_quality_observed_code=station_quality_observed_code_tensor,
            )
            static_quality_gate = quality_gate_outputs["static_quality_gate"]
            learned_quality_gate = quality_gate_outputs["learned_quality_gate"]
            final_quality_gate = quality_gate_outputs["final_quality_gate"]
            quality_logits = quality_gate_outputs["quality_logits"]
            quality_score = quality_gate_outputs["quality_score"]
            quality_gate_delta = quality_gate_outputs.get("quality_gate_delta")
        if torch.is_tensor(g_confidence):
            final_quality_gate = g_confidence
            quality_score = g_confidence
            station_pred_final_gate = g_confidence
            if static_quality_gate is None:
                static_quality_gate = g_confidence
            if learned_quality_gate is None:
                learned_quality_gate = g_confidence

        if not self.enable_station_legacy_equivalent_core:
            if torch.is_tensor(g_state):
                g_state_provider = g_state
                if torch.is_tensor(g_confidence):
                    g_state_provider = g_state_provider * g_confidence.view(-1, 1)
                station_trend_ctx = g_state_provider
                station_pred_ctx = g_state_provider
            station_core_summary = station_trend_ctx
            station_quality_ctx_effective = station_quality_ctx
            if station_core_summary is not None and self.station_missing_context is not None:
                missing_ctx = self.station_missing_context.to(
                    device=station_core_summary.device,
                    dtype=station_core_summary.dtype,
                ).unsqueeze(0)
                if final_quality_gate is not None:
                    gate = final_quality_gate.view(-1, 1)
                    station_core_summary = gate * station_core_summary + (1.0 - gate) * missing_ctx
                    if station_quality_ctx_effective is not None:
                        station_quality_ctx_effective = (
                            gate * station_quality_ctx_effective + (1.0 - gate) * missing_ctx
                        )
            if station_prior_ctx is not None and self.station_prior_fallback_context_enabled:
                if station_valid_ratio is None:
                    prior_mix = station_prior_ctx.new_ones((station_prior_ctx.shape[0], 1))
                else:
                    prior_mix = (1.0 - station_valid_ratio).clamp(0.0, 1.0)
                    if self.station_prior_fallback_blend_power != 1.0:
                        prior_mix = torch.pow(prior_mix, self.station_prior_fallback_blend_power)
                    prior_mix = prior_mix.unsqueeze(-1)
                if station_core_summary is None:
                    station_core_summary = station_prior_ctx
                else:
                    station_core_summary = (
                        1.0 - prior_mix
                    ) * station_core_summary + prior_mix * station_prior_ctx
        if station_core_summary is None:
            station_core_summary = images.new_zeros((batch_size, self.context_d))
        if station_quality_ctx_effective is None:
            station_quality_ctx_effective = station_core_summary.new_zeros(
                station_core_summary.shape
            )
        station_availability_logits = None
        if self.enable_station_availability and self.station_availability_head is not None:
            station_availability_logits = self.station_availability_head(
                station_core_summary.detach()
            )
        if self.enable_station_availability and self.station_availability_embed is not None:
            if station_availability_code_tensor is None:
                if station_observed_mask_tensor is not None:
                    observed_code = torch.full(
                        (batch_size,), 2, dtype=torch.long, device=images.device
                    )
                    missing_code = torch.full(
                        (batch_size,), 1, dtype=torch.long, device=images.device
                    )
                    station_availability_code_tensor = torch.where(
                        station_observed_mask_tensor.bool(), observed_code, missing_code
                    )
                else:
                    station_availability_code_tensor = torch.full(
                        (batch_size,), 2, dtype=torch.long, device=images.device
                    )
            availability_embed = self.station_availability_embed(
                station_availability_code_tensor.clamp(
                    min=0, max=self.station_availability_num_classes - 1
                )
            )
            routed_missing_ctx = availability_embed
            if station_prior_ctx is not None:
                routed_missing_ctx = station_prior_ctx + availability_embed
            observed_mask_bool = (
                station_observed_mask_tensor.bool()
                if station_observed_mask_tensor is not None
                else (station_availability_code_tensor == 2)
            )
            route_mask = ~observed_mask_bool
            if bool(route_mask.any().item()):
                station_core_summary = torch.where(
                    route_mask.unsqueeze(-1), routed_missing_ctx, station_core_summary
                )
                station_quality_ctx_effective = torch.where(
                    route_mask.unsqueeze(-1), routed_missing_ctx, station_quality_ctx_effective
                )

        station_provider_sample_mask = None
        if primary_predictor != "station":
            observed_or_available_mask = None
            if station_observed_mask_tensor is not None:
                observed_or_available_mask = station_observed_mask_tensor.bool()
            elif station_availability_code_tensor is not None:
                observed_or_available_mask = station_availability_code_tensor == 2
            non_low_observed_mask = None
            if station_quality_observed_code_tensor is not None:
                non_low_observed_mask = station_quality_observed_code_tensor != 0
            if observed_or_available_mask is not None and non_low_observed_mask is not None:
                station_provider_sample_mask = observed_or_available_mask & non_low_observed_mask
            elif observed_or_available_mask is not None:
                station_provider_sample_mask = observed_or_available_mask
            elif non_low_observed_mask is not None:
                station_provider_sample_mask = non_low_observed_mask
        station_provider_sample_mask_f = None
        station_provider_any_true = True
        station_provider_all_true = True
        if station_provider_sample_mask is not None:
            station_provider_sample_mask_f = station_provider_sample_mask.to(
                device=images.device,
                dtype=images.dtype,
            ).view(-1)
            station_provider_any_true = bool(station_provider_sample_mask.any().item())
            station_provider_all_true = bool(station_provider_sample_mask.all().item())
        station_provider_feature_mask = (
            station_provider_sample_mask_f.unsqueeze(-1)
            if station_provider_sample_mask_f is not None
            else None
        )
        station_provider_day_mask = station_mask_day
        if station_provider_sample_mask_f is not None and station_mask_day is not None:
            station_provider_day_mask = station_mask_day * station_provider_sample_mask_f.unsqueeze(
                -1
            ).to(
                device=station_mask_day.device,
                dtype=station_mask_day.dtype,
            )

        station_trend_ctx_provider = (
            station_core_summary.detach()
            if (img_provider_enabled or sat_provider_enabled or residual_scale_provider_enabled)
            else None
        )
        station_quality_ctx_provider = (
            station_quality_ctx_effective.detach()
            if (img_provider_enabled or sat_provider_enabled or residual_scale_provider_enabled)
            else None
        )
        if station_provider_feature_mask is not None:
            if station_trend_ctx_provider is not None:
                station_trend_ctx_provider = (
                    station_trend_ctx_provider
                    * station_provider_feature_mask.to(dtype=station_trend_ctx_provider.dtype)
                )
            if station_quality_ctx_provider is not None:
                station_quality_ctx_provider = (
                    station_quality_ctx_provider
                    * station_provider_feature_mask.to(dtype=station_quality_ctx_provider.dtype)
                )
        station_trend_tokens_provider = (
            station_trend_tokens.detach()
            if station_trend_tokens is not None and memory_provider_enabled
            else None
        )
        station_quality_tokens_provider = (
            station_quality_tokens.detach()
            if (
                station_quality_tokens is not None
                and self.enable_station_quality_branch
                and memory_provider_enabled
            )
            else None
        )
        if station_provider_feature_mask is not None:
            if station_trend_tokens_provider is not None:
                station_trend_tokens_provider = (
                    station_trend_tokens_provider
                    * station_provider_feature_mask.to(
                        dtype=station_trend_tokens_provider.dtype
                    ).unsqueeze(1)
                )
            if station_quality_tokens_provider is not None:
                station_quality_tokens_provider = (
                    station_quality_tokens_provider
                    * station_provider_feature_mask.to(
                        dtype=station_quality_tokens_provider.dtype
                    ).unsqueeze(1)
                )
        station_trend_tokens_sat_provider = (
            station_trend_tokens_detached if self.enable_station_to_sat_refinement else None
        )
        station_quality_tokens_sat_provider = (
            station_quality_tokens_detached if self.enable_station_to_sat_refinement else None
        )
        if station_provider_feature_mask is not None:
            if station_trend_tokens_sat_provider is not None:
                station_trend_tokens_sat_provider = (
                    station_trend_tokens_sat_provider
                    * station_provider_feature_mask.to(
                        dtype=station_trend_tokens_sat_provider.dtype
                    ).unsqueeze(1)
                )
            if station_quality_tokens_sat_provider is not None:
                station_quality_tokens_sat_provider = (
                    station_quality_tokens_sat_provider
                    * station_provider_feature_mask.to(
                        dtype=station_quality_tokens_sat_provider.dtype
                    ).unsqueeze(1)
                )

        # 3. Satellite 主干：负责整体 temporal context 与 contextual base prior。
        sat_emb, sat_present_mask = self._encode_satellite_tabular(
            sat_tab_num, sat_tab_cat, sat_present
        )
        if sat_emb is not None and sat_present_mask is not None:
            sat_base_ctx = self.sat_tab_to_context(sat_emb)
            sat_valid_float = sat_present_mask.to(
                device=sat_base_ctx.device, dtype=sat_base_ctx.dtype
            )
        else:
            sat_base_ctx = images.new_zeros((batch_size, self.context_d))
            sat_valid_float = sat_base_ctx.new_zeros((batch_size, 1))
        sat_valid = sat_valid_float.view(-1) > 0.0
        sat_base_ctx = sat_base_ctx * sat_valid_float

        sat_core_ctx = self.sat_state_block(
            sat_base_ctx,
            trend_context=None,
            quality_context=None,
        )
        # Satellite 缺失时，不允许 station 条件凭空生成状态主干。
        sat_core_ctx = sat_core_ctx * sat_valid_float
        if (
            sat_provider_enabled
            and station_provider_any_true
            and (station_trend_ctx_provider is not None or station_quality_ctx_provider is not None)
        ):
            sat_exec_ctx_candidate = self.sat_state_block(
                sat_base_ctx,
                trend_context=station_trend_ctx_provider,
                quality_context=station_quality_ctx_provider,
            )
            sat_exec_ctx_candidate = sat_exec_ctx_candidate * sat_valid_float
            if station_provider_feature_mask is not None and not station_provider_all_true:
                sat_exec_ctx = sat_core_ctx + (
                    sat_exec_ctx_candidate - sat_core_ctx
                ) * station_provider_feature_mask.to(dtype=sat_exec_ctx_candidate.dtype)
            else:
                sat_exec_ctx = sat_exec_ctx_candidate
        else:
            sat_exec_ctx = sat_core_ctx
        delta_sat_station_ctx = (sat_exec_ctx - sat_core_ctx) * sat_valid_float

        # 这里显式区分“rep_completion 新路径”和“legacy 兼容晚期 readout”：
        # 新路径只有在 multimodal_rep_completion.enabled=true 时才允许生效；
        # 否则必须退回旧 img_exec_feat 路径，保持默认关闭新框架时的兼容语义。
        station_to_image_read_view_tokens = bool(
            self.enable_station_to_image_rep_completion_readout
            and self.station_to_image_read_stage == "view_tokens"
        )
        station_to_image_read_img_exec = bool(
            self.enable_station_to_image_legacy_readout
            or (
                self.enable_station_to_image_rep_completion_readout
                and self.station_to_image_read_stage == "img_exec_feat"
            )
        )
        station_memory_diag = {
            "station_memory_attn_mean": images.new_zeros(()),
            "station_memory_attn_max": images.new_zeros(()),
            "station_memory_delta_norm": images.new_zeros(()),
            "trend_memory_usage": images.new_zeros(()),
            "quality_memory_usage": images.new_zeros(()),
            "trend_memory_usage_sample": images.new_zeros((batch_size,)),
            "quality_memory_usage_sample": images.new_zeros((batch_size,)),
        }

        # 4. Image 主干：负责样本级差异，并据此产生 residual。
        if self._enable_image:
            img_exec_input = None
            view_pool_context = None
            if (
                self.multimodal_rep_completion_enabled
                and self.use_sat_context_for_view_pool
                and self.view_pooling == "attn_ctx"
                and self._enable_satellite
            ):
                # attn_ctx 在新结构里只承担“Satellite 引导的视角权重分配”。
                # 这里必须显式用 sat_core_ctx.detach()，避免 image pooling 反向改写 satellite 主干定义。
                view_pool_context = sat_core_ctx.detach()
            view_tokens, view_mask = self._encode_image_view_tokens(images, img_mask)
            # `view_tokens` 必须保持纯 image encoder 输出；
            # station->image 默认前移到 view_tokens 级，但只作用于正式 image 路径，
            # 不允许把 station memory 伪装成 image-only 主干的一部分。
            view_tokens_exec = view_tokens
            if (
                station_to_image_read_view_tokens
                and memory_provider_enabled
                and station_provider_any_true
                and (
                    station_trend_tokens_provider is not None
                    or station_quality_tokens_provider is not None
                )
            ):
                view_tokens_exec, station_memory_diag = self.station_memory_readout(
                    view_tokens,
                    trend_tokens=station_trend_tokens_provider,
                    trend_mask=station_provider_day_mask,
                    quality_tokens=station_quality_tokens_provider,
                    quality_mask=station_provider_day_mask,
                )
                if station_provider_feature_mask is not None and not station_provider_all_true:
                    provider_seq_mask = station_provider_feature_mask.to(
                        dtype=view_tokens_exec.dtype
                    ).unsqueeze(1)
                    view_tokens_exec = (
                        view_tokens + (view_tokens_exec - view_tokens) * provider_seq_mask
                    )
                    if "trend_memory_usage_sample" in station_memory_diag:
                        station_memory_diag["trend_memory_usage_sample"] = station_memory_diag[
                            "trend_memory_usage_sample"
                        ] * station_provider_sample_mask_f.to(
                            device=view_tokens_exec.device,
                            dtype=station_memory_diag["trend_memory_usage_sample"].dtype,
                        )
                    if "quality_memory_usage_sample" in station_memory_diag:
                        station_memory_diag["quality_memory_usage_sample"] = station_memory_diag[
                            "quality_memory_usage_sample"
                        ] * station_provider_sample_mask_f.to(
                            device=view_tokens_exec.device,
                            dtype=station_memory_diag["quality_memory_usage_sample"].dtype,
                        )
                view_tokens_exec = view_tokens_exec * view_mask.to(
                    dtype=view_tokens_exec.dtype
                ).unsqueeze(-1)
            img_core_feat, _ = self._pool_image_view_tokens(
                view_tokens,
                view_mask,
                img_context=None,
            )
            img_core_feat_ctx, view_weights = self._pool_image_view_tokens(
                view_tokens_exec,
                view_mask,
                img_context=view_pool_context,
            )
            img_only_pred = (
                self._forward_main_head(self.image_main_head, img_core_feat)
                if self.image_main_head is not None
                else None
            )
            img_exec_source = self.resid_prenorm(img_core_feat_ctx)
            img_exec_source = self.resid_dropout(img_exec_source)
            # 本轮默认关闭中早期 FiLM，避免 Satellite 对 Image 形成重复强控制。
            # Image 仍保留在细节阶段读取 sat_state_ctx 的能力。
            if self.use_image_film and self._enable_satellite:
                img_exec_input = self.film(
                    img_exec_source,
                    self.context_to_img(sat_exec_ctx),
                )
            else:
                img_exec_input = img_exec_source
            img_valid = view_mask.sum(dim=1) > 0.0
        else:
            view_mask = img_mask
            view_weights = img_mask.to(dtype=images.dtype)
            view_tokens = images.new_zeros((batch_size, int(img_mask.shape[1]), self.img_d))
            view_tokens_exec = view_tokens
            img_core_feat = images.new_zeros((batch_size, self.img_d))
            img_core_feat_ctx = img_core_feat
            img_valid = torch.zeros(
                (batch_size,),
                dtype=torch.bool,
                device=images.device,
            )
            img_exec_input = img_core_feat
            view_pool_context = None
            img_only_pred = None

        img_sat_context = sat_exec_ctx if self.use_sat_context_in_detail_block else None
        img_has_station_provider = bool(
            img_provider_enabled
            and (station_trend_ctx_provider is not None or station_quality_ctx_provider is not None)
        )
        if img_has_station_provider and station_provider_any_true:
            if station_provider_all_true:
                img_exec_feat = self.image_detail_block(
                    img_exec_input,
                    sat_context=img_sat_context,
                    trend_context=station_trend_ctx_provider,
                    quality_context=station_quality_ctx_provider,
                )
            else:
                img_exec_feat_base = self.image_detail_block(
                    img_exec_input,
                    sat_context=img_sat_context,
                    trend_context=None,
                    quality_context=None,
                )
                img_exec_feat_with_station = self.image_detail_block(
                    img_exec_input,
                    sat_context=img_sat_context,
                    trend_context=station_trend_ctx_provider,
                    quality_context=station_quality_ctx_provider,
                )
                img_exec_feat = img_exec_feat_base + (
                    img_exec_feat_with_station - img_exec_feat_base
                ) * station_provider_feature_mask.to(dtype=img_exec_feat_base.dtype)
        else:
            img_exec_feat = self.image_detail_block(
                img_exec_input,
                sat_context=img_sat_context,
                trend_context=None,
                quality_context=None,
            )
        img_exec_feat = img_exec_feat * img_valid.to(dtype=img_exec_feat.dtype).unsqueeze(-1)
        if (
            station_to_image_read_img_exec
            and memory_provider_enabled
            and station_provider_any_true
            and (
                station_trend_tokens_provider is not None
                or station_quality_tokens_provider is not None
            )
        ):
            img_exec_feat_before_memory = img_exec_feat
            img_exec_feat, station_memory_diag = self.station_memory_readout(
                img_exec_feat_before_memory,
                trend_tokens=station_trend_tokens_provider,
                trend_mask=station_provider_day_mask,
                quality_tokens=station_quality_tokens_provider,
                quality_mask=station_provider_day_mask,
            )
            if station_provider_feature_mask is not None and not station_provider_all_true:
                img_exec_feat = img_exec_feat_before_memory + (
                    img_exec_feat - img_exec_feat_before_memory
                ) * station_provider_feature_mask.to(dtype=img_exec_feat.dtype)
                if "trend_memory_usage_sample" in station_memory_diag:
                    station_memory_diag["trend_memory_usage_sample"] = station_memory_diag[
                        "trend_memory_usage_sample"
                    ] * station_provider_sample_mask_f.to(
                        device=img_exec_feat.device,
                        dtype=station_memory_diag["trend_memory_usage_sample"].dtype,
                    )
                if "quality_memory_usage_sample" in station_memory_diag:
                    station_memory_diag["quality_memory_usage_sample"] = station_memory_diag[
                        "quality_memory_usage_sample"
                    ] * station_provider_sample_mask_f.to(
                        device=img_exec_feat.device,
                        dtype=station_memory_diag["quality_memory_usage_sample"].dtype,
                    )
            img_exec_feat = img_exec_feat * img_valid.to(dtype=img_exec_feat.dtype).unsqueeze(-1)

        sat_refine_from_image = {
            "delta_sat_img": sat_core_ctx.new_zeros(sat_core_ctx.shape),
            "gate_img": sat_core_ctx.new_zeros((batch_size,)),
            "sat_refined_img": sat_core_ctx,
            "attn_weights": sat_core_ctx.new_zeros((batch_size, int(view_tokens.shape[1]))),
        }
        if self.satellite_refinement_from_image is not None and primary_predictor == "satellite":
            # 默认必须读取 detached view_tokens：
            # 这样 final/base loss 不会经由 image->sat refinement 反向塑形 image encoder 主干。
            # 若显式关掉 detach，则表示用户主动做“允许联合优化 image encoder”的 ablation。
            image_refine_tokens = (
                view_tokens.detach() if self.image_to_sat_detach_view_tokens else view_tokens
            )
            # Satellite->Image 补全必须直接读取 view_tokens，不能退化成只看 pooled image feat。
            sat_refine_from_image = self.satellite_refinement_from_image(
                sat_core_ctx=sat_core_ctx,
                view_tokens=image_refine_tokens,
                view_mask=view_mask,
                img_core_feat_ctx=img_core_feat_ctx,
                sat_valid=sat_valid,
            )

        sat_refine_from_station = {
            "delta_sat_sta_trend": sat_core_ctx.new_zeros(sat_core_ctx.shape),
            "gate_sta_trend": sat_core_ctx.new_zeros((batch_size,)),
            "attn_weights_trend": sat_core_ctx.new_zeros(
                (
                    batch_size,
                    int(station_trend_tokens_sat_provider.shape[1]),
                )
            )
            if torch.is_tensor(station_trend_tokens_sat_provider)
            else sat_core_ctx.new_zeros((batch_size, 0)),
            "delta_sat_sta_quality": sat_core_ctx.new_zeros(sat_core_ctx.shape),
            "gate_sta_quality": sat_core_ctx.new_zeros((batch_size,)),
            "attn_weights_quality": sat_core_ctx.new_zeros(
                (
                    batch_size,
                    int(station_quality_tokens_sat_provider.shape[1]),
                )
            )
            if torch.is_tensor(station_quality_tokens_sat_provider)
            else sat_core_ctx.new_zeros((batch_size, 0)),
        }
        if (
            self.satellite_refinement_from_station_memory is not None
            and primary_predictor == "satellite"
            and station_provider_any_true
        ):
            # station->satellite 只能是 detached provider refinement，不能把 station 拉回主竞争路径。
            sat_refine_from_station = self.satellite_refinement_from_station_memory(
                sat_core_ctx=sat_core_ctx,
                trend_tokens=station_trend_tokens_sat_provider,
                trend_mask=station_provider_day_mask,
                quality_tokens=station_quality_tokens_sat_provider,
                quality_mask=station_provider_day_mask,
                trend_gate_context=station_trend_ctx_provider,
                quality_gate_context=station_quality_ctx_provider,
                sat_valid=sat_valid,
            )
            if station_provider_feature_mask is not None and not station_provider_all_true:
                sat_refine_from_station["delta_sat_sta_trend"] = sat_refine_from_station[
                    "delta_sat_sta_trend"
                ] * station_provider_feature_mask.to(
                    dtype=sat_refine_from_station["delta_sat_sta_trend"].dtype
                )
                sat_refine_from_station["delta_sat_sta_quality"] = sat_refine_from_station[
                    "delta_sat_sta_quality"
                ] * station_provider_feature_mask.to(
                    dtype=sat_refine_from_station["delta_sat_sta_quality"].dtype
                )
                gate_mask = station_provider_sample_mask_f.to(
                    device=sat_refine_from_station["gate_sta_trend"].device,
                    dtype=sat_refine_from_station["gate_sta_trend"].dtype,
                )
                sat_refine_from_station["gate_sta_trend"] = (
                    sat_refine_from_station["gate_sta_trend"] * gate_mask
                )
                sat_refine_from_station["gate_sta_quality"] = (
                    sat_refine_from_station["gate_sta_quality"] * gate_mask
                )
                sat_refine_from_station["attn_weights_trend"] = sat_refine_from_station[
                    "attn_weights_trend"
                ] * gate_mask.unsqueeze(-1).to(
                    dtype=sat_refine_from_station["attn_weights_trend"].dtype
                )
                sat_refine_from_station["attn_weights_quality"] = sat_refine_from_station[
                    "attn_weights_quality"
                ] * gate_mask.unsqueeze(-1).to(
                    dtype=sat_refine_from_station["attn_weights_quality"].dtype
                )

        sat_refined_ctx = (
            sat_core_ctx
            + delta_sat_station_ctx
            + sat_refine_from_image["gate_img"].unsqueeze(-1)
            * sat_refine_from_image["delta_sat_img"]
            + sat_refine_from_station["gate_sta_trend"].unsqueeze(-1)
            * sat_refine_from_station["delta_sat_sta_trend"]
            + sat_refine_from_station["gate_sta_quality"].unsqueeze(-1)
            * sat_refine_from_station["delta_sat_sta_quality"]
        )
        sat_refined_ctx = sat_refined_ctx * sat_valid_float

        scale_channels = 2 if self.task_type == "hurdle" else 1
        residual_scale_sat_context = (
            sat_refined_ctx
            if self.residual_scale_context_source == "sat_refined_ctx"
            else sat_exec_ctx
        )
        if uses_residual_path:
            residual_quality_ctx_provider = (
                station_quality_ctx_provider if residual_scale_provider_enabled else None
            )
            residual_trend_ctx_provider = (
                station_trend_ctx_provider if residual_scale_provider_enabled else None
            )
            if (
                residual_scale_provider_enabled
                and station_provider_any_true
                and (
                    residual_quality_ctx_provider is not None
                    or residual_trend_ctx_provider is not None
                )
            ):
                if station_provider_all_true:
                    residual_global_scale, residual_local_scale, residual_scale = (
                        self._resolve_resid_scale(
                            residual_scale_sat_context,
                            img_exec_feat,
                            residual_quality_ctx_provider,
                            residual_trend_ctx_provider,
                        )
                    )
                else:
                    (
                        residual_global_scale_provider,
                        residual_local_scale_provider,
                        residual_scale_provider,
                    ) = self._resolve_resid_scale(
                        residual_scale_sat_context,
                        img_exec_feat,
                        residual_quality_ctx_provider,
                        residual_trend_ctx_provider,
                    )
                    (
                        residual_global_scale_base,
                        residual_local_scale_base,
                        residual_scale_base,
                    ) = self._resolve_resid_scale(
                        residual_scale_sat_context,
                        img_exec_feat,
                        None,
                        None,
                    )
                    blend_mask = station_provider_feature_mask.to(
                        dtype=residual_global_scale_provider.dtype
                    )
                    residual_global_scale = (
                        residual_global_scale_base
                        + (residual_global_scale_provider - residual_global_scale_base) * blend_mask
                    )
                    residual_local_scale = (
                        residual_local_scale_base
                        + (residual_local_scale_provider - residual_local_scale_base) * blend_mask
                    )
                    residual_scale = (
                        residual_scale_base
                        + (residual_scale_provider - residual_scale_base) * blend_mask
                    )
            else:
                residual_global_scale, residual_local_scale, residual_scale = (
                    self._resolve_resid_scale(
                        residual_scale_sat_context,
                        img_exec_feat,
                        None,
                        None,
                    )
                )
        else:
            residual_global_scale = residual_scale_sat_context.new_ones(
                (batch_size, scale_channels)
            )
            residual_local_scale = residual_global_scale.clone()
            residual_scale = residual_global_scale.clone()
        residual_available_mask = img_valid.bool() & bool(uses_residual_path)
        visual_refinement_effective_mode = self._effective_visual_refinement_mode(primary_predictor)
        use_scaled_visual_refinement = visual_refinement_effective_mode == "scaled"
        sat_only_pred = (
            self._forward_satellite_only_head(sat_core_ctx) if self._enable_satellite else None
        )
        station_fusion_valid = torch.zeros(
            (batch_size,),
            dtype=torch.bool,
            device=images.device,
        )
        if self._enable_station:
            if station_mask_day is not None:
                station_fusion_valid = station_mask_day.sum(dim=1) > 0.0
            elif station_observed_mask_tensor is not None:
                station_fusion_valid = station_observed_mask_tensor.bool()
            elif station_availability_code_tensor is not None:
                station_fusion_valid = station_availability_code_tensor == 2
            else:
                station_fusion_valid = torch.ones(
                    (batch_size,),
                    dtype=torch.bool,
                    device=images.device,
                )
        station_fusion_ctx = (
            station_pred_ctx if torch.is_tensor(station_pred_ctx) else station_core_summary
        )
        if not torch.is_tensor(station_fusion_ctx):
            station_fusion_ctx = images.new_zeros((batch_size, self.context_d))
        station_fusion_ctx = station_fusion_ctx * station_fusion_valid.to(
            dtype=station_fusion_ctx.dtype
        ).unsqueeze(-1)
        img_fusion_ctx = (
            self.img_to_context(img_core_feat)
            if self._enable_image
            else images.new_zeros((batch_size, self.context_d))
        )
        img_fusion_ctx = img_fusion_ctx * img_valid.to(dtype=img_fusion_ctx.dtype).unsqueeze(-1)

        # 5. sample-level 预测：contextual base + sample-specific residual。
        #    satellite/station 是 context，不是 final group-level prediction。
        if primary_predictor == "fusion":
            if self.fusion_strategy == "concat":
                fusion_context = self.concat_fusion_proj(
                    torch.cat(
                        [
                            sat_core_ctx * sat_valid_float,
                            img_fusion_ctx,
                            station_fusion_ctx,
                        ],
                        dim=-1,
                    )
                )
            elif self.fusion_strategy == "symmetric":
                fusion_context = self.fusion(
                    [sat_core_ctx, station_fusion_ctx, img_fusion_ctx],
                    [sat_valid, station_fusion_valid, img_valid],
                )
            else:
                raise ValueError(
                    f"primary_predictor='fusion' does not support fusion_strategy={self.fusion_strategy!r}"
                )
            base = self._forward_main_head(self.structured_fusion_head, fusion_context)
            base_group_pred = None
            if base_group_index_tensor is not None:
                base_group_pred, base = self._group_mean_and_broadcast(
                    base, base_group_index_tensor
                )
            pred = base
            residual_raw = self._zero_prediction_like(fusion_context)
            residual = self._zero_prediction_like(fusion_context)
            residual_effect = residual
            if self.task_type == "hurdle":
                base_z, base_pos = pred
                residual_z, residual_pos = residual
                final_zero_logit, final_pos = pred
            context_ref = fusion_context
        elif primary_predictor == "satellite":
            base_context = sat_refined_ctx
            if self.fusion_strategy == "parallel_g":
                base_context = self.fusion(
                    [sat_refined_ctx, station_fusion_ctx, None],
                    [sat_valid, station_fusion_valid, None],
                )
                base_context = base_context * sat_valid_float
            base = self._forward_satellite_final_head(base_context)
            base_group_pred = None
            if base_group_index_tensor is not None:
                base_group_pred, base = self._group_mean_and_broadcast(
                    base, base_group_index_tensor
                )
            if self.task_type == "regression":
                if self.residual_enabled and uses_residual_path:
                    residual_raw = self.resid_head(img_exec_feat).squeeze(-1)
                    residual_raw = residual_raw * img_valid.to(dtype=base.dtype)
                    residual_scaled = residual_scale.squeeze(-1) * residual_raw
                    residual = residual_scaled if use_scaled_visual_refinement else residual_raw
                else:
                    residual_raw = base.new_zeros(base.shape)
                    residual_scaled = residual_raw
                    residual = residual_raw
                residual_effect = residual
                pred = base + residual
            elif self.task_type == "classification":
                if self.residual_enabled and uses_residual_path:
                    residual_raw = self.resid_head(img_exec_feat)
                    residual_raw = residual_raw * img_valid.to(dtype=base.dtype).unsqueeze(-1)
                    residual_scaled = residual_scale * residual_raw
                    residual = residual_scaled if use_scaled_visual_refinement else residual_raw
                else:
                    residual_raw = base.new_zeros(base.shape)
                    residual_scaled = residual_raw
                    residual = residual_raw
                residual_effect = residual
                pred = base + residual
            elif self.task_type == "hurdle":
                base_z, base_pos = base
                if self.residual_enabled and uses_residual_path:
                    residual_raw_z = self.resid_head[0](img_exec_feat).squeeze(-1)
                    residual_raw_pos = self.resid_head[1](img_exec_feat).squeeze(-1)
                    img_valid_f = img_valid.to(dtype=base_z.dtype)
                    residual_raw_z = residual_raw_z * img_valid_f
                    residual_raw_pos = residual_raw_pos * img_valid_f
                    residual_scaled_z = residual_scale[:, 0] * residual_raw_z
                    residual_scaled_pos = residual_scale[:, 1] * residual_raw_pos
                    residual_z = (
                        residual_scaled_z if use_scaled_visual_refinement else residual_raw_z
                    )
                    residual_pos = (
                        residual_scaled_pos if use_scaled_visual_refinement else residual_raw_pos
                    )
                else:
                    residual_raw_z = base_z.new_zeros(base_z.shape)
                    residual_raw_pos = base_pos.new_zeros(base_pos.shape)
                    residual_z = residual_raw_z
                    residual_pos = residual_raw_pos
                base = (base_z, base_pos)
                residual_raw = (residual_raw_z, residual_raw_pos)
                residual = (residual_z, residual_pos)
                residual_effect = residual
                final_zero_logit = base_z + residual_z
                final_pos = base_pos + residual_pos
                pred = (final_zero_logit, final_pos)
            else:
                raise ValueError(f"Unknown task_type: {self.task_type}")
            context_ref = base_context
        elif primary_predictor == "image":
            pred = self._forward_main_head(self.image_main_head, img_exec_feat)
            base_group_pred = None
            base = pred
            residual_raw = self._zero_prediction_like(img_exec_feat)
            residual = self._zero_prediction_like(img_exec_feat)
            residual_effect = residual
            if self.task_type == "hurdle":
                base_z, base_pos = pred
                residual_z, residual_pos = residual
                final_zero_logit, final_pos = pred
            context_ref = img_exec_feat
        elif primary_predictor == "station":
            if self.station_main_head is None:
                raise RuntimeError(
                    "station_main_head is required when primary_predictor='station'."
                )
            station_pred_head_ctx = (
                station_pred_ctx if station_pred_ctx is not None else station_core_summary
            )
            base = self._forward_main_head(self.station_main_head, station_pred_head_ctx)
            base_group_pred = None
            if base_group_index_tensor is not None:
                base_group_pred, base = self._group_mean_and_broadcast(
                    base, base_group_index_tensor
                )
            if self.task_type == "regression":
                if self.residual_enabled and uses_residual_path:
                    residual_raw = self.resid_head(img_exec_feat).squeeze(-1)
                    residual_raw = residual_raw * img_valid.to(dtype=base.dtype)
                    residual_scaled = residual_scale.squeeze(-1) * residual_raw
                    residual = residual_scaled if use_scaled_visual_refinement else residual_raw
                else:
                    residual_raw = base.new_zeros(base.shape)
                    residual = residual_raw
                residual_effect = residual
                pred = base + residual if uses_residual_path else base
            elif self.task_type == "classification":
                if self.residual_enabled and uses_residual_path:
                    residual_raw = self.resid_head(img_exec_feat)
                    residual_raw = residual_raw * img_valid.to(dtype=base.dtype).unsqueeze(-1)
                    residual_scaled = residual_scale * residual_raw
                    residual = residual_scaled if use_scaled_visual_refinement else residual_raw
                else:
                    residual_raw = base.new_zeros(base.shape)
                    residual = residual_raw
                residual_effect = residual
                pred = base + residual if uses_residual_path else base
            elif self.task_type == "hurdle":
                base_z, base_pos = base
                if self.residual_enabled and uses_residual_path:
                    residual_raw_z = self.resid_head[0](img_exec_feat).squeeze(-1)
                    residual_raw_pos = self.resid_head[1](img_exec_feat).squeeze(-1)
                    img_valid_f = img_valid.to(dtype=base_z.dtype)
                    residual_raw_z = residual_raw_z * img_valid_f
                    residual_raw_pos = residual_raw_pos * img_valid_f
                    residual_scaled_z = residual_scale[:, 0] * residual_raw_z
                    residual_scaled_pos = residual_scale[:, 1] * residual_raw_pos
                    residual_z = (
                        residual_scaled_z if use_scaled_visual_refinement else residual_raw_z
                    )
                    residual_pos = (
                        residual_scaled_pos if use_scaled_visual_refinement else residual_raw_pos
                    )
                else:
                    residual_raw_z = base_z.new_zeros(base_z.shape)
                    residual_raw_pos = base_pos.new_zeros(base_pos.shape)
                    residual_z = residual_raw_z
                    residual_pos = residual_raw_pos
                residual_raw = (residual_raw_z, residual_raw_pos)
                residual = (residual_z, residual_pos)
                residual_effect = residual
                final_zero_logit = base_z + residual_z if uses_residual_path else base_z
                final_pos = base_pos + residual_pos if uses_residual_path else base_pos
                pred = (final_zero_logit, final_pos)
            else:
                raise ValueError(f"Unknown task_type: {self.task_type}")
            context_ref = station_pred_head_ctx
        else:
            raise ValueError(f"Unknown primary_predictor: {primary_predictor}")

        g_only_pred = None
        if self.g_aux_head is not None and torch.is_tensor(g_state):
            g_only_pred = self._forward_main_head(self.g_aux_head, g_state)

        alpha_frame_eff, alpha_day_eff = self._effective_station_prior_alphas()
        station_prior_reg_loss: Optional[torch.Tensor] = None
        if (
            self.training
            and self.enable_station_temporal_prior
            and self.enable_station_prior_regularization
            and alpha_frame_eff is not None
            and alpha_day_eff is not None
        ):
            reg_loss = context_ref.new_zeros(())
            if self.station_prior_reg_l2_weight > 0.0:
                reg_loss = reg_loss + self.station_prior_reg_l2_weight * (
                    alpha_frame_eff.pow(2) + alpha_day_eff.pow(2)
                )
            if self.station_prior_reg_day_over_frame_weight > 0.0:
                overflow = F.relu(
                    alpha_day_eff - alpha_frame_eff - self.station_prior_reg_day_over_frame_margin
                )
                reg_loss = reg_loss + (
                    self.station_prior_reg_day_over_frame_weight * overflow.pow(2)
                )
            station_prior_reg_loss = reg_loss

        context_pred = base
        visual_refinement = residual
        outputs = {
            "pred": pred,
            "context": context_ref,
            # 新主语义命名：sample-level 最终预测 = context_pred + visual_refinement。
            "context_pred": context_pred,
            "visual_refinement": visual_refinement,
            "context_base": base,
            "sample_residual": residual,
            # legacy alias：仅用于兼容旧脚本，不再用于主研究叙事。
            "base": context_pred,
            "residual": visual_refinement,
            "residual_raw": residual_raw,
            "residual_effect": residual_effect,
            "residual_global_scale": residual_global_scale,
            "residual_local_scale": residual_local_scale,
            "residual_scale": residual_scale,
            "visual_refinement_mode": self.visual_refinement_mode,
            "visual_refinement_effective_mode": visual_refinement_effective_mode,
            "visual_refinement_uses_scale": images.new_tensor(
                1.0 if use_scaled_visual_refinement else 0.0
            ),
            # sample-level 正式路径中，visual refinement 只在图像分支可用样本上生效。
            # 训练侧不再猜测该语义，直接读取模型明确暴露的 availability mask。
            "residual_available_mask": residual_available_mask,
            "uses_residual_path": uses_residual_path,
            "station_tokens": station_tokens_day,
            "station_tokens_day": station_tokens_day,
            "station_mask_day": station_mask_day,
            "station_tokens_frame": station_tokens_frame,
            "station_mask_frame": station_mask_frame,
            "station_trend_ctx": station_trend_ctx,
            "station_quality_ctx": station_quality_ctx,
            "station_trend_tokens_detached": station_trend_tokens_detached,
            "station_quality_tokens_detached": station_quality_tokens_detached,
            "station_quality_branch_gate": station_quality_branch_gate,
            "station_quality_energy": station_quality_energy,
            "g_state": g_state,
            "g_state_provider": station_trend_ctx if torch.is_tensor(g_state) else None,
            "g_confidence": g_confidence,
            "g_day_quality": g_v2_outputs.get("g_day_quality"),
            "g_frame_quality": g_v2_outputs.get("g_frame_quality"),
            "g_frame_mask": g_v2_outputs.get("g_frame_mask"),
            "g_valid_ratio": g_v2_outputs.get("g_valid_ratio"),
            "g_recency_weight": g_v2_outputs.get("g_recency_weight"),
            "g_state_weight": g_v2_outputs.get("g_state_weight"),
            "g_quality_mean": g_v2_outputs.get("g_quality_mean"),
            "g_recency_mean": g_v2_outputs.get("g_recency_mean"),
            "g_last_delta_norm": g_v2_outputs.get("g_last_delta_norm"),
            "sat_core_ctx": sat_core_ctx,
            "sat_exec_ctx": sat_exec_ctx,
            "sat_refined_ctx": sat_refined_ctx,
            "delta_sat_station_ctx": delta_sat_station_ctx,
            "delta_sat_img": sat_refine_from_image["delta_sat_img"],
            "delta_sat_sta_trend": sat_refine_from_station["delta_sat_sta_trend"],
            "delta_sat_sta_quality": sat_refine_from_station["delta_sat_sta_quality"],
            "sat_refine_gate_img": sat_refine_from_image["gate_img"],
            "sat_refine_gate_station_trend": sat_refine_from_station["gate_sta_trend"],
            "sat_refine_gate_station_quality": sat_refine_from_station["gate_sta_quality"],
            "sat_refine_attn_image": sat_refine_from_image["attn_weights"],
            "sat_refine_attn_station_trend": sat_refine_from_station["attn_weights_trend"],
            "sat_refine_attn_station_quality": sat_refine_from_station["attn_weights_quality"],
            "img_core_feat": img_core_feat,
            "img_core_feat_ctx": img_core_feat_ctx,
            "img_exec_feat": img_exec_feat,
            "station_core_summary": station_core_summary,
            "station_pred_ctx": station_pred_ctx,
            "station_pred_static_gate": station_pred_static_gate,
            "station_pred_dynamic_gate": station_pred_dynamic_gate,
            "station_pred_final_gate": station_pred_final_gate,
            "station_trend_ctx_provider": station_trend_ctx_provider,
            "station_quality_ctx_provider": station_quality_ctx_provider,
            "sat_state_ctx": sat_refined_ctx,
            "img_detail_feat": img_exec_feat,
            "trend_aux_pred": trend_aux_pred,
            "view_tokens": view_tokens,
            "view_mask": view_mask,
            "view_weights": view_weights,
            "view_pool_sat_context_used": images.new_tensor(
                1.0 if view_pool_context is not None else 0.0
            ),
            "view_pool_sat_context_detached": images.new_tensor(
                1.0
                if (view_pool_context is not None and (not view_pool_context.requires_grad))
                else 0.0
            ),
            "image_to_sat_detach_view_tokens_enabled": images.new_tensor(
                1.0 if self.image_to_sat_detach_view_tokens else 0.0
            ),
            "residual_scale_uses_sat_refined_ctx": images.new_tensor(
                1.0 if self.residual_scale_context_source == "sat_refined_ctx" else 0.0
            ),
            "station_to_sat_pooled_conditioning_enabled": images.new_tensor(
                1.0 if self.station_to_sat_use_pooled_conditioning else 0.0
            ),
            "station_to_sat_token_refinement_enabled": images.new_tensor(
                1.0 if self.enable_station_to_sat_refinement else 0.0
            ),
            "station_to_image_read_stage_view_tokens": images.new_tensor(
                1.0 if station_to_image_read_view_tokens else 0.0
            ),
            "station_to_image_read_stage_img_exec_feat": images.new_tensor(
                1.0 if station_to_image_read_img_exec else 0.0
            ),
            "primary_predictor": primary_predictor,
            "fusion_strategy": self.fusion_strategy,
            "branch_roles": structured_plan["branch_roles"],
            "station_provider_channels": structured_plan["station_provider_channels"],
            "station_memory_attn_mean": station_memory_diag["station_memory_attn_mean"],
            "station_memory_attn_max": station_memory_diag["station_memory_attn_max"],
            "station_memory_delta_norm": station_memory_diag["station_memory_delta_norm"],
            "trend_memory_usage": station_memory_diag["trend_memory_usage"],
            "quality_memory_usage": station_memory_diag["quality_memory_usage"],
            "trend_memory_usage_sample": station_memory_diag["trend_memory_usage_sample"],
            "quality_memory_usage_sample": station_memory_diag["quality_memory_usage_sample"],
            "station_availability_logits": station_availability_logits,
            "station_availability_code": station_availability_code_tensor,
            "station_quality_observed_code": station_quality_observed_code_tensor,
            "station_recent_days_30": station_recent_days_tensor,
            "station_last_delta_30": station_last_delta_tensor,
            "station_observed_mask": station_observed_mask_tensor,
            "station_provider_active_mask": station_provider_sample_mask,
            "static_quality_gate": static_quality_gate,
            "learned_quality_gate": learned_quality_gate,
            "final_quality_gate": final_quality_gate,
            "quality_logits": quality_logits,
            "quality_score": quality_score,
            "quality_gate_delta": quality_gate_delta,
            "sat_only_valid_mask": sat_valid,
            "img_only_valid_mask": img_valid,
            "context_group_pred_diagnostic": base_group_pred,
            "base_group_pred": base_group_pred,  # legacy diagnostic alias, not final group-level prediction
            "base_group_index": base_group_index_tensor,
        }
        if sat_only_pred is not None:
            outputs["sat_only_pred"] = sat_only_pred
        # sat_only_pred / img_only_pred 当前默认只用于 diagnostic 导出，不进入主训练损失。
        if img_only_pred is not None:
            outputs["img_only_pred"] = img_only_pred
        if g_only_pred is not None:
            outputs["g_only_pred"] = g_only_pred
        if self.task_type == "hurdle":
            outputs["base_zero_logit"] = base_z
            outputs["base_pos_mean"] = base_pos
            outputs["residual_zero_logit"] = residual_z
            outputs["residual_pos"] = residual_pos
            outputs["final_zero_logit"] = final_zero_logit
            outputs["final_pos"] = final_pos
            outputs["y_hat"] = torch.sigmoid(final_zero_logit) * torch.expm1(final_pos).clamp(
                min=0.0
            )
        if station_valid_ratio is not None:
            outputs["station_valid_ratio"] = station_valid_ratio
        if final_quality_gate is not None:
            outputs["station_quality_gate"] = final_quality_gate
        if self.station_prior_alpha_frame is not None:
            outputs["station_prior_alpha_frame_raw"] = self.station_prior_alpha_frame
        if self.station_prior_alpha_day is not None:
            outputs["station_prior_alpha_day_raw"] = self.station_prior_alpha_day
        if alpha_frame_eff is not None:
            outputs["station_prior_alpha_frame_eff"] = alpha_frame_eff
        if alpha_day_eff is not None:
            outputs["station_prior_alpha_day_eff"] = alpha_day_eff
        if station_prior_reg_loss is not None:
            outputs["station_prior_reg_loss"] = station_prior_reg_loss
        outputs.update(
            self._build_structured_diagnostics(
                ref_tensor=context_ref,
                base=base,
                residual_raw=residual_raw,
                residual=residual,
                residual_global_scale=residual_global_scale,
                residual_local_scale=residual_local_scale,
                residual_scale=residual_scale,
                station_quality_gate=final_quality_gate,
                station_quality_branch_gate=station_quality_branch_gate,
                station_quality_energy=station_quality_energy,
                static_quality_gate=static_quality_gate,
                learned_quality_gate=learned_quality_gate,
                final_quality_gate=final_quality_gate,
                station_memory_attn_mean=station_memory_diag["station_memory_attn_mean"],
                station_memory_attn_max=station_memory_diag["station_memory_attn_max"],
                station_memory_delta_norm=station_memory_diag["station_memory_delta_norm"],
                trend_memory_usage=station_memory_diag["trend_memory_usage"],
                quality_memory_usage=station_memory_diag["quality_memory_usage"],
                sat_core_ctx=sat_core_ctx,
                sat_exec_ctx=sat_exec_ctx,
                sat_refined_ctx=sat_refined_ctx,
                img_core_feat=img_core_feat,
                img_core_feat_ctx=img_core_feat_ctx,
                img_exec_feat=img_exec_feat,
                station_core_summary=station_core_summary,
                station_pred_ctx=station_pred_ctx,
                station_pred_final_gate=station_pred_final_gate,
                sat_refine_gate_img=sat_refine_from_image["gate_img"],
                sat_refine_gate_station_trend=sat_refine_from_station["gate_sta_trend"],
                sat_refine_gate_station_quality=sat_refine_from_station["gate_sta_quality"],
            )
        )
        return outputs
