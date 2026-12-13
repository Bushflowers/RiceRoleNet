"""图像主干网络（ImageBackbone）封装。

本模块提供统一的视觉 backbone 接口，重点增强可观测性与复现性：
1) 显式记录 pretrained 是否成功加载（pretrained_loaded）；
2) 当预训练加载失败时，支持“是否强制失败”模式（pretrained_required）；
3) 记录/打印“冻结策略是否被覆盖”的信息，避免不同机器同配置却训练口径不一致。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
from torch import nn
from torch.hub import download_url_to_file, get_dir
import torchvision.models as models


def _download_weights_file(url: str, retries: int, allow_insecure: bool) -> Path:
    if allow_insecure:
        raise ValueError("Insecure downloads are not supported.")
    local_path = Path(url)
    if local_path.is_file():
        return local_path
    if not url.startswith("https://"):
        raise ValueError("Provide an HTTPS URL or an existing local weights file.")
    checkpoints_dir = Path(get_dir()) / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    dst = checkpoints_dir / Path(url).name
    if dst.exists():
        return dst
    attempts = max(int(retries), 1)
    last_exc = None
    for _ in range(attempts):
        try:
            download_url_to_file(url, dst, progress=True)
            return dst
        except Exception as exc:
            last_exc = exc
            if dst.exists():
                try:
                    dst.unlink()
                except OSError:
                    pass
            time.sleep(1)
    if last_exc:
        raise last_exc
    return dst


def _load_torchvision_model(
    build: Callable,
    weights,
    weights_url: Optional[str],
    download_retries: int,
    allow_insecure_download: bool,
    pretrained_required: bool,
) -> Tuple[nn.Module, bool, Optional[str]]:
    if weights is None:
        return build(weights=None), False, None
    url = weights_url or weights.url
    try:
        weights_path = _download_weights_file(url, download_retries, allow_insecure_download)
        model = build(weights=None)
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        return model, True, None
    except Exception as exc:
        if pretrained_required:
            raise RuntimeError(f"预训练权重加载失败（pretrained_required=True）：{exc}") from exc
        print(f"Warning: pretrained weights load failed ({exc}); using random init")
        return build(weights=None), False, str(exc)


class ImageBackbone(nn.Module):
    """Backbone wrapper returning pooled feature vectors."""

    def __init__(
        self,
        name: str = "resnet18",
        pretrained: bool = False,
        freeze: bool = True,
        weights_url: Optional[str] = None,
        download_retries: int = 2,
        allow_insecure_download: bool = False,
        pretrained_required: bool = False,
    ) -> None:
        super().__init__()
        self.name = name
        self.freeze = freeze
        self.use_channels_last = False
        # 预训练加载状态（是否真正加载成功）
        self.pretrained_loaded: bool = False
        self.out_dim = 0
        self.backbone: nn.Module
        self._forward_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

        if name.startswith("timm:"):
            self.backbone, self.out_dim, loaded = self._build_timm(
                name, pretrained, pretrained_required
            )
            self.pretrained_loaded = loaded
            # timm 分支也遵循“未加载预训练则不冻结”的策略，避免冻结随机权重
            if not loaded and freeze:
                print(
                    f"[ImageBackbone] pretrained_loaded=False, override freeze=False "
                    f"(name={name}, freeze_config={freeze})"
                )
                freeze = False
            self.freeze = freeze
        else:
            self.backbone, self.out_dim, freeze, loaded = self._build_torchvision(
                name,
                pretrained,
                freeze,
                weights_url,
                download_retries,
                allow_insecure_download,
                pretrained_required,
            )
            self.freeze = freeze
            self.pretrained_loaded = loaded

        # 打印可观测信息：预训练加载状态 + 冻结有效状态
        print(
            f"[ImageBackbone] name={self.name} pretrained_loaded={self.pretrained_loaded} "
            f"freeze_effective={self.freeze}"
        )

        if self.freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def _build_timm(
        self, name: str, pretrained: bool, pretrained_required: bool
    ) -> Tuple[nn.Module, int, bool]:
        try:
            import timm  # type: ignore
        except Exception as exc:
            raise RuntimeError("timm is required for timm backbones") from exc
        model_name = name.split(":", 1)[1]
        try:
            model = timm.create_model(model_name, pretrained=pretrained)
            loaded = bool(pretrained)
        except Exception as exc:
            if pretrained and pretrained_required:
                raise RuntimeError(
                    f"timm 预训练模型加载失败（pretrained_required=True）: {model_name}"
                ) from exc
            print(f"Warning: timm pretrained load failed ({exc}); using random init")
            model = timm.create_model(model_name, pretrained=False)
            loaded = False
        if hasattr(model, "reset_classifier"):
            model.reset_classifier(0, "")
        out_dim = getattr(model, "num_features", None)
        if out_dim is None:
            raise ValueError(f"timm model missing num_features: {model_name}")
        if hasattr(model, "forward_features"):
            self._forward_fn = model.forward_features
        else:
            self._forward_fn = model
        return model, int(out_dim), loaded

    def _build_torchvision(
        self,
        name: str,
        pretrained: bool,
        freeze: bool,
        weights_url: Optional[str],
        download_retries: int,
        allow_insecure_download: bool,
        pretrained_required: bool,
    ) -> Tuple[nn.Module, int, bool, bool]:
        if name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            build = models.resnet18
            model, loaded, err = _load_torchvision_model(
                build,
                weights,
                weights_url,
                download_retries,
                allow_insecure_download,
                pretrained_required,
            )
            freeze_backbone = freeze if loaded else False
            if not loaded and pretrained:
                print(
                    f"[ImageBackbone] pretrained_loaded=False for {name} "
                    f"(weights_url={weights_url}, error={err}); freeze overridden to {freeze_backbone}"
                )
            out_dim = model.fc.in_features
            backbone = nn.Sequential(*list(model.children())[:-1])
            self._forward_fn = lambda x: backbone(x).flatten(1)
            return backbone, int(out_dim), freeze_backbone, loaded
        if name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            build = models.resnet34
            model, loaded, err = _load_torchvision_model(
                build,
                weights,
                weights_url,
                download_retries,
                allow_insecure_download,
                pretrained_required,
            )
            freeze_backbone = freeze if loaded else False
            if not loaded and pretrained:
                print(
                    f"[ImageBackbone] pretrained_loaded=False for {name} "
                    f"(weights_url={weights_url}, error={err}); freeze overridden to {freeze_backbone}"
                )
            out_dim = model.fc.in_features
            backbone = nn.Sequential(*list(model.children())[:-1])
            self._forward_fn = lambda x: backbone(x).flatten(1)
            return backbone, int(out_dim), freeze_backbone, loaded
        if name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            build = models.convnext_tiny
            model, loaded, err = _load_torchvision_model(
                build,
                weights,
                weights_url,
                download_retries,
                allow_insecure_download,
                pretrained_required,
            )
            freeze_backbone = freeze if loaded else False
            if not loaded and pretrained:
                print(
                    f"[ImageBackbone] pretrained_loaded=False for {name} "
                    f"(weights_url={weights_url}, error={err}); freeze overridden to {freeze_backbone}"
                )
            out_dim = model.classifier[2].in_features

            def _forward(x: torch.Tensor) -> torch.Tensor:
                x = model.features(x)
                x = model.avgpool(x)
                return torch.flatten(x, 1)

            self._forward_fn = _forward
            return model, int(out_dim), freeze_backbone, loaded
        if name == "vit_b_16":
            weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
            build = models.vit_b_16
            model, loaded, err = _load_torchvision_model(
                build,
                weights,
                weights_url,
                download_retries,
                allow_insecure_download,
                pretrained_required,
            )
            freeze_backbone = freeze if loaded else False
            if not loaded and pretrained:
                print(
                    f"[ImageBackbone] pretrained_loaded=False for {name} "
                    f"(weights_url={weights_url}, error={err}); freeze overridden to {freeze_backbone}"
                )
            model.heads = nn.Identity()
            out_dim = model.hidden_dim
            self._forward_fn = model
            return model, int(out_dim), freeze_backbone, loaded

        raise ValueError(f"Unsupported backbone: {name}")

    def set_freeze(self, freeze: bool) -> None:
        self.freeze = bool(freeze)
        for p in self.backbone.parameters():
            p.requires_grad = not self.freeze
        if self.freeze:
            self.backbone.eval()
        else:
            self.backbone.train(self.training)

    def set_channels_last(self, enabled: bool) -> None:
        self.use_channels_last = bool(enabled)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._forward_fn is None:
            raise RuntimeError("Backbone forward function not initialized")
        if (
            self.use_channels_last
            and x.device.type == "cuda"
            and x.dim() == 4
            and self.name != "vit_b_16"
        ):
            x = x.contiguous(memory_format=torch.channels_last)
        if self.freeze:
            self.backbone.eval()
            with torch.no_grad():
                feats = self._forward_fn(x)
        else:
            feats = self._forward_fn(x)
        if feats.dim() == 4:
            feats = feats.mean(dim=(2, 3))
        elif feats.dim() == 3:
            feats = feats[:, 0]
        return feats

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self
