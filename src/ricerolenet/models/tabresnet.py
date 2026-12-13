"""TabResNet-MLP：用于卫星 tabular 分支的表格骨干网络。"""

import torch
from torch import nn


class TabResBlock(nn.Module):
    """PreNorm 残差块：LN -> Linear -> GELU -> Dropout -> Linear。"""

    def __init__(self, d_model: int, dropout: float, residual_scale: float) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * 4)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(d_model * 4, d_model)
        self.residual_scale = float(residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = self.fc1(h)
        h = self.act(h)
        h = self.drop(h)
        h = self.fc2(h)
        return x + h * self.residual_scale


class TabResNet(nn.Module):
    """Tabular backbone。"""

    def __init__(
        self, in_dim: int, d_model: int, n_blocks: int, dropout: float, residual_scale: float
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.blocks = nn.ModuleList(
            [TabResBlock(d_model, dropout, residual_scale) for _ in range(n_blocks)]
        )
        self.out_ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        for block in self.blocks:
            x = block(x)
        return self.out_ln(x)
