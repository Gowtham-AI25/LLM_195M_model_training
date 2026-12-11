import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f32 = x.float()
        norm = (x_f32 * x_f32).mean(dim=-1, keepdim=True)
        x_normed = x_f32 * torch.rsqrt(norm + self.eps)
        return (x_normed * self.weight).to(orig_dtype)
