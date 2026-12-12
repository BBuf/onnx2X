import torch
from torch import nn


class Gather(nn.Module):
    def __init__(self, dim=0):
        self.dim = dim
        super().__init__()

    def forward(self, input: torch.Tensor, index: torch.Tensor):
        if not -input.ndim <= self.dim < input.ndim:
            raise IndexError(f"Gather axis {self.dim} is out of range for rank {input.ndim}")
        if index.dtype not in (torch.int32, torch.int64):
            raise TypeError("ONNX Gather indices must be int32 or int64")
        # ONNX inserts the entire index shape at the selected axis. Tensor
        # indexing also supports scalar indices and negative positions.
        axis = self.dim % input.ndim
        return input[(slice(None),) * axis + (index,)]
