import torch.nn as nn
import torch.nn.functional as F


class DualScaleConv(nn.Module):
    """Residual dual-scale depthwise convolution block for multiscale temporal modeling."""

    def __init__(self, d_model, small_kernel=2, large_kernel=7):
        super().__init__()
        self.small_kernel = small_kernel
        self.large_kernel = large_kernel
        self.small_conv = nn.Conv1d(
            d_model, d_model, small_kernel, padding=0, groups=d_model, bias=False
        )
        self.large_conv = nn.Conv1d(
            d_model, d_model, large_kernel, padding=0, groups=d_model, bias=False
        )
        self.small_bn = nn.BatchNorm1d(d_model)
        self.large_bn = nn.BatchNorm1d(d_model)

    @staticmethod
    def _circular_pad(x, kernel_size):
        total = kernel_size - 1
        left = total // 2
        right = total - left
        return F.pad(x, (left, right), mode='circular') if total > 0 else x

    def forward(self, x):
        hidden = x.transpose(1, 2)
        small = self.small_bn(self.small_conv(self._circular_pad(hidden, self.small_kernel)))
        large = self.large_bn(self.large_conv(self._circular_pad(hidden, self.large_kernel)))
        return x + F.gelu(small + large).transpose(1, 2)
