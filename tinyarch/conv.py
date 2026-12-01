
"""Bước 2: Tự triển khai phép tích chập bằng unfold và nhân ma trận."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv2d(x, w, b, padding=1):
    """
    x: (B, C_in, H, W)
    w: (C_out, C_in, kH, kW)
    b: (C_out,)
    Output: (B, C_out, H_out, W_out)
    """
    B, C_in, H, W = x.shape
    C_out, _, kH, kW = w.shape

    # Trải các vùng ảnh thành các cột
    x_cols = F.unfold(
        x,
        kernel_size=(kH, kW),
        padding=padding
    )

    # Trải kernel thành ma trận
    w_flat = w.reshape(C_out, -1)

    # Nhân ma trận
    out = w_flat @ x_cols

    # Cộng bias
    if b is not None:
        out = out + b.reshape(1, C_out, 1)

    # Tính kích thước đầu ra
    H_out = H + 2 * padding - kH + 1
    W_out = W + 2 * padding - kW + 1

    # Đưa kết quả về dạng ảnh
    out = out.reshape(B, C_out, H_out, W_out)

    return out


class MyConv2d(nn.Module):
    """Lớp tích chập tự triển khai."""

    def __init__(self, c_in, c_out, k=3, padding=1):
        super().__init__()

        self.w = nn.Parameter(
            torch.randn(c_out, c_in, k, k)
            * math.sqrt(2 / (c_in * k * k))
        )

        self.b = nn.Parameter(torch.zeros(c_out))
        self.padding = padding

    def forward(self, x):
        return conv2d(x, self.w, self.b, self.padding)


class CNN(nn.Module):
    """Mạng CNN nhỏ với các tùy chọn cải tiến."""

    def __init__(self, width=8, head="flatten", bn=False, dropout=0.0):
        super().__init__()

        c1 = width
        c2 = 2 * width

        norm = (
            (lambda c: nn.BatchNorm2d(c))
            if bn
            else (lambda c: nn.Identity())
        )

        self.features = nn.Sequential(
            MyConv2d(1, c1),
            norm(c1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            MyConv2d(c1, c2),
            norm(c2),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.head_kind = head
        self.drop = nn.Dropout(dropout)

        if head == "flatten":
            self.head = nn.Linear(c2 * 49, 10)
        elif head == "gap":
            self.head = nn.Linear(c2, 10)
        else:
            raise ValueError("head must be 'flatten' or 'gap'")

    def forward(self, x):
        f = self.features(x)

        if self.head_kind == "flatten":
            f = f.flatten(1)
        else:
            f = f.mean(dim=(2, 3))

        f = self.drop(f)

        return self.head(f)
