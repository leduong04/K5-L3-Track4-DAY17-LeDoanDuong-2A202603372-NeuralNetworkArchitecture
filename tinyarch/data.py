"""MNIST loaders. Images are 1x28x28 in [0,1], normalised to mean 0 / std 1."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

MEAN, STD = 0.1307, 0.3081


def _load(root, train):
    from torchvision import datasets
    ds = datasets.MNIST(root, train=train, download=True)
    x = ds.data.float().div(255.0).unsqueeze(1)          # N,1,28,28
    return (x - MEAN) / STD, ds.targets.clone()


def mnist(root="data", n_train=None, seed=0, batch=128):
    """Return train/val/test loaders. The seed draws the training subset AND the val split,
    so different seeds see different data (that is what makes seed variance real)."""
    xtr, ytr = _load(root, True)
    xte, yte = _load(root, False)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(xtr), generator=g)
    val_idx, pool = perm[:5000], perm[5000:]
    tr_idx = pool if n_train is None else pool[:n_train]
    tr = TensorDataset(xtr[tr_idx], ytr[tr_idx])
    va = TensorDataset(xtr[val_idx], ytr[val_idx])
    te = TensorDataset(xte, yte)
    return (DataLoader(tr, batch, shuffle=True, generator=g),
            DataLoader(va, 512), DataLoader(te, 512))


def fixed_permutation(seed=1234):
    """One pixel permutation, the same for every image (the 'shuffle test')."""
    return torch.randperm(28 * 28, generator=torch.Generator().manual_seed(seed))


def permute_pixels(x, perm):
    n = x.shape[0]
    return x.reshape(n, -1)[:, perm].reshape(n, 1, 28, 28)


def shift(x, dx):
    """Shift images right by dx pixels, filling with background."""
    bg = (0 - MEAN) / STD
    out = torch.full_like(x, bg)
    if dx >= 0:
        out[..., dx:] = x[..., :28 - dx] if dx else x
    else:
        out[..., :dx] = x[..., -dx:]
    return out



def random_shift(x, max_px=2):
    """Dịch mỗi ảnh ngẫu nhiên theo cả chiều ngang và chiều dọc."""
    if max_px < 0:
        raise ValueError("max_px must be non-negative")

    if max_px == 0:
        return x.clone()

    B, C, H, W = x.shape
    bg = (0.0 - MEAN) / STD

    # Khởi tạo ảnh đầu ra với màu nền đã chuẩn hóa.
    out = torch.full_like(x, bg)

    # Mỗi ảnh có một cặp độ dịch chuyển riêng (dy, dx).
    offsets = torch.randint(
        -max_px,
        max_px + 1,
        (B, 2),
        device=x.device
    )

    for i in range(B):
        dy = int(offsets[i, 0].item())
        dx = int(offsets[i, 1].item())

        # Vùng nguồn trong ảnh gốc.
        src_y0 = max(0, -dy)
        src_y1 = min(H, H - dy)
        src_x0 = max(0, -dx)
        src_x1 = min(W, W - dx)

        # Vùng đích trong ảnh kết quả.
        dst_y0 = max(0, dy)
        dst_y1 = min(H, H + dy)
        dst_x0 = max(0, dx)
        dst_x1 = min(W, W + dx)

        out[i, :, dst_y0:dst_y1, dst_x0:dst_x1] = (
            x[i, :, src_y0:src_y1, src_x0:src_x1]
        )

    return out
