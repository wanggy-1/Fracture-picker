import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from tools import fill_nan, standardize_per_channel


def _to_3ch(x: torch.Tensor) -> torch.Tensor:
    """将 [C, H, W] 张量转换为 3 通道以匹配 DINOv2 patch_embed 输入.

    - C == 1 : repeat 3 次         → [ch0, ch0, ch0]
    - C == 2 : 复制第0通道补第3位  → [ch0, ch1, ch0]
    - C == 3 : 直接返回
    - C >  3 : 取前 3 通道 (容错)
    """
    C = x.shape[0]
    if C == 1:
        return x.repeat(3, 1, 1)
    if C == 2:
        return torch.stack([x[0], x[1], x[0]], dim=0)
    if C == 3:
        return x
    return x[:3]


class ImgLogDatasetLabeled(Dataset):
    def __init__(self, x_dirs, y_dir, sample_shape=(256, 256),
                 return_filename=False):
        self.x_dirs          = x_dirs
        self.y_dir           = y_dir
        self.sample_shape    = sample_shape
        self.return_filename = return_filename

        x_list = sorted(glob.glob(os.path.join(self.x_dirs[0], "*.npz")))
        self.items = []
        for xp in x_list:
            fn = os.path.basename(xp)
            yp = os.path.join(self.y_dir, fn)
            if os.path.exists(yp):
                self.items.append(fn)
        if len(self.items) == 0:
            raise RuntimeError("No matched labeled (x, y) pairs found.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        fn  = self.items[idx]
        C   = len(self.x_dirs)
        H, W = self.sample_shape

        x = np.zeros((C, H, W), dtype=np.float32)
        for c, d in enumerate(self.x_dirs):
            xs  = np.load(os.path.join(d, fn), allow_pickle=True)
            arr = xs["data"].astype(np.float32)
            arr[arr < -1e20] = np.nan
            arr[arr < 0]     = np.nan
            if np.isnan(arr).any():
                arr = fill_nan(arr)
            if arr.shape != (H, W):
                from skimage.transform import resize as sk_resize
                arr = sk_resize(arr, (H, W), order=1, mode="reflect",
                                anti_aliasing=False, preserve_range=True
                                ).astype(np.float32)
            x[c] = arr

        x = standardize_per_channel(x)
        x = torch.from_numpy(x).float()
        x = _to_3ch(x)                   # → [3, H, W]

        ys = np.load(os.path.join(self.y_dir, fn), allow_pickle=True)
        y  = ys["data"].astype(np.int64)
        if np.isnan(y.astype(float)).any():
            y = fill_nan(y.astype(np.float32)).astype(np.int64)
        if y.shape != (H, W):
            from skimage.transform import resize as sk_resize
            y = sk_resize(y.astype(np.float32), (H, W), order=0,
                          mode="reflect", anti_aliasing=False,
                          preserve_range=True).astype(np.int64)
        y = torch.from_numpy(y).long()   # [H, W]

        if self.return_filename:
            return x, y, os.path.splitext(fn)[0]
        return x, y


class ImgLogDatasetUnlabeled(Dataset):
    def __init__(self, x_dirs, sample_shape=(256, 256), return_filename=False):
        self.x_dirs          = x_dirs
        self.sample_shape    = sample_shape
        self.return_filename = return_filename

        x_list     = sorted(glob.glob(os.path.join(self.x_dirs[0], "*.npz")))
        self.items = [os.path.basename(p) for p in x_list]
        if len(self.items) == 0:
            raise RuntimeError("No unlabeled x found.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        fn   = self.items[idx]
        C    = len(self.x_dirs)
        H, W = self.sample_shape

        x = np.zeros((C, H, W), dtype=np.float32)
        for c, d in enumerate(self.x_dirs):
            xs  = np.load(os.path.join(d, fn), allow_pickle=True)
            arr = xs["data"].astype(np.float32)
            arr[arr < 0] = np.nan
            if np.isnan(arr).any():
                arr = fill_nan(arr)
            if arr.shape != (H, W):
                from skimage.transform import resize as sk_resize
                arr = sk_resize(arr, (H, W), order=1, mode="reflect",
                                anti_aliasing=False, preserve_range=True
                                ).astype(np.float32)
            x[c] = arr

        x = standardize_per_channel(x)
        x = torch.from_numpy(x).float()
        x = _to_3ch(x)                   # → [3, H, W]

        if self.return_filename:
            return x, os.path.splitext(fn)[0]
        return x
