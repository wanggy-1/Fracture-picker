import os, glob
import numpy as np
import torch
from torch.utils.data import Dataset
from tools import fill_nan, standardize_per_channel

class ImgLogDatasetLabeled(Dataset):
    def __init__(self, x_dirs, y_dir, sample_shape=(256,256), return_filename=False):
        self.x_dirs = x_dirs
        self.y_dir = y_dir
        self.sample_shape = sample_shape
        self.return_filename = return_filename

        # filenames based on first x_dir
        x_list = sorted(glob.glob(os.path.join(self.x_dirs[0], "*.npz")))
        self.items = []
        for xp in x_list:
            fn = os.path.basename(xp)
            yp = os.path.join(self.y_dir, fn)
            if os.path.exists(yp):
                self.items.append(fn)
        if len(self.items) == 0:
            raise RuntimeError("No matched labeled (x,y) pairs found.")

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        fn = self.items[idx]
        # load x: merge channels if needed; here we keep C=len(x_dirs)
        C = len(self.x_dirs)
        H,W = self.sample_shape
        x = np.zeros((C,H,W), dtype=np.float32)
        meta = None
        for c, d in enumerate(self.x_dirs):
            xs = np.load(os.path.join(d, fn), allow_pickle=True)
            arr = xs["data"].astype(np.float32)
            arr[arr < -1e20] = np.nan
            # you used negative->nan; keep same spirit:
            arr[arr < 0] = np.nan
            if np.isnan(arr).any():
                arr = fill_nan(arr)
            x[c] = arr
        x = standardize_per_channel(x)
        x = torch.from_numpy(x).float()

        ys = np.load(os.path.join(self.y_dir, fn), allow_pickle=True)
        y = ys["data"].astype(np.int64)
        if np.isnan(y).any():
            y = fill_nan(y).astype(np.int64)
        y = torch.from_numpy(y).long()  # [H,W]
        if self.return_filename:
            return x, y, os.path.splitext(fn)[0]
        else:
            return x, y

class ImgLogDatasetUnlabeled(Dataset):
    def __init__(self, x_dirs, sample_shape=(256,256), return_filename=False):
        self.x_dirs = x_dirs
        self.sample_shape = sample_shape
        self.return_filename = return_filename
        x_list = sorted(glob.glob(os.path.join(self.x_dirs[0], "*.npz")))
        self.items = [os.path.basename(p) for p in x_list]
        if len(self.items) == 0:
            raise RuntimeError("No unlabeled x found.")

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        fn = self.items[idx]
        C = len(self.x_dirs)
        H,W = self.sample_shape
        x = np.zeros((C,H,W), dtype=np.float32)
        for c, d in enumerate(self.x_dirs):
            xs = np.load(os.path.join(d, fn), allow_pickle=True)
            arr = xs["data"].astype(np.float32)
            arr[arr < 0] = np.nan
            if np.isnan(arr).any():
                arr = fill_nan(arr)
            x[c] = arr
        x = standardize_per_channel(x)
        x = torch.from_numpy(x).float()
        if self.return_filename:
            return x, os.path.splitext(fn)[0]
        else:
            return x
