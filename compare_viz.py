"""
compare_viz.py
Compare two viz directories by splitting montage images (depth|gt|pred)
and computing MAE and SSIM between gt and pred.

Usage:
  python compare_viz.py <dir_a> <dir_b>
"""
import sys
import os
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

def eval_dir(d):
    files = sorted([f for f in os.listdir(d) if f.endswith('.png')])
    maes, ssims = [], []
    W = None
    for f in files:
        img = np.array(Image.open(os.path.join(d, f)))
        h, w = img.shape[:2]
        W = w // 3
        gt   = img[:, W:2*W, :]
        pred = img[:, 2*W:,  :]
        maes.append(np.abs(gt.astype(float) - pred.astype(float)).mean())
        ssims.append(ssim(gt, pred, channel_axis=2, data_range=255))
    return np.mean(maes), np.mean(ssims), len(files)

if __name__ == '__main__':
    dirs = sys.argv[1:]
    if len(dirs) != 2:
        print("Usage: python compare_viz.py <dir_a> <dir_b>")
        sys.exit(1)
    for d in dirs:
        mae, s, n = eval_dir(d)
        print(f"{d}")
        print(f"  n={n}  MAE={mae:.3f}  SSIM={s:.4f}")
