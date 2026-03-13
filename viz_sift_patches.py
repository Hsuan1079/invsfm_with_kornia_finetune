# viz_sift_patches.py
# Visualize Kornia SIFT patches and compare descriptor distributions
# with COLMAP SIFT for the same 3D points.
#
# Usage:
#   python viz_sift_patches.py --out_dir viz/sift_patch_check

import os
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, '/work/u313553047/invsfm')
import load_data_tflo as ld_raw   # only for reading bin files via numpy

# ---------------------------------------------------------------------------

def read_bin(fp, dtype, ncols):
    data = np.fromfile(fp, dtype=dtype)
    return data.reshape(-1, ncols)

def read_xyz(fp):
    return read_bin(fp, np.float32, 3)

def read_sift(fp, N=None):
    data = np.fromfile(fp, dtype=np.uint8)
    n = len(data) // 128
    arr = data[:n*128].reshape(n, 128)
    if N is not None and n != N:
        print(f'  WARNING: sift has {n} points but xyz has {N} points')
    return arr

def read_camera(fp):
    """Read camera bin: float32, 23 values: K(9) R(9) T(3) h(1) w(1)."""
    data = np.fromfile(fp, dtype=np.float32)
    K = data[0:9].reshape(3, 3)
    R = data[9:18].reshape(3, 3)
    T = data[18:21].reshape(3, 1)
    h, w = data[21], data[22]
    return dict(K=K, R=R, T=T, h=h, w=w)

def project_points(xyz, cam):
    """Project 3D points to 2D pixel coords using K, R, T."""
    # world -> camera: pts_c = R @ xyz.T + T
    pts_c = (cam['R'] @ xyz.T + cam['T']).T  # (N, 3)
    # perspective divide
    x = pts_c[:, 0] / pts_c[:, 2]
    y = pts_c[:, 1] / pts_c[:, 2]
    K = cam['K']
    u = K[0,0] * x + K[0,2]
    v = K[1,1] * y + K[1,2]
    depth = pts_c[:, 2]
    return u, v, depth

# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data')
    p.add_argument('--out_dir', default='viz/sift_patch_check')
    p.add_argument('--num_points', type=int, default=16,
                   help='Number of 3D points to visualize')
    p.add_argument('--patch_size', type=int, default=32)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Use first row of val.txt
    with open('data/anns/full/val.txt') as f:
        row_colmap = f.readline().strip().split()
    with open('data/anns/full_kornia_v2/val.txt') as f:
        row_kornia = f.readline().strip().split()

    data_dir = args.data_dir
    xyz_fp    = os.path.join(data_dir, row_colmap[0])
    rgb_fp    = os.path.join(data_dir, row_colmap[1])
    sift_colmap_fp = os.path.join(data_dir, row_colmap[2])
    sift_kornia_fp = os.path.join(data_dir, row_kornia[2])
    cam_fp    = os.path.join(data_dir, row_colmap[3])
    img_fp    = os.path.join(data_dir, row_colmap[4])

    print(f'XYZ:          {xyz_fp}')
    print(f'SIFT COLMAP:  {sift_colmap_fp}')
    print(f'SIFT Kornia:  {sift_kornia_fp}')
    print(f'Image:        {img_fp}')

    xyz = read_xyz(xyz_fp)
    N = len(xyz)
    sift_colmap = read_sift(sift_colmap_fp, N)
    sift_kornia = read_sift(sift_kornia_fp, N)
    # Use the smaller N to avoid index out of bounds
    N_common = min(len(sift_colmap), len(sift_kornia), N)
    cam = read_camera(cam_fp)
    img_np = np.array(Image.open(img_fp).convert('RGB'))
    H, W = img_np.shape[:2]

    # Project points to image
    u, v, depth = project_points(xyz, cam)

    # Keep only visible points within N_common
    valid = (depth > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    valid[:] = valid & (np.arange(N) < N_common)
    idx_valid = np.where(valid)[0]
    print(f'Total points: {N}, visible: {len(idx_valid)}')

    # Sample num_points
    np.random.seed(42)
    chosen = np.random.choice(idx_valid, min(args.num_points, len(idx_valid)), replace=False)

    # -----------------------------------------------------------------------
    # 1. Visualize patches (32x32 crops around projected keypoints)
    half = args.patch_size // 2
    img_gray = np.array(Image.open(img_fp).convert('L'))

    patch_rows = []
    for pt_idx in chosen:
        px, py = int(round(u[pt_idx])), int(round(v[pt_idx]))
        x0 = max(0, px - half); x1 = min(W, px + half)
        y0 = max(0, py - half); y1 = min(H, py + half)
        crop = img_gray[y0:y1, x0:x1]
        # Pad to patch_size x patch_size
        ph, pw = crop.shape
        pad_top = (args.patch_size - ph) // 2
        pad_left = (args.patch_size - pw) // 2
        patch = np.pad(crop, ((pad_top, args.patch_size-ph-pad_top),
                               (pad_left, args.patch_size-pw-pad_left)), mode='edge')
        patch_rows.append(patch)

    # Arrange in a grid
    ncols = 8
    nrows = (len(patch_rows) + ncols - 1) // ncols
    grid = np.zeros((nrows * args.patch_size, ncols * args.patch_size), dtype=np.uint8)
    for i, patch in enumerate(patch_rows):
        r, c = divmod(i, ncols)
        grid[r*args.patch_size:(r+1)*args.patch_size,
             c*args.patch_size:(c+1)*args.patch_size] = patch.clip(0,255).astype(np.uint8)

    Image.fromarray(grid).save(os.path.join(args.out_dir, 'patches.png'))
    print(f'Saved patches.png')

    # -----------------------------------------------------------------------
    # 2. Descriptor distribution comparison
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    # COLMAP SIFT
    sc = sift_colmap[chosen].astype(np.float32)
    sk = sift_kornia[chosen].astype(np.float32)

    # Per-descriptor L2 norm
    axes[0,0].hist(sc.ravel(), bins=50, color='blue', alpha=0.7)
    axes[0,0].set_title('COLMAP SIFT value distribution')
    axes[0,0].set_xlabel('uint8 value')

    axes[1,0].hist(sk.ravel(), bins=50, color='orange', alpha=0.7)
    axes[1,0].set_title('Kornia SIFT value distribution')
    axes[1,0].set_xlabel('uint8 value')

    # After /127.5 - 1 normalization (as used in training)
    sc_norm = sc / 127.5 - 1.0
    sk_norm = sk / 127.5 - 1.0

    axes[0,1].hist(sc_norm.ravel(), bins=50, color='blue', alpha=0.7)
    axes[0,1].set_title('COLMAP SIFT after /127.5-1')
    axes[0,1].axvline(0, color='red', linestyle='--')

    axes[1,1].hist(sk_norm.ravel(), bins=50, color='orange', alpha=0.7)
    axes[1,1].set_title('Kornia SIFT after /127.5-1')
    axes[1,1].axvline(0, color='red', linestyle='--')

    # Overlay
    axes[0,2].hist(sc_norm.ravel(), bins=50, color='blue', alpha=0.5, label='COLMAP')
    axes[0,2].hist(sk_norm.ravel(), bins=50, color='orange', alpha=0.5, label='Kornia v2')
    axes[0,2].set_title('Overlay (normalized)')
    axes[0,2].legend()

    # Per-point descriptor similarity (cosine)
    sc_unit = sc / (np.linalg.norm(sc, axis=1, keepdims=True) + 1e-8)
    sk_unit = sk / (np.linalg.norm(sk, axis=1, keepdims=True) + 1e-8)
    cosine_sim = (sc_unit * sk_unit).sum(axis=1)
    axes[1,2].hist(cosine_sim, bins=30, color='green', alpha=0.7)
    axes[1,2].set_title(f'Cosine similarity COLMAP vs Kornia\nmean={cosine_sim.mean():.3f}')
    axes[1,2].set_xlabel('cosine similarity')

    plt.tight_layout()
    plt.savefig(os.path.join(args.out_dir, 'descriptor_comparison.png'), dpi=100)
    plt.close()
    print(f'Saved descriptor_comparison.png')

    # Print stats
    print(f'\nCOLMAP SIFT: mean={sc.mean():.1f}, std={sc.std():.1f}, max={sc.max():.0f}')
    print(f'Kornia SIFT: mean={sk.mean():.1f}, std={sk.std():.1f}, max={sk.max():.0f}')
    print(f'Cosine sim COLMAP vs Kornia: mean={cosine_sim.mean():.3f}, min={cosine_sim.min():.3f}')

    # -----------------------------------------------------------------------
    # 3. Visualize image with projected keypoints
    img_vis = img_np.copy()
    from PIL import ImageDraw
    pil_vis = Image.fromarray(img_vis)
    draw = ImageDraw.Draw(pil_vis)
    for pt_idx in chosen:
        px, py = int(round(u[pt_idx])), int(round(v[pt_idx]))
        draw.ellipse([px-4, py-4, px+4, py+4], outline=(255,0,0), width=2)
    pil_vis.save(os.path.join(args.out_dir, 'keypoints_on_image.png'))
    print(f'Saved keypoints_on_image.png')
    print('Done.')

if __name__ == '__main__':
    main()