# viz_proj_featuremap.py
# Visualize the projected SIFT feature map (H x W x 128) for one sample,
# comparing COLMAP SIFT vs Kornia SIFT.
# Saves a grid of selected channels side-by-side.

import os
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA_DIR = 'data'
OUT_DIR  = 'viz/proj_featuremap'
os.makedirs(OUT_DIR, exist_ok=True)

# Use first val sample
with open('data/anns/full/val.txt') as f:
    row_colmap = f.readline().strip().split()
with open('data/anns/full_kornia_v2/val.txt') as f:
    row_kornia = f.readline().strip().split()

xyz_fp         = os.path.join(DATA_DIR, row_colmap[0])
sift_colmap_fp = os.path.join(DATA_DIR, row_colmap[2])
sift_kornia_fp = os.path.join(DATA_DIR, row_kornia[2])
cam_fp         = os.path.join(DATA_DIR, row_colmap[3])
img_fp         = os.path.join(DATA_DIR, row_colmap[4])

# ---- Load data ----
xyz = np.fromfile(xyz_fp, dtype=np.float32).reshape(-1, 3)
N = len(xyz)

sc = np.fromfile(sift_colmap_fp, dtype=np.uint8)
sc = sc[:N*128].reshape(N, 128).astype(np.float32)

sk_raw = np.fromfile(sift_kornia_fp, dtype=np.uint8)
Nk = len(sk_raw) // 128
sk = sk_raw[:Nk*128].reshape(Nk, 128).astype(np.float32)
N_common = min(N, Nk)
xyz = xyz[:N_common]
sc  = sc[:N_common]
sk  = sk[:N_common]

cam_data = np.fromfile(cam_fp, dtype=np.float32)
K = cam_data[0:9].reshape(3,3)
R = cam_data[9:18].reshape(3,3)
T = cam_data[18:21].reshape(3,1)
img_h, img_w = int(cam_data[21]), int(cam_data[22])

img_np = np.array(Image.open(img_fp).convert('RGB'))

# ---- Project points ----
# pts_c = R @ xyz.T + T  ->  shape (3, N)
pts_c = R @ xyz.T + T          # (3, N)
z = pts_c[2]                   # (N,)
x = pts_c[0] / z               # (N,)
y = pts_c[1] / z               # (N,)
u = K[0,0]*x + K[0,2]         # pixel x (col)
v = K[1,1]*y + K[1,2]         # pixel y (row)

# Valid points
valid = (z > 0) & (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
u_v = u[valid].astype(int)
v_v = v[valid].astype(int)
z_v = z[valid]
sc_v = sc[valid]
sk_v = sk[valid]

# Sort by depth descending (far-to-near), so near overwrites far
order = np.argsort(-z_v)
u_v = u_v[order]; v_v = v_v[order]; z_v = z_v[order]
sc_v = sc_v[order]; sk_v = sk_v[order]

# Scatter into H x W maps (use img_h x img_w)
H, W = img_h, img_w
fmap_colmap = np.zeros((H, W, 128), dtype=np.float32)
fmap_kornia = np.zeros((H, W, 128), dtype=np.float32)
depth_map   = np.zeros((H, W), dtype=np.float32)

fmap_colmap[v_v, u_v] = sc_v
fmap_kornia[v_v, u_v] = sk_v
depth_map[v_v, u_v]   = z_v

print(f'Image size: {H}x{W}')
print(f'Valid points: {valid.sum()} / {N_common}')
print(f'Projected pixels (non-zero in depth map): {(depth_map > 0).sum()}')

# Normalize to /127.5 - 1 (same as training)
fmap_colmap_n = fmap_colmap / 127.5 - 1.0
fmap_kornia_n = fmap_kornia / 127.5 - 1.0

# ---- Visualize selected channels ----
channels = [0, 8, 16, 32, 64, 96, 112, 127]
n_ch = len(channels)

fig, axes = plt.subplots(3, n_ch, figsize=(n_ch*3, 9))

for col_i, ch in enumerate(channels):
    # COLMAP channel
    cm = fmap_colmap_n[:, :, ch]
    axes[0, col_i].imshow(cm, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0, col_i].set_title(f'COLMAP ch{ch}', fontsize=7)
    axes[0, col_i].axis('off')

    # Kornia channel
    km = fmap_kornia_n[:, :, ch]
    axes[1, col_i].imshow(km, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[1, col_i].set_title(f'Kornia ch{ch}', fontsize=7)
    axes[1, col_i].axis('off')

    # Difference
    diff = cm - km
    axes[2, col_i].imshow(diff, cmap='bwr', vmin=-1, vmax=1)
    axes[2, col_i].set_title(f'diff ch{ch}', fontsize=7)
    axes[2, col_i].axis('off')

plt.suptitle('Row0: COLMAP SIFT  Row1: Kornia SIFT  Row2: Difference\n(projected to image space, after /127.5-1)', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'featuremap_channels.png'), dpi=100)
plt.close()
print('Saved featuremap_channels.png')

# ---- Also save depth map and image for reference ----
Image.fromarray(img_np).save(os.path.join(OUT_DIR, 'gt_image.png'))

d = depth_map
dmax = d.max()
d_vis = ((d / dmax * 255) if dmax > 0 else np.zeros_like(d)).astype(np.uint8)
Image.fromarray(d_vis).save(os.path.join(OUT_DIR, 'depth_map.png'))

# ---- Coverage stats ----
colmap_nonzero = (fmap_colmap[:,:,0] != 0).sum()
kornia_nonzero = (fmap_kornia[:,:,0] != 0).sum()
print(f'COLMAP coverage: {colmap_nonzero} px  Kornia coverage: {kornia_nonzero} px')
print(f'Saved gt_image.png and depth_map.png')
print('Done.')