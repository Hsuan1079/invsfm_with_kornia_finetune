# compute_dense_kornia_sift.py
#
# Build dense points_xyz.bin + points_sift.bin + points_rgb.bin from
# MegaDepth_v1 dense depth maps + camera bins.
#
# For each camera in a scene/dense/comp:
#   1. Load dense depth bin  (H x W float16, metric depth)
#   2. Unproject valid pixels -> 3D world points  (xyz)
#   3. Extract 32x32 image patches -> Kornia SIFT descriptors (128-dim uint8)
#   4. Collect RGB colours from the image
#   5. Save per-component points_xyz.bin / points_sift.bin / points_rgb.bin
#      to data/megadepth_sfm_kornia_v4/<scene>/<dense>/<comp>/
#
# Usage (run from /work/u313553047/invsfm/):
#   python compute_dense_kornia_sift.py \
#       --sfm_dir        data/megadepth_sfm \
#       --v1_depth_dir   data/megadepth_v1_depths \
#       --img_dir        /work/u313553047/phoenix/S6/zl548/MegaDepth_v1 \
#       --out_dir        data/megadepth_sfm_kornia_v4 \
#       --stride         4 \
#       --patch_size     32 \
#       --batch_size     512 \
#       --device         cuda

import argparse
import os
import numpy as np
from PIL import Image
import torch
import kornia.feature as KF


# ---------------------------------------------------------------------------
# Arg parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--sfm_dir',      default='data/megadepth_sfm')
    p.add_argument('--v1_depth_dir', default='data/megadepth_v1_depths')
    p.add_argument('--img_dir',      required=True,
                   help='Root of MegaDepth_v1 (phoenix), contains <scene>/dense*/imgs/')
    p.add_argument('--out_dir',      default='data/megadepth_sfm_kornia_v4')
    p.add_argument('--scene_list',   default=None,
                   help='File with scene IDs to process (one per line). Default: all.')
    p.add_argument('--stride',       type=int, default=4,
                   help='Pixel stride when sampling depth map (default 4)')
    p.add_argument('--patch_size',   type=int, default=32)
    p.add_argument('--batch_size',   type=int, default=512)
    p.add_argument('--device',       default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--max_pts',      type=int, default=200000,
                   help='Max points per component (random subsample if exceeded)')
    return p.parse_args()


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def load_depth_bin(path):
    """Load invsfm depth bin -> (H, W) float32 array."""
    with open(path, 'rb') as f:
        raw = f.read()
    parts = raw.split(b'&', 3)
    w = int(parts[0])
    h = int(parts[1])
    # c = int(parts[2])  # always 1
    data_start = len(parts[0]) + len(parts[1]) + len(parts[2]) + 3
    arr = np.frombuffer(raw[data_start:], dtype=np.float16).astype(np.float32)
    return arr.reshape(h, w)


def load_camera_bin(path):
    """Load camera bin -> K(3x3), R(3x3), T(3x1), h, w."""
    cam = np.fromfile(path, dtype=np.float32)
    K = cam[:9].reshape(3, 3)
    R = cam[9:18].reshape(3, 3)
    T = cam[18:21].reshape(3, 1)
    h = int(cam[21])
    w = int(cam[22])
    return K, R, T, h, w


def save_bin_float32(arr, path):
    """Save (N, C) float32 array as raw binary."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr.astype(np.float32).tofile(path)


def save_bin_uint8(arr, path):
    """Save (N, C) uint8 array as raw binary."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr.astype(np.uint8).tofile(path)


# ---------------------------------------------------------------------------
# Unproject dense depth to 3D world points
# ---------------------------------------------------------------------------

def unproject(depth, K, R, T, stride=4):
    """
    Unproject valid depth pixels to 3D world coordinates.
    depth: (H, W) float32, metric depth (0 = invalid)
    Returns xyz_world (N, 3), yx_pixels (N, 2) int
    """
    H, W = depth.shape
    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    xg, yg = np.meshgrid(xs, ys)          # (H', W')
    xg = xg.ravel()
    yg = yg.ravel()
    zs = depth[yg, xg]

    valid = zs > 0
    xg = xg[valid]
    yg = yg[valid]
    zs = zs[valid]

    # pixel -> camera coords
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    xc = (xg - cx) / fx * zs
    yc = (yg - cy) / fy * zs
    zc = zs
    xyz_cam = np.stack([xc, yc, zc], axis=1)   # (N, 3)

    # camera -> world: X_w = R^T (X_c - T)
    xyz_world = (xyz_cam - T.T) @ R             # (N, 3)  [R^T = R for orthonormal]

    return xyz_world, np.stack([yg, xg], axis=1)


# ---------------------------------------------------------------------------
# Kornia SIFT descriptor
# ---------------------------------------------------------------------------

def build_descriptor(patch_size, device):
    desc = KF.SIFTDescriptor(
        patch_size=patch_size,
        num_ang_bins=8,
        num_spatial_bins=4,
        rootsift=False,
    ).to(device).eval()
    return desc


def extract_patches_gpu(img_np, yx_pixels, patch_size, device):
    """
    Extract patches using vectorized numpy indexing (fast, no for-loop),
    then move to GPU for descriptor computation.
    img_np: (H, W, 3) uint8
    yx_pixels: (N, 2) int array
    Returns: patches tensor (N, patch_size, patch_size) float32, valid_mask (N,) bool
    """
    H, W = img_np.shape[:2]
    half = patch_size // 2

    # boundary valid mask
    ys = yx_pixels[:, 0]
    xs = yx_pixels[:, 1]
    valid_mask = (ys >= half) & (ys + half <= H) & (xs >= half) & (xs + half <= W)

    yx_valid = yx_pixels[valid_mask]
    if len(yx_valid) == 0:
        return None, valid_mask

    # grayscale (vectorized)
    gray = img_np.mean(axis=2).astype(np.float32)  # (H, W)

    # build index arrays for all patches at once: shape (N, P, P)
    N = len(yx_valid)
    P = patch_size
    dy = np.arange(P, dtype=np.int32) - half      # (P,)
    dx = np.arange(P, dtype=np.int32) - half      # (P,)
    # row indices: (N, P, P)
    row_idx = yx_valid[:, 0:1, np.newaxis] + dy[np.newaxis, :, np.newaxis]  # (N, P, 1)
    col_idx = yx_valid[:, 1:2, np.newaxis] + dx[np.newaxis, np.newaxis, :]  # (N, 1, P)
    # fancy index
    patches_np = gray[row_idx, col_idx]            # (N, P, P)

    patches_t = torch.from_numpy(patches_np)       # stay on CPU until compute_descriptors
    return patches_t, valid_mask


def compute_descriptors(patches_t, descriptor, device, batch_size):
    """
    patches_t: (N, P, P) float32 tensor (CPU)
    Returns (N, 128) uint8 numpy array.
    """
    all_desc = []
    N = patches_t.shape[0]
    for start in range(0, N, batch_size):
        batch = patches_t[start:start + batch_size].unsqueeze(1).to(device) / 255.0
        with torch.no_grad():
            d = descriptor(batch)
            d = torch.nn.functional.normalize(d, p=2, dim=1)
        all_desc.append(d.cpu().numpy())
    descs = np.concatenate(all_desc, axis=0)
    # COLMAP-style post-processing
    descs = np.minimum(descs, 0.2)
    norms = np.linalg.norm(descs, axis=1, keepdims=True)
    descs = descs / (norms + 1e-8)
    return np.clip(descs * 512.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Per-component processing
# ---------------------------------------------------------------------------

def process_component(scene, dense_name, comp, args, descriptor, device):  # noqa: keep device
    sfm_comp  = os.path.join(args.sfm_dir, scene, dense_name, comp)
    cam_dir   = os.path.join(sfm_comp, 'cameras')
    depth_dir = os.path.join(args.v1_depth_dir, scene, dense_name, 'depths')
    img_dir   = os.path.join(args.img_dir, scene, dense_name, 'imgs')
    out_comp  = os.path.join(args.out_dir, scene, dense_name, comp)

    out_xyz  = os.path.join(out_comp, 'points_xyz.bin')
    out_sift = os.path.join(out_comp, 'points_sift.bin')
    out_rgb  = os.path.join(out_comp, 'points_rgb.bin')

    if os.path.exists(out_xyz) and os.path.exists(out_sift):
        return 'skip'

    if not os.path.isdir(cam_dir):
        return 'no_cam'

    all_xyz  = []
    all_sift = []
    all_rgb  = []

    cam_bins = sorted(f for f in os.listdir(cam_dir) if f.endswith('.jpg.bin'))
    for cam_bin in cam_bins:
        img_name = cam_bin[:-4]                         # strip .bin -> .jpg
        img_stem = img_name[:-4]                        # strip .jpg

        depth_path = os.path.join(depth_dir, img_stem + '.bin')
        img_path   = os.path.join(img_dir,   img_name)
        cam_path   = os.path.join(cam_dir,   cam_bin)

        if not os.path.isfile(depth_path) or not os.path.isfile(img_path):
            continue

        # load
        try:
            K, R, T, cam_h, cam_w = load_camera_bin(cam_path)
            depth = load_depth_bin(depth_path)
            img_np = np.array(Image.open(img_path).convert('RGB'))
        except Exception:
            continue

        # resize img to match camera resolution if needed
        if img_np.shape[0] != cam_h or img_np.shape[1] != cam_w:
            img_np = np.array(Image.fromarray(img_np).resize((cam_w, cam_h), Image.BILINEAR))

        # resize depth to camera resolution if needed
        if depth.shape[0] != cam_h or depth.shape[1] != cam_w:
            depth = np.array(Image.fromarray(depth).resize((cam_w, cam_h), Image.NEAREST))

        # unproject
        xyz_world, yx_pix = unproject(depth, K, R, T, stride=args.stride)
        if len(xyz_world) == 0:
            continue

        # extract patches on GPU
        patches_t, valid_mask = extract_patches_gpu(img_np, yx_pix, args.patch_size, device)
        xyz_world = xyz_world[valid_mask]
        yx_pix    = yx_pix[valid_mask]

        if patches_t is None or len(xyz_world) == 0:
            continue

        # descriptors
        descs = compute_descriptors(patches_t, descriptor, device, args.batch_size)

        # rgb
        rgb = img_np[yx_pix[:, 0], yx_pix[:, 1], :]   # (N, 3)

        all_xyz.append(xyz_world)
        all_sift.append(descs)
        all_rgb.append(rgb)

    if not all_xyz:
        return 'empty'

    xyz_all  = np.concatenate(all_xyz,  axis=0)
    sift_all = np.concatenate(all_sift, axis=0)
    rgb_all  = np.concatenate(all_rgb,  axis=0)

    # subsample if too many points
    N = len(xyz_all)
    if N > args.max_pts:
        idx = np.random.choice(N, args.max_pts, replace=False)
        xyz_all  = xyz_all[idx]
        sift_all = sift_all[idx]
        rgb_all  = rgb_all[idx]

    save_bin_float32(xyz_all,  out_xyz)
    save_bin_uint8(sift_all,   out_sift)
    save_bin_uint8(rgb_all,    out_rgb)
    return f'ok:{len(xyz_all)}'


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f'Device: {device}')

    descriptor = build_descriptor(args.patch_size, device)

    if args.scene_list:
        with open(args.scene_list) as f:
            scenes = [l.strip() for l in f if l.strip()]
    else:
        scenes = sorted(os.listdir(args.sfm_dir))

    total_ok = total_skip = total_err = 0
    for si, scene in enumerate(scenes):
        sfm_scene = os.path.join(args.sfm_dir, scene)
        if not os.path.isdir(sfm_scene):
            continue
        for dense_name in sorted(os.listdir(sfm_scene)):
            dense_dir = os.path.join(sfm_scene, dense_name)
            if not os.path.isdir(dense_dir):
                continue
            for comp in sorted(os.listdir(dense_dir)):
                if not os.path.isdir(os.path.join(dense_dir, comp)):
                    continue
                status = process_component(scene, dense_name, comp, args, descriptor, device)
                if status.startswith('ok'):
                    total_ok += 1
                elif status == 'skip':
                    total_skip += 1
                else:
                    total_err += 1
                print(f'\r[{si+1}/{len(scenes)}] scene={scene} dense={dense_name} comp={comp} '
                      f'ok={total_ok} skip={total_skip} err={total_err} -> {status}    ',
                      end='', flush=True)

    print(f'\nDone. ok={total_ok} skip={total_skip} err={total_err}')


if __name__ == '__main__':
    main()