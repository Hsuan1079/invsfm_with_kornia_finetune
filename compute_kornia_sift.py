# compute_kornia_sift.py
# Offline preprocessing script to replace COLMAP SIFT descriptors with
# Kornia SIFT descriptors computed from 32x32 image patches.
#
# Usage:
#   python compute_kornia_sift.py \
#       --database  data/scene/colmap/database.db \
#       --points3D  data/scene/colmap/sparse/points3D.bin \
#       --images    data/scene/colmap/sparse/images.bin \
#       --cameras   data/scene/colmap/sparse/cameras.bin \
#       --img_dir   data/scene/images \
#       --out_sift  data/scene/pts_sift.bin   # replaces original sift .bin
#
# The output .bin file has the same layout as the original:
#   N x 128  uint8  (Kornia SIFT descriptor, range 0-255)
# Points are written in the same order as points3D.bin keys.

import argparse
import os
import numpy as np
from PIL import Image
import torch
import kornia
import kornia.feature as KF
import colmap.database as database
import colmap.read_model as read_model

# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--database',  required=True, help='Path to colmap database.db')
    p.add_argument('--points3D',  required=True, help='Path to points3D.bin')
    p.add_argument('--images',    required=True, help='Path to images.bin')
    p.add_argument('--cameras',   required=True, help='Path to cameras.bin')
    p.add_argument('--img_dir',   required=True, help='Directory containing raw images')
    p.add_argument('--out_sift',  required=True, help='Output .bin path for Kornia descriptors')
    p.add_argument('--patch_size', type=int, default=32, help='Patch size for Kornia SIFT (default: 32)')
    p.add_argument('--batch_size', type=int, default=512, help='Batch size for descriptor computation')
    p.add_argument('--device',    default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()

# ---------------------------------------------------------------------------

def load_keypoints(database_fp):
    """Return dict: image_id -> keypoints array (N, 6): x, y, a11, a12, a21, a22."""
    db = database.COLMAPDatabase.connect(database_fp)
    kpts = {}
    for image_id, data, rows, cols in db.execute(
            'SELECT image_id, data, rows, cols FROM keypoints'):
        arr = database.blob_to_array(data, np.float32, (rows, cols))
        # COLMAP stores: x, y, a11, a12, a21, a22 (affine 2x2 matrix)
        # Pad with identity affine if cols < 6
        if cols < 6:
            n = arr.shape[0]
            full = np.zeros((n, 6), dtype=np.float32)
            full[:, :cols] = arr
            # default affine = identity (scale=1)
            if cols < 3:
                full[:, 2] = 1.0; full[:, 5] = 1.0
            arr = full
        kpts[image_id] = arr[:, :6]
    db.close()
    return kpts

def extract_patch_affine(img_np, x, y, affine_2x2, patch_size):
    """
    Extract a patch using the COLMAP affine transformation, matching how
    COLMAP SIFT computes its descriptor patches.

    The affine matrix A maps from patch coords to image coords:
        img_pt = A @ patch_pt + [x, y]
    where patch_pt is in [-patch_size/2, patch_size/2].

    img_np: HxWx3 or HxW uint8 numpy array
    affine_2x2: 2x2 numpy array [[a11,a12],[a21,a22]]
    Returns float32 numpy array of shape (patch_size, patch_size).
    """
    import cv2
    H, W = img_np.shape[:2]

    # Convert to grayscale
    if img_np.ndim == 3:
        gray = np.mean(img_np, axis=2).astype(np.float32)
    else:
        gray = img_np.astype(np.float32)

    # Build the 2x3 affine matrix for cv2.warpAffine
    # Maps from destination (patch) coords to source (image) coords.
    # patch coords: [0, patch_size) -> centered at patch_size/2
    # We want: src = A @ (dst - center) + [x, y]
    half = patch_size / 2.0
    # M maps dst -> src:
    #   src_x = a11*(dst_x - half) + a12*(dst_y - half) + x
    #   src_y = a21*(dst_x - half) + a22*(dst_y - half) + y
    a11, a12, a21, a22 = affine_2x2.ravel()
    tx = x - a11 * half - a12 * half
    ty = y - a21 * half - a22 * half
    M = np.array([[a11, a12, tx],
                  [a21, a22, ty]], dtype=np.float64)

    patch = cv2.warpAffine(gray, M, (patch_size, patch_size),
                           flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REFLECT)
    return patch.astype(np.float32)

# ---------------------------------------------------------------------------

def compute_descriptors_batch(patches_np, descriptor, device, batch_size):
    """
    patches_np: list of (patch_size, patch_size) float32 arrays
    Returns numpy array (N, 128) float32 in [0, 255].
    """
    N = len(patches_np)
    all_desc = []

    for start in range(0, N, batch_size):
        batch = patches_np[start:start + batch_size]
        # shape: (B, 1, patch_size, patch_size)
        t = torch.from_numpy(np.stack(batch)[:, None, :, :]).to(device)
        # normalise to [0, 1]
        t = t / 255.0
        with torch.no_grad():
            desc = descriptor(t)          # (B, 128)
            # L2 normalisation (same as SIFTBaseDescriptor.forward)
            desc = torch.nn.functional.normalize(desc, p=2, dim=1)
        all_desc.append(desc.cpu().numpy())

    return np.concatenate(all_desc, axis=0)   # (N, 128)

# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    device = torch.device(args.device)
    print(f'Using device: {device}')

    # Kornia SIFT descriptor — same config as NinjaNet's SIFTBaseDescriptor
    # SIFTDescriptor(patch_size=32, num_ang_bins=8, num_spatial_bins=4) -> 128-dim
    descriptor = KF.SIFTDescriptor(
        patch_size=args.patch_size,
        num_ang_bins=8,
        num_spatial_bins=4,
        rootsift=False,   # we apply L2 norm manually to stay consistent with NinjaNet
    ).to(device).eval()

    # -----------------------------------------------------------------------
    # Load colmap data
    print('Loading colmap data...')
    keypoints  = load_keypoints(args.database)
    points3D   = read_model.read_points3d_binary(args.points3D)
    images_col = read_model.read_images_binary(args.images)

    # image_id -> filename
    id2name = {img_id: img.name for img_id, img in images_col.items()}

    # Cache loaded images (grayscale numpy)
    img_cache = {}

    def get_image(image_id):
        if image_id not in img_cache:
            name = id2name[image_id]
            fp = os.path.join(args.img_dir, name)
            img = np.array(Image.open(fp).convert('RGB'))
            img_cache[image_id] = img
            # keep cache small
            if len(img_cache) > 50:
                oldest = next(iter(img_cache))
                del img_cache[oldest]
        return img_cache[image_id]

    # -----------------------------------------------------------------------
    # For each 3D point pick one observation, extract patch, compute descriptor
    print(f'Processing {len(points3D)} 3D points...')

    pt3d_ids = list(points3D.keys())   # preserve order

    patches = []
    for pt3d_id in pt3d_ids:
        pt = points3D[pt3d_id]
        # pick a random observation (same strategy as original load_data.py)
        idx = np.random.randint(len(pt.image_ids))
        img_id = pt.image_ids[idx]
        pt2d_idx = pt.point2D_idxs[idx]

        img_np = get_image(img_id)
        kp = keypoints[img_id][pt2d_idx]   # (x, y, a11, a12, a21, a22)
        affine = kp[2:6].reshape(2, 2)
        patch = extract_patch_affine(img_np, kp[0], kp[1], affine, args.patch_size)
        patches.append(patch)

    # -----------------------------------------------------------------------
    # Compute descriptors in batches
    print(f'Computing Kornia SIFT descriptors (patch_size={args.patch_size})...')
    descs_f32 = compute_descriptors_batch(patches, descriptor, device, args.batch_size)
    # descs_f32: (N, 128), range roughly [0, 1] after rootsift normalisation

    # Apply COLMAP-style post-processing to match COLMAP SIFT distribution:
    # clamp to 0.2, re-normalize, scale by 512, clamp to 255.
    # This ensures the uint8 values have the same mean/std/range as COLMAP SIFT
    # so that /127.5-1 normalization in training produces a proper [-1,1] range.
    descs_f32 = np.minimum(descs_f32, 0.2)
    norms = np.linalg.norm(descs_f32, axis=1, keepdims=True)
    descs_f32 = descs_f32 / (norms + 1e-8)
    descs_u8 = np.clip(descs_f32 * 512.0, 0, 255).astype(np.uint8)

    # -----------------------------------------------------------------------
    # Save
    os.makedirs(os.path.dirname(os.path.abspath(args.out_sift)), exist_ok=True)
    descs_u8.tofile(args.out_sift)
    print(f'Saved {descs_u8.shape[0]} descriptors -> {args.out_sift}')
    print('Done.')

if __name__ == '__main__':
    main()
