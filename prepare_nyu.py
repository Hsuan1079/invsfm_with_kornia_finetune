# prepare_nyu.py
#
# Computes Kornia SIFT descriptors for NYU scenes in invsfm.
# Unlike MegaDepth, NYU sfm data does not have images.txt with keypoint
# positions. Instead, we project each 3D point using the camera K,R,T from
# the nearest camera file, then extract a 32x32 patch from the GT image.
#
# Relies on existing data layout:
#   data/nyu_sfm/<scene>/<comp>/points_xyz.bin
#   data/nyu_sfm/<scene>/<comp>/cameras/<img>.ppm.bin   <- K,R,T,h,w
#   data/nyu_5k/<scene>/images/<img>.jpg                <- GT image (640x480)
#
# Output:
#   data/nyu_sfm_kornia/<scene>/<comp>/points_sift.bin
#
# Then updates annotation files: replaces sift column for NYU rows.
#
# Usage (run from /work/u313553047/invsfm/):
#   python prepare_nyu.py \
#       --data_dir  data \
#       --out_sift  data/nyu_sfm_kornia \
#       --ann_in    data/anns/full \
#       --ann_out   data/anns/full_kornia \
#       --patch_size 32 \
#       --batch_size 1024 \
#       --device cuda

import argparse
import os
import sys
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import kornia.feature as KF


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir',   default='data')
    p.add_argument('--out_sift',   default='data/nyu_sfm_kornia')
    p.add_argument('--ann_in',     default='data/anns/full')
    p.add_argument('--ann_out',    default='data/anns/full_kornia')
    p.add_argument('--patch_size', type=int, default=32)
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--device',
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()


def load_camera(bin_path):
    cam = np.fromfile(bin_path, dtype=np.float32)
    K = cam[:9].reshape(3, 3)
    R = cam[9:18].reshape(3, 3)
    T = cam[18:21].reshape(3, 1)
    h = int(cam[21])
    w = int(cam[22])
    return K, R, T, h, w


def project_points(xyz, K, R, T):
    """Project (N,3) world points to (N,2) image coords. Returns xy and mask (in front of camera)."""
    # Camera coords: P_c = R @ P_w + T
    pts_c = (R @ xyz.T + T).T          # (N, 3)
    valid = pts_c[:, 2] > 0
    # Image coords
    pts_img = (K @ pts_c.T).T          # (N, 3)
    x = pts_img[:, 0] / (pts_img[:, 2] + 1e-8)
    y = pts_img[:, 1] / (pts_img[:, 2] + 1e-8)
    return x, y, valid


def extract_patches_batch(img_np, xs, ys, patch_size):
    """Extract multiple patches from one image at once."""
    half = patch_size // 2
    if img_np.ndim == 3:
        gray = img_np.mean(axis=2).astype(np.float32)
    else:
        gray = img_np.astype(np.float32)
    pad = half + 1
    padded = np.pad(gray, pad, mode='edge')
    patches = []
    for x, y in zip(xs, ys):
        cx = int(round(x)) + pad
        cy = int(round(y)) + pad
        patches.append(padded[cy-half:cy-half+patch_size, cx-half:cx-half+patch_size])
    return patches


def compute_descriptors(patches_np, descriptor, device, batch_size):
    all_desc = []
    for start in range(0, len(patches_np), batch_size):
        batch = patches_np[start:start + batch_size]
        t = torch.from_numpy(
                np.stack(batch)[:, None]).float().to(device) / 255.0
        with torch.no_grad():
            desc = descriptor(t)
            desc = F.normalize(desc, p=2, dim=1)
        all_desc.append(desc.cpu().numpy())
    return np.concatenate(all_desc, axis=0)   # (N, 128)


def process_component(scene, comp, data_dir, out_sift_path,
                      descriptor, device, batch_size, patch_size):
    if os.path.exists(out_sift_path):
        return True

    xyz_path = os.path.join(data_dir, 'nyu_sfm', scene, comp, 'points_xyz.bin')
    cam_dir  = os.path.join(data_dir, 'nyu_sfm', scene, comp, 'cameras')
    img_dir  = os.path.join(data_dir, 'nyu_5k', scene, 'images')

    if not os.path.isfile(xyz_path) or not os.path.isdir(cam_dir):
        return False

    xyz = np.fromfile(xyz_path, dtype=np.float32).reshape(-1, 3)
    N = len(xyz)

    # Collect all camera files (.ppm.bin)
    cam_files = sorted(f for f in os.listdir(cam_dir) if f.endswith('.ppm.bin'))
    if not cam_files:
        return False

    # Load all cameras
    cameras = []
    for cf in cam_files:
        K, R, T, h, w = load_camera(os.path.join(cam_dir, cf))
        base = cf[:-8]   # strip .ppm.bin
        jpg  = os.path.join(img_dir, base + '.jpg')
        cameras.append((K, R, T, h, w, jpg))

    # For each 3D point, find the first camera it projects into (in front,
    # within image bounds) and load the patch from that camera's GT image.
    img_cache = {}
    def get_img(jpg_path):
        if jpg_path not in img_cache:
            if os.path.exists(jpg_path):
                img_cache[jpg_path] = np.array(Image.open(jpg_path).convert('RGB'))
            else:
                img_cache[jpg_path] = None
            # Limit cache size
            if len(img_cache) > 50:
                del img_cache[next(iter(img_cache))]
        return img_cache[jpg_path]

    # Project all points through all cameras, pick first visible camera per point
    # To avoid O(N*C) per-point loop: batch-project through each camera,
    # assign patches for points not yet assigned.
    assigned  = np.zeros(N, dtype=bool)
    patches   = [None] * N
    blank     = np.zeros((patch_size, patch_size), dtype=np.float32)

    rng = np.random.RandomState(42)
    cam_order = rng.permutation(len(cameras))
    print(f'    Projecting {N} points through {len(cameras)} cameras...', flush=True)

    for ci in cam_order:
        K, R, T, h, w, jpg = cameras[ci]
        remaining = np.where(~assigned)[0]
        if len(remaining) == 0:
            break

        x, y, valid = project_points(xyz[remaining], K, R, T)
        in_bounds = valid & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        hit_idx = remaining[in_bounds]
        if len(hit_idx) == 0:
            continue

        img_np = get_img(jpg)
        if img_np is None:
            continue

        hit_x = x[in_bounds]
        hit_y = y[in_bounds]
        new_mask = ~assigned[hit_idx]
        new_hit_idx = hit_idx[new_mask]
        new_xs = hit_x[new_mask]
        new_ys = hit_y[new_mask]
        if len(new_hit_idx) > 0:
            for idx, patch in zip(new_hit_idx,
                                  extract_patches_batch(img_np, new_xs, new_ys, patch_size)):
                patches[idx] = patch
                assigned[idx] = True

    # Fill unassigned with blank
    for i in range(N):
        if patches[i] is None:
            patches[i] = blank

    print(f'    Computing descriptors ({assigned.sum()}/{N} assigned)...', flush=True)
    descs_f32 = compute_descriptors(patches, descriptor, device, batch_size)
    descs_u8  = np.clip(descs_f32 * 255.0, 0, 255).astype(np.uint8)

    os.makedirs(os.path.dirname(out_sift_path), exist_ok=True)
    descs_u8.tofile(out_sift_path)
    return True


def main():
    args   = parse_args()
    device = torch.device(args.device)
    print('Device:', device)

    os.makedirs(args.out_sift, exist_ok=True)
    os.makedirs(args.ann_out,  exist_ok=True)

    descriptor = KF.SIFTDescriptor(
        patch_size=args.patch_size,
        num_ang_bins=8,
        num_spatial_bins=4,
        rootsift=False,
    ).to(device).eval()

    # -----------------------------------------------------------------------
    # Read annotation files, collect unique NYU components
    splits   = ['train', 'val', 'test']
    ann_data = {}
    for split in splits:
        fp = os.path.join(args.ann_in, f'{split}.txt')
        if not os.path.exists(fp):
            ann_data[split] = []
            continue
        with open(fp) as f:
            ann_data[split] = [line.strip().split() for line in f if line.strip()]

    # Collect unique NYU components: sift_rel -> (scene, comp)
    unique_comps = {}
    for split, lines in ann_data.items():
        for cols in lines:
            if len(cols) < 3:
                continue
            sift_rel = cols[2]
            if not sift_rel.startswith('nyu_sfm/'):
                continue
            if sift_rel in unique_comps:
                continue
            parts = sift_rel.replace('\\', '/').split('/')
            # parts: ['nyu_sfm', '<scene>', '<comp>', 'points_sift.bin']
            if len(parts) < 4:
                continue
            scene = parts[1]
            comp  = parts[2]
            unique_comps[sift_rel] = (scene, comp)

    print(f'Found {len(unique_comps)} unique NYU components to process')

    # -----------------------------------------------------------------------
    # Process each component
    sift_remap = {}
    for i, (old_sift_rel, (scene, comp)) in enumerate(unique_comps.items()):
        new_sift_rel = os.path.join(
            os.path.basename(args.out_sift),
            scene, comp, 'points_sift.bin')
        new_sift_abs = os.path.join(args.data_dir, new_sift_rel)

        ok = process_component(
            scene, comp, args.data_dir, new_sift_abs,
            descriptor, device, args.batch_size, args.patch_size)

        if ok:
            sift_remap[old_sift_rel] = new_sift_rel
            status = 'OK'
        else:
            sift_remap[old_sift_rel] = old_sift_rel
            status = 'FAILED (kept original)'

        print(f'[{i+1}/{len(unique_comps)}] {scene}/{comp}  {status}')
        sys.stdout.flush()

    # -----------------------------------------------------------------------
    # Write updated annotation files (replace NYU sift column only)
    for split, lines in ann_data.items():
        out_path = os.path.join(args.ann_out, f'{split}.txt')
        # Read existing output if already partially written by prepare_megadepth
        if os.path.exists(out_path):
            with open(out_path) as f:
                existing = [l.strip().split() for l in f if l.strip()]
            # Build lookup by first 5 cols (all except sift)
            # Replace NYU sift column
            out_lines = []
            for cols in existing:
                if len(cols) >= 3 and cols[2].startswith('nyu_sfm/'):
                    cols[2] = sift_remap.get(cols[2], cols[2])
                out_lines.append(' '.join(cols))
            with open(out_path, 'w') as f:
                f.write('\n'.join(out_lines) + '\n')
        else:
            # Write fresh
            with open(out_path, 'w') as f:
                for cols in lines:
                    if len(cols) >= 3:
                        cols[2] = sift_remap.get(cols[2], cols[2])
                    f.write(' '.join(cols) + '\n')
        print(f'Wrote {out_path}')

    print('Done.')


if __name__ == '__main__':
    main()
