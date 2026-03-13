# prepare_megadepth.py
#
# Replaces COLMAP SIFT descriptors in the existing invsfm megadepth_sfm data
# with Kornia SIFT descriptors (patch_size=32), then generates new annotation
# files for train_coarse_kornia.py.
#
# Relies on the existing demo-data layout:
#   data/megadepth_sfm/<scene>/dense<d>/<comp>/points_xyz.bin
#   data/megadepth_sfm/<scene>/dense<d>/<comp>/points_rgb.bin
#   data/megadepth_sfm/<scene>/dense<d>/<comp>/points_sift.bin   <- COLMAP SIFT
#   data/megadepth_sfm/<scene>/dense<d>/<comp>/cameras/<img>.bin <- camera
#   data/megadepth_5k/<scene>/dense<d>/images/<img>              <- gt image
#   data/megadepth_5k/<scene>/dense<d>/depths/<img>.bin          <- gt depth
#
# For each component this script:
#   1. Reads points_xyz.bin to know the number of 3D points (N)
#   2. Reads the corresponding images from MegaDepth_v1_SfM (the original
#      full-res images are needed to extract 32x32 patches around keypoints).
#      Keypoint (x, y) positions come from the camera .bin files + original
#      COLMAP images.txt  (in MegaDepth_v1_SfM/<scene>/sparse/manhattan/<comp>/)
#   3. Computes Kornia SIFT descriptors (128-dim, L2-normalised).
#   4. Saves as data/megadepth_sfm_kornia/<scene>/dense<d>/<comp>/points_sift.bin
#      (all other files are symlinked / path-referenced from the original).
#   5. Writes new annotation files with the sift column replaced.
#
# Usage (run from /work/u313553047/invsfm/):
#   python prepare_megadepth.py \
#       --sfm_v1    /work/u313553047/MegaDepth_v1_SfM \
#       --data_dir  data \
#       --out_sift  data/megadepth_sfm_kornia \
#       --ann_in    data/anns/demo_5k \
#       --ann_out   data/anns/demo_5k_kornia \
#       --patch_size 32 \
#       --batch_size 1024 \
#       --device    cuda

import argparse
import os
import sys
import glob
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import kornia.feature as KF
import colmap.read_model as read_model

# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--sfm_v1',    required=True,
                   help='Path to MegaDepth_v1_SfM root (for raw images + keypoints)')
    p.add_argument('--data_dir',  default='data',
                   help='invsfm data root (default: data)')
    p.add_argument('--out_sift',  default='data/megadepth_sfm_kornia',
                   help='Where to write new points_sift.bin files')
    p.add_argument('--ann_in',    default='data/anns/demo_5k',
                   help='Existing annotation directory (train/val/test .txt)')
    p.add_argument('--ann_out',   default='data/anns/demo_5k_kornia',
                   help='Output annotation directory')
    p.add_argument('--patch_size', type=int, default=32)
    p.add_argument('--batch_size', type=int, default=1024)
    p.add_argument('--device',
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    return p.parse_args()

# ---------------------------------------------------------------------------

def extract_patches_batch(img_np, xs, ys, patch_size):
    """Extract multiple patches from one image at once (vectorized)."""
    half = patch_size // 2
    H, W = img_np.shape[:2]
    if img_np.ndim == 3:
        gray = img_np.mean(axis=2).astype(np.float32)
    else:
        gray = img_np.astype(np.float32)
    # Pad image so we don't need per-patch boundary checks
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

# ---------------------------------------------------------------------------

def find_colmap_comp(sfm_v1_root, scene, dense_idx, comp_idx):
    """
    Map invsfm 'dense<d>/<comp>' back to MegaDepth_v1_SfM sparse model dir.
    MegaDepth_v1_SfM layout: <scene>/sparse/manhattan/<comp>/
    The dense index d maps to the same-indexed manhattan component.
    """
    manhattan = os.path.join(sfm_v1_root, scene, 'sparse', 'manhattan')
    if not os.path.isdir(manhattan):
        return None
    comps = sorted([c for c in os.listdir(manhattan)
                    if os.path.isdir(os.path.join(manhattan, c))])
    # dense0/0 -> manhattan/0, dense1/0 -> manhattan/1, etc.
    # comp_idx inside dense is always '0' (single component per dense)
    try:
        return os.path.join(manhattan, comps[dense_idx])
    except IndexError:
        return None


def process_component(sfm_comp_dir, scene_img_dir, xyz_path,
                      out_sift_path, descriptor, device, batch_size,
                      patch_size):
    """
    Compute Kornia SIFT for all 3D points in one component.
    sfm_comp_dir: path to cameras.txt/images.txt/points3D.txt
    scene_img_dir: path to raw images for this scene
    xyz_path: existing points_xyz.bin (to get point count & ordering)
    out_sift_path: where to write the new points_sift.bin
    """
    if os.path.exists(out_sift_path):
        return True   # already done

    # Load COLMAP text model for keypoint positions
    cameras_txt = os.path.join(sfm_comp_dir, 'cameras.txt')
    images_txt  = os.path.join(sfm_comp_dir, 'images.txt')
    pts_txt     = os.path.join(sfm_comp_dir, 'points3D.txt')
    if not all(os.path.exists(f) for f in [cameras_txt, images_txt, pts_txt]):
        print(f'    [SKIP] missing txt files in {sfm_comp_dir}')
        return False

    images   = read_model.read_images_text(images_txt)
    points3D = read_model.read_points3D_text(pts_txt)

    # Load xyz to get ordering (same order as saved in invsfm pipeline)
    pcl_xyz = np.reshape(np.fromfile(xyz_path, dtype=np.float32), (-1, 3))
    N = len(pcl_xyz)

    if len(points3D) != N:
        print(f'    [WARN] point count mismatch: xyz={N}, points3D={len(points3D)}')
        # proceed anyway; use min length

    pt3d_ids = list(points3D.keys())
    total_pts = len(pt3d_ids)
    patches = [None] * total_pts
    blank   = np.zeros((patch_size, patch_size), dtype=np.float32)

    # Group points by their first available image (to batch per-image)
    # img_id -> list of (patch_idx, x, y)
    from collections import defaultdict
    img_to_pts = defaultdict(list)
    rng = np.random.RandomState(42)

    print(f'    Grouping {total_pts} points by image...', flush=True)
    for pi, pt3d_id in enumerate(pt3d_ids):
        pt = points3D[pt3d_id]
        obs_order = rng.permutation(len(pt.image_ids))
        for oi in obs_order:
            img_id = pt.image_ids[oi]
            if img_id not in images:
                continue
            name = images[img_id].name
            fp   = os.path.join(scene_img_dir, name)
            if not os.path.exists(fp):
                continue
            pt2d_idx = pt.point2D_idxs[oi]
            xy = images[img_id].xys[pt2d_idx]
            img_to_pts[img_id].append((pi, xy[0], xy[1]))
            break

    print(f'    Extracting patches from {len(img_to_pts)} images...', flush=True)
    done = 0
    for img_id, pt_list in img_to_pts.items():
        name   = images[img_id].name
        fp     = os.path.join(scene_img_dir, name)
        try:
            img_np = np.array(Image.open(fp).convert('RGB'))
        except Exception:
            continue
        idxs   = [p[0] for p in pt_list]
        xs     = [p[1] for p in pt_list]
        ys     = [p[2] for p in pt_list]
        for idx, patch in zip(idxs, extract_patches_batch(img_np, xs, ys, patch_size)):
            patches[idx] = patch
        done += len(pt_list)
        if done % 50000 == 0:
            print(f'      {done}/{total_pts} patches done', flush=True)

    # Fill unassigned
    for i in range(total_pts):
        if patches[i] is None:
            patches[i] = blank

    print(f'    Computing descriptors...', flush=True)
    descs_f32 = compute_descriptors(patches, descriptor, device, batch_size)
    descs_u8  = np.clip(descs_f32 * 255.0, 0, 255).astype(np.uint8)

    os.makedirs(os.path.dirname(out_sift_path), exist_ok=True)
    descs_u8.tofile(out_sift_path)
    return True

# ---------------------------------------------------------------------------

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
    # Build set of unique (scene, dense_d, comp) from all annotation splits
    # Each annotation line: xyz rgb sift cam gt_img gt_depth
    splits = ['train', 'val', 'test']
    ann_data = {}
    for split in splits:
        fp = os.path.join(args.ann_in, f'{split}.txt')
        if not os.path.exists(fp):
            ann_data[split] = []
            continue
        with open(fp) as f:
            ann_data[split] = [line.strip().split() for line in f if line.strip()]

    # Collect unique components (keyed by sift path)
    unique_comps = {}   # sift_path -> (xyz_path, scene, dense_idx, comp_idx)
    for split, lines in ann_data.items():
        for cols in lines:
            if len(cols) < 3:
                continue
            xyz_rel  = cols[0]   # e.g. megadepth_sfm/0000/dense0/0/points_xyz.bin
            sift_rel = cols[2]   # e.g. megadepth_sfm/0000/dense0/0/points_sift.bin
            if sift_rel in unique_comps:
                continue
            # Parse scene/dense/comp from path
            parts = xyz_rel.replace('\\', '/').split('/')
            # parts: ['megadepth_sfm', '0000', 'dense0', '0', 'points_xyz.bin']
            if len(parts) < 5:
                continue
            scene      = parts[1]
            dense_name = parts[2]           # e.g. 'dense0'
            comp_name  = parts[3]           # e.g. '0'
            dense_idx  = int(dense_name.replace('dense', ''))
            comp_idx   = int(comp_name)
            xyz_abs    = os.path.join(args.data_dir, xyz_rel)
            unique_comps[sift_rel] = (xyz_abs, scene, dense_idx, comp_idx)

    print(f'Found {len(unique_comps)} unique components to process')

    # -----------------------------------------------------------------------
    # Process each component
    sift_remap = {}   # old_sift_rel -> new_sift_rel
    for i, (old_sift_rel, (xyz_abs, scene, dense_idx, comp_idx)) in \
            enumerate(unique_comps.items()):

        sfm_comp = find_colmap_comp(args.sfm_v1, scene, dense_idx, comp_idx)
        scene_img_dir = os.path.join(args.sfm_v1, scene, 'images')

        if sfm_comp is None or not os.path.isdir(sfm_comp):
            print(f'[{i+1}/{len(unique_comps)}] {scene}/dense{dense_idx}/{comp_idx}'
                  f'  [SKIP] no colmap dir found')
            sift_remap[old_sift_rel] = old_sift_rel   # keep original
            continue

        # New sift path: data/megadepth_sfm_kornia/<scene>/dense<d>/<comp>/points_sift.bin
        new_sift_rel = os.path.join(
            os.path.basename(args.out_sift),
            scene, f'dense{dense_idx}', str(comp_idx), 'points_sift.bin')
        new_sift_abs = os.path.join(args.data_dir, new_sift_rel)

        ok = process_component(
            sfm_comp, scene_img_dir, xyz_abs,
            new_sift_abs, descriptor, device, args.batch_size, args.patch_size)

        if ok:
            sift_remap[old_sift_rel] = new_sift_rel
            status = 'OK'
        else:
            sift_remap[old_sift_rel] = old_sift_rel
            status = 'FAILED (kept original)'

        print(f'[{i+1}/{len(unique_comps)}] {scene}/dense{dense_idx}/{comp_idx}  {status}')
        sys.stdout.flush()

    # -----------------------------------------------------------------------
    # Write new annotation files (replace sift column)
    for split, lines in ann_data.items():
        out_path = os.path.join(args.ann_out, f'{split}.txt')
        with open(out_path, 'w') as f:
            for cols in lines:
                if len(cols) >= 3:
                    cols[2] = sift_remap.get(cols[2], cols[2])
                f.write(' '.join(cols) + '\n')
        print(f'Wrote {len(lines):6d} lines -> {out_path}')

    print('Done.')

if __name__ == '__main__':
    main()
