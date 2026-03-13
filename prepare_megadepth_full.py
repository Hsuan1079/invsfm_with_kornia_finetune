# prepare_megadepth_full.py
#
# Converts MegaDepth_v1 .h5 depth maps to invsfm .bin format and builds
# full annotation files (train/val/test) using all available MegaDepth scenes.
#
# The .bin depth format is: "W&H&C&<raw float16 bytes>"
# (same as megadepth_5k depths, see load_data.py:load_depth_map)
#
# Usage (run from /work/u313553047/invsfm/):
#   python prepare_megadepth_full.py \
#       --md_v1     /work/u313553047/phoenix/S6/zl548/MegaDepth_v1 \
#       --sfm_dir   data/megadepth_sfm \
#       --kornia_dir data/megadepth_sfm_kornia \
#       --out_depth data/megadepth_v1_depths \
#       --out_anns  data/anns/full_v1_kornia \
#       --scene_list data/anns/megadepth/train.txt \
#       --split     train \
#       --val_frac  0.05 \
#       --workers   8

import argparse
import os
import sys
import numpy as np
import h5py
from multiprocessing import Pool
from functools import partial

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--md_v1', required=True,
                   help='Path to MegaDepth_v1 root (with <scene>/dense<d>/imgs/ and depths/)')
    p.add_argument('--sfm_dir', default='data/megadepth_sfm',
                   help='Path to megadepth_sfm directory')
    p.add_argument('--kornia_dir', default='data/megadepth_sfm_kornia',
                   help='Path to megadepth_sfm_kornia directory (Kornia SIFT)')
    p.add_argument('--out_depth', default='data/megadepth_v1_depths',
                   help='Output directory for converted .bin depth files')
    p.add_argument('--out_anns', default='data/anns/full_v1_kornia',
                   help='Output annotation directory')
    p.add_argument('--scene_list', default=None,
                   help='File with scene IDs to process (one per line). If None, use all scenes in sfm_dir.')
    p.add_argument('--val_frac', type=float, default=0.05,
                   help='Fraction of annotations to use for val (default: 0.05)')
    p.add_argument('--test_frac', type=float, default=0.02,
                   help='Fraction of annotations to use for test (default: 0.02)')
    p.add_argument('--workers', type=int, default=4,
                   help='Number of parallel workers for depth conversion')
    p.add_argument('--skip_depth_convert', action='store_true',
                   help='Skip .h5 -> .bin conversion (if already done)')
    return p.parse_args()


def h5_to_bin(h5_path, bin_path):
    """Convert a MegaDepth_v1 .h5 depth file to invsfm .bin format."""
    try:
        with h5py.File(h5_path, 'r') as f:
            depth = f['depth'][:].astype(np.float16)  # H x W
        h, w = depth.shape
        os.makedirs(os.path.dirname(bin_path), exist_ok=True)
        header = '{}&{}&{}&'.format(w, h, 1).encode()
        with open(bin_path, 'wb') as f:
            f.write(header)
            f.write(depth.reshape(h, w, 1).tobytes())
        return True
    except Exception as e:
        return False


def convert_scene_depths(scene, md_v1, out_depth):
    """Convert all .h5 depths for one scene."""
    converted = 0
    skipped = 0
    for dense_name in sorted(os.listdir(os.path.join(md_v1, scene))):
        depth_dir_h5 = os.path.join(md_v1, scene, dense_name, 'depths')
        if not os.path.isdir(depth_dir_h5):
            continue
        depth_dir_bin = os.path.join(out_depth, scene, dense_name, 'depths')
        for fname in os.listdir(depth_dir_h5):
            if not fname.endswith('.h5'):
                continue
            h5_path = os.path.join(depth_dir_h5, fname)
            bin_name = fname[:-3] + '.bin'  # strip .h5, add .bin
            bin_path = os.path.join(depth_dir_bin, bin_name)
            if os.path.exists(bin_path):
                skipped += 1
                continue
            if h5_to_bin(h5_path, bin_path):
                converted += 1
    return converted, skipped


def iter_scene_annotations(scene, sfm_dir, kornia_dir, md_v1, out_depth, data_root):
    """
    Yield annotation rows for one MegaDepth scene using MegaDepth_v1 GT images/depths.
    Row format: pts_xyz pts_rgb pts_sift camera gt_img gt_depth
    All paths are relative to data_root.
    """
    sfm_scene = os.path.join(sfm_dir, scene)
    if not os.path.isdir(sfm_scene):
        return

    for dense_name in sorted(os.listdir(sfm_scene)):
        dense_dir = os.path.join(sfm_scene, dense_name)
        if not os.path.isdir(dense_dir):
            continue

        img_dir_v1   = os.path.join(md_v1, scene, dense_name, 'imgs')
        depth_dir_bin = os.path.join(out_depth, scene, dense_name, 'depths')

        if not os.path.isdir(img_dir_v1):
            continue

        for comp in sorted(os.listdir(dense_dir)):
            comp_dir = os.path.join(dense_dir, comp)
            if not os.path.isdir(comp_dir):
                continue

            # Use kornia_dir xyz/rgb if available (e.g. dense v4), else fall back to sfm_dir
            kornia_xyz = os.path.join(kornia_dir, scene, dense_name, comp, 'points_xyz.bin')
            if os.path.isfile(kornia_xyz):
                xyz_abs = kornia_xyz
                rgb_abs = os.path.join(kornia_dir, scene, dense_name, comp, 'points_rgb.bin')
            else:
                xyz_abs = os.path.join(sfm_dir, scene, dense_name, comp, 'points_xyz.bin')
                rgb_abs = os.path.join(sfm_dir, scene, dense_name, comp, 'points_rgb.bin')
            if not os.path.isfile(xyz_abs):
                continue

            xyz_rel  = os.path.relpath(xyz_abs, data_root)
            rgb_rel  = os.path.relpath(rgb_abs, data_root)
            cam_dir  = os.path.join(comp_dir, 'cameras')
            if not os.path.isdir(cam_dir):
                continue

            # Kornia SIFT path
            kornia_sift = os.path.join(kornia_dir, scene, dense_name, comp, 'points_sift.bin')
            if os.path.isfile(kornia_sift):
                sift_rel = os.path.relpath(kornia_sift, data_root)
            else:
                # fallback to original COLMAP SIFT
                sift_rel = os.path.relpath(
                    os.path.join(sfm_dir, scene, dense_name, comp, 'points_sift.bin'), data_root)

            for cam_bin in sorted(os.listdir(cam_dir)):
                if not cam_bin.endswith('.jpg.bin'):
                    continue
                img_name = cam_bin[:-4]  # strip .bin -> .jpg
                img_stem = img_name[:-4] if img_name.endswith('.jpg') else img_name  # strip .jpg

                gt_img_abs = os.path.join(img_dir_v1, img_name)
                if not os.path.isfile(gt_img_abs):
                    continue

                depth_bin_abs = os.path.join(depth_dir_bin, img_stem + '.bin')
                if not os.path.isfile(depth_bin_abs):
                    continue

                cam_rel     = os.path.relpath(os.path.join(cam_dir, cam_bin), data_root)
                gt_img_rel  = os.path.relpath(gt_img_abs, data_root)
                gt_depth_rel = os.path.relpath(depth_bin_abs, data_root)

                yield (xyz_rel, rgb_rel, sift_rel, cam_rel, gt_img_rel, gt_depth_rel)


def main():
    args = parse_args()
    data_root = os.path.dirname(os.path.abspath(args.sfm_dir))

    # Load scene list
    if args.scene_list:
        with open(args.scene_list) as f:
            scenes = [l.strip() for l in f if l.strip()]
    else:
        scenes = sorted(os.listdir(args.sfm_dir))

    # Filter to scenes that exist in both sfm and md_v1
    scenes = [s for s in scenes
              if os.path.isdir(os.path.join(args.sfm_dir, s)) and
                 os.path.isdir(os.path.join(args.md_v1, s))]
    print(f'Scenes to process: {len(scenes)}')

    # Step 1: Convert .h5 -> .bin depths
    if not args.skip_depth_convert:
        print('\n=== Converting .h5 depths to .bin ===')
        total_converted = 0
        total_skipped = 0
        for si, scene in enumerate(scenes):
            c, s = convert_scene_depths(scene, args.md_v1, args.out_depth)
            total_converted += c
            total_skipped += s
            print(f'\r  [{si+1}/{len(scenes)}] scene={scene} converted={total_converted} skipped={total_skipped}    ', end='', flush=True)
        print(f'\nDepth conversion done. converted={total_converted} skipped={total_skipped}')
    else:
        print('Skipping depth conversion.')

    # Step 2: Build annotation rows
    print('\n=== Building annotations ===')
    all_rows = []
    for si, scene in enumerate(scenes):
        for row in iter_scene_annotations(
                scene, args.sfm_dir, args.kornia_dir,
                args.md_v1, args.out_depth, data_root):
            all_rows.append(row)
        print(f'\r  [{si+1}/{len(scenes)}] scene={scene} rows={len(all_rows)}    ', end='', flush=True)
    print()

    print(f'Total annotation rows: {len(all_rows)}')

    # Step 3: Shuffle and split
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(all_rows))
    all_rows = [all_rows[i] for i in idx]

    n_val  = int(len(all_rows) * args.val_frac)
    n_test = int(len(all_rows) * args.test_frac)
    n_train = len(all_rows) - n_val - n_test

    splits = {
        'train': all_rows[:n_train],
        'val':   all_rows[n_train:n_train+n_val],
        'test':  all_rows[n_train+n_val:],
    }

    os.makedirs(args.out_anns, exist_ok=True)
    for split, rows in splits.items():
        out_path = os.path.join(args.out_anns, split + '.txt')
        with open(out_path, 'w') as f:
            for row in rows:
                f.write(' '.join(row) + '\n')
        print(f'  {split}: {len(rows)} rows -> {out_path}')

    print('Done.')


if __name__ == '__main__':
    main()
