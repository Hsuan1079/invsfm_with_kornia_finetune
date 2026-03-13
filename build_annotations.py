# build_annotations.py
#
# Builds image-level annotation files (6-column format) from the existing
# megadepth_sfm / nyu_sfm binary data, filtered to only rows where the
# ground-truth image AND depth file both exist in megadepth_5k / nyu_5k.
#
# Output format (same as data/anns/demo_5k/train.txt):
#   pts_xyz  pts_rgb  pts_sift  camera  gt_image  gt_depth
#
# Usage (run from /work/u313553047/invsfm/):
#   # Original COLMAP SIFT (to reproduce demo_5k-style full annotation)
#   python build_annotations.py \
#       --data_dir data \
#       --md_scene_list data/anns/megadepth/train.txt \
#       --nyu_scene_list data/anns/nyu/train.txt \
#       --out data/anns/full/train.txt
#
#   # Kornia SIFT (point sift column at kornia descriptors)
#   python build_annotations.py \
#       --data_dir data \
#       --md_scene_list data/anns/megadepth/train.txt \
#       --nyu_scene_list data/anns/nyu/train.txt \
#       --out data/anns/full_kornia/train.txt \
#       --kornia_sift_dir data/megadepth_sfm_kornia
#
# Run once per split (train / val / test).

import argparse
import os
import sys

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data_dir', default='data',
                   help='invsfm data root (default: data)')
    p.add_argument('--md_scene_list', default=None,
                   help='Path to megadepth scene-id list (one scene per line)')
    p.add_argument('--nyu_scene_list', default=None,
                   help='Path to nyu scene-id list (one scene per line)')
    p.add_argument('--out', required=True,
                   help='Output annotation .txt path')
    p.add_argument('--kornia_sift_dir', default=None,
                   help='If set, replace MegaDepth sift column with Kornia descriptors '
                        'from this dir (e.g. data/megadepth_sfm_kornia).')
    p.add_argument('--nyu_kornia_sift_dir', default=None,
                   help='If set, replace NYU sift column with Kornia descriptors '
                        'from this dir (e.g. data/nyu_sfm_kornia).')
    return p.parse_args()


def read_scene_list(path):
    if path is None:
        return []
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]


def iter_megadepth(data_dir, scene, kornia_sift_dir):
    """
    Yield annotation tuples for one MegaDepth scene.
    Layout:
      sfm:    megadepth_sfm/<scene>/dense<d>/<comp>/
      images: megadepth_5k/<scene>/dense<d>/images/<img>.jpg
      depths: megadepth_5k/<scene>/dense<d>/depths/<img>.jpg.bin
    """
    sfm_scene = os.path.join(data_dir, 'megadepth_sfm', scene)
    img_scene = os.path.join(data_dir, 'megadepth_5k', scene)

    # dense<d> sub-folders
    for dense_name in sorted(os.listdir(sfm_scene)):
        dense_dir = os.path.join(sfm_scene, dense_name)
        if not os.path.isdir(dense_dir):
            continue

        img_dir   = os.path.join(img_scene, dense_name, 'images')
        depth_dir = os.path.join(img_scene, dense_name, 'depths')

        # component sub-folders (0, 1, ...)
        for comp in sorted(os.listdir(dense_dir)):
            comp_dir = os.path.join(dense_dir, comp)
            if not os.path.isdir(comp_dir):
                continue

            xyz_rel  = os.path.join('megadepth_sfm', scene, dense_name, comp, 'points_xyz.bin')
            rgb_rel  = os.path.join('megadepth_sfm', scene, dense_name, comp, 'points_rgb.bin')
            orig_sift= os.path.join('megadepth_sfm', scene, dense_name, comp, 'points_sift.bin')
            cam_dir  = os.path.join(comp_dir, 'cameras')

            if not os.path.isfile(os.path.join(data_dir, xyz_rel)):
                continue

            # Kornia sift override
            if kornia_sift_dir:
                sift_rel = os.path.join(
                    os.path.relpath(kornia_sift_dir, data_dir),
                    scene, dense_name, comp, 'points_sift.bin')
                if not os.path.isfile(os.path.join(data_dir, sift_rel)):
                    sift_rel = orig_sift   # fallback
            else:
                sift_rel = orig_sift

            if not os.path.isdir(cam_dir):
                continue

            for cam_bin in sorted(os.listdir(cam_dir)):
                if not cam_bin.endswith('.jpg.bin'):
                    continue
                img_name = cam_bin[:-4]   # strip .bin -> .jpg

                gt_img   = os.path.join('megadepth_5k', scene, dense_name, 'images', img_name)
                gt_depth = os.path.join('megadepth_5k', scene, dense_name, 'depths', img_name + '.bin')
                cam_rel  = os.path.join('megadepth_sfm', scene, dense_name, comp, 'cameras', cam_bin)

                if not os.path.isfile(os.path.join(data_dir, gt_img)):
                    continue
                if not os.path.isfile(os.path.join(data_dir, gt_depth)):
                    continue

                yield (xyz_rel, rgb_rel, sift_rel, cam_rel, gt_img, gt_depth)


def iter_nyu(data_dir, scene, kornia_sift_dir):
    """
    Yield annotation tuples for one NYU scene.
    Layout:
      sfm:    nyu_sfm/<scene>/<comp>/
      images: nyu_5k/<scene>/images/<img>.jpg   (ppm -> jpg)
      depths: nyu_5k/<scene>/depths/<img>.jpg.bin
    """
    sfm_scene = os.path.join(data_dir, 'nyu_sfm', scene)
    img_dir   = os.path.join(data_dir, 'nyu_5k', scene, 'images')
    depth_dir = os.path.join(data_dir, 'nyu_5k', scene, 'depths')

    if not os.path.isdir(sfm_scene):
        return

    for comp in sorted(os.listdir(sfm_scene)):
        comp_dir = os.path.join(sfm_scene, comp)
        if not os.path.isdir(comp_dir):
            continue

        xyz_rel   = os.path.join('nyu_sfm', scene, comp, 'points_xyz.bin')
        rgb_rel   = os.path.join('nyu_sfm', scene, comp, 'points_rgb.bin')
        orig_sift = os.path.join('nyu_sfm', scene, comp, 'points_sift.bin')
        cam_dir   = os.path.join(comp_dir, 'cameras')

        if not os.path.isfile(os.path.join(data_dir, xyz_rel)):
            continue

        if kornia_sift_dir:
            sift_rel = os.path.join(
                os.path.relpath(kornia_sift_dir, data_dir),
                scene, comp, 'points_sift.bin')
            if not os.path.isfile(os.path.join(data_dir, sift_rel)):
                sift_rel = orig_sift
        else:
            sift_rel = orig_sift

        if not os.path.isdir(cam_dir):
            continue

        for cam_bin in sorted(os.listdir(cam_dir)):
            if not cam_bin.endswith('.ppm.bin'):
                continue
            # camera file: r-<ts>-<id>.ppm.bin
            # image file:  nyu_5k/<scene>/images/r-<ts>-<id>.jpg
            # depth file:  nyu_5k/<scene>/depths/r-<ts>-<id>.jpg.bin
            base = cam_bin[:-8]   # strip .ppm.bin -> r-<ts>-<id>
            img_name  = base + '.jpg'
            gt_img    = os.path.join('nyu_5k', scene, 'images', img_name)
            gt_depth  = os.path.join('nyu_5k', scene, 'depths', img_name + '.bin')
            cam_rel   = os.path.join('nyu_sfm', scene, comp, 'cameras', cam_bin)

            if not os.path.isfile(os.path.join(data_dir, gt_img)):
                continue
            if not os.path.isfile(os.path.join(data_dir, gt_depth)):
                continue

            yield (xyz_rel, rgb_rel, sift_rel, cam_rel, gt_img, gt_depth)


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    md_scenes  = read_scene_list(args.md_scene_list)
    nyu_scenes = read_scene_list(args.nyu_scene_list)
    total_scenes = len(md_scenes) + len(nyu_scenes)
    print(f'MegaDepth scenes: {len(md_scenes)}  NYU scenes: {len(nyu_scenes)}')

    count = 0
    with open(args.out, 'w') as f:
        for si, scene in enumerate(md_scenes):
            for row in iter_megadepth(args.data_dir, scene, args.kornia_sift_dir):
                f.write(' '.join(row) + '\n')
                count += 1
            if (si+1) % 20 == 0:
                print(f'  MD [{si+1}/{len(md_scenes)}]  lines so far: {count}')
                sys.stdout.flush()

        nyu_kornia = args.nyu_kornia_sift_dir if args.nyu_kornia_sift_dir else args.kornia_sift_dir
        for si, scene in enumerate(nyu_scenes):
            for row in iter_nyu(args.data_dir, scene, nyu_kornia):
                f.write(' '.join(row) + '\n')
                count += 1
            if (si+1) % 50 == 0:
                print(f'  NYU [{si+1}/{len(nyu_scenes)}]  lines so far: {count}')
                sys.stdout.flush()

    print(f'Done. Wrote {count} lines -> {args.out}')


if __name__ == '__main__':
    main()
