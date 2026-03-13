"""Visualize GT/projection alignment for a few samples."""
import os
import numpy as np
from PIL import Image, ImageDraw
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import utils as ut
import load_data_tflo as ld

VAL_ANNS = 'data/anns/full_kornia_v2/train.txt'
OUT_DIR  = 'viz/alignment_check'
N        = 4
C_SZ     = 256
S_SZ     = [296, 394, 512]

os.makedirs(OUT_DIR, exist_ok=True)

anns = ut.load_annotations(VAL_ANNS)

B = N
camera_fps   = [tf.placeholder(tf.string) for _ in range(B)]
pts_xyz_fps  = [tf.placeholder(tf.string) for _ in range(B)]
pts_rgb_fps  = [tf.placeholder(tf.string) for _ in range(B)]
pts_sift_fps = [tf.placeholder(tf.string) for _ in range(B)]

proj_depth_t, proj_sift_t, proj_rgb_t = ld.load_proj_bch(
    camera_fps, pts_xyz_fps, pts_sift_fps, pts_rgb_fps,
    C_SZ, S_SZ, isval=True)

import math
def load_gt(cam_path, img_path):
    cam = np.fromfile(cam_path, dtype=np.float32)
    cam_h, cam_w = cam[21], cam[22]
    sc = S_SZ[0] / min(cam_h, cam_w)
    new_h = math.ceil(sc * cam_h)
    new_w = math.ceil(sc * cam_w)
    cry = (new_h - C_SZ) // 2
    crx = (new_w - C_SZ) // 2
    img = Image.open(img_path).convert('RGB')
    img = img.resize((new_w, new_h), Image.BILINEAR)
    img = np.array(img)[cry:cry+C_SZ, crx:crx+C_SZ, :]
    return img

sess = tf.Session()

rows = [anns[i] for i in range(B)]
fd = {}
gts = []
for i in range(B):
    row = rows[i]
    fd[camera_fps[i]]   = 'data/' + row[3]
    fd[pts_xyz_fps[i]]  = 'data/' + row[0]
    fd[pts_sift_fps[i]] = 'data/' + row[2]
    fd[pts_rgb_fps[i]]  = 'data/' + row[1]
    gts.append(load_gt('data/' + row[3], 'data/' + row[4]))

depths, sifts, rgbs = sess.run(
    [proj_depth_t, proj_sift_t, proj_rgb_t], feed_dict=fd)

for i in range(B):
    gt   = gts[i].astype(np.uint8)
    pdep = depths[i][:,:,0]
    prgb = rgbs[i].astype(np.uint8)
    psift_mask = (np.any(sifts[i] != 0, axis=-1).astype(np.uint8) * 255)

    # depth vis
    dmax = pdep.max()
    dep_vis = ((pdep / dmax * 255) if dmax > 0 else np.zeros_like(pdep)).astype(np.uint8)
    dep_vis = np.stack([dep_vis]*3, axis=-1)

    # sift mask vis
    sift_vis = np.stack([psift_mask]*3, axis=-1)

    # overlay: proj_rgb on gt_rgb (proj_rgb nonzero pixels)
    overlay = gt.copy()
    mask = np.any(prgb > 0, axis=-1)
    overlay[mask] = prgb[mask]
    # draw border to separate overlay from gt
    overlay_bordered = np.zeros((C_SZ, C_SZ, 3), dtype=np.uint8)
    overlay_bordered[:] = overlay

    # row 1: gt | proj_depth | proj_rgb
    row1 = np.concatenate([gt, dep_vis, prgb], axis=1)
    # row 2: sift_mask | overlay(proj_rgb on gt) | blank
    blank = np.zeros_like(gt)
    row2 = np.concatenate([sift_vis, overlay_bordered, blank], axis=1)

    montage = np.concatenate([row1, row2], axis=0)
    out = os.path.join(OUT_DIR, f'sample_{i:02d}.png')
    Image.fromarray(montage).save(out)
    print(f'Saved {out}')

print('Done.')