# infer_coarsenet.py
# Run CoarseNet inference on a few samples and save side-by-side comparison images.
# Columns: [proj_depth_vis | gt_rgb | coarsenet_pred]

import os
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
from PIL import Image
import utils as ut
import load_data_tflo as ld
from models import VisibNet, CoarseNet

parser = ut.MyParser(description='CoarseNet inference visualization')
parser.add_argument("--weights", type=str, required=True)
parser.add_argument("--vnet_model", type=str, default=None)
parser.add_argument("--input_attr", type=str, default='depth_sift',
                    choices=['depth','depth_sift','depth_rgb','depth_sift_rgb'])
parser.add_argument("--val_anns", type=str, default='data/anns/full_kornia_v2/val.txt')
parser.add_argument("--num_samples", type=int, default=8)
parser.add_argument("--out_dir", type=str, default='viz/coarsenet')
parser.add_argument("--crop_size", type=int, default=256)
parser.add_argument("--scale_size",
                    type=lambda s: [int(i) for i in s.split(',')], default=[296,394,512])
parser.add_argument("--pct_3D_points",
                    type=lambda s: [float(i) for i in s.split(',')][:2], default=[100.,100.])
parser.add_argument("--bn", type=str, default='train', choices=['train','test'],
                    help="BN mode: 'test' needs calibrated weights, 'train' uses batch stats (needs batch_size>=8)")
parser.add_argument("--batch_size", type=int, default=8,
                    help="Batch size for inference (larger = more stable BN stats when bn=train)")
prm = parser.parse_args()

if prm.vnet_model is None:
    prm.vnet_model = 'wts/pretrained/{}/visibnet.model.npz'.format(prm.input_attr)

os.makedirs(prm.out_dir, exist_ok=True)
print('Weights:    ', prm.weights)
print('VisibNet:   ', prm.vnet_model)
print('out_dir:    ', prm.out_dir)
print('bn:         ', prm.bn)
print('batch_size: ', prm.batch_size)
print()

B = prm.batch_size
C_SZ = prm.crop_size

#########################################################################
# Build graph with batch_size=B

camera_fps   = [tf.placeholder(tf.string) for _ in range(B)]
pts_xyz_fps  = [tf.placeholder(tf.string) for _ in range(B)]
pts_rgb_fps  = [tf.placeholder(tf.string) for _ in range(B)]
pts_sift_fps = [tf.placeholder(tf.string) for _ in range(B)]
def load_gt_cam_crop(cam_path, img_path, crsz, scsz):
    """Load gt image cropped to match the camera-based center crop used by load_proj_bch."""
    import math
    cam = np.fromfile(cam_path, dtype=np.float32)
    cam_h, cam_w = cam[21], cam[22]   # cam[21]=h, cam[22]=w (matches load_camera)
    sc = scsz[0] / min(cam_h, cam_w)
    new_h = math.ceil(sc * cam_h)
    new_w = math.ceil(sc * cam_w)
    cry = (new_h - crsz) // 2
    crx = (new_w - crsz) // 2
    img = Image.open(img_path).convert('RGB')
    img = img.resize((new_w, new_h), Image.BILINEAR)
    img = np.array(img, dtype=np.float32)
    img = img[cry:cry+crsz, crx:crx+crsz, :]
    return img

def getfeed(rows):
    fd = {}
    gt_batch = []
    for i in range(B):
        row = rows[i]
        fd[camera_fps[i]]   = 'data/'+row[3]
        fd[pts_xyz_fps[i]]  = 'data/'+row[0]
        fd[pts_sift_fps[i]] = 'data/'+row[2]
        fd[pts_rgb_fps[i]]  = 'data/'+row[1]
        gt = load_gt_cam_crop('data/'+row[3], 'data/'+row[4], C_SZ, prm.scale_size)
        gt_batch.append(gt[np.newaxis])
    fd[gt_rgb_ph] = np.concatenate(gt_batch, axis=0)
    return fd

proj_depth_t, proj_sift_t, proj_rgb_t = ld.load_proj_bch(
    camera_fps, pts_xyz_fps, pts_sift_fps, pts_rgb_fps,
    C_SZ, prm.scale_size, isval=True)

# gt_rgb placeholder: fed as pre-cropped numpy array aligned with camera-based crop
gt_rgb_ph = tf.placeholder(tf.float32, shape=[B, C_SZ, C_SZ, 3])

pd_b = []; ps_b = []; pr_b = []
for i in range(B):
    is_val = tf.to_float(tf.greater(proj_depth_t[i], 0.))
    pd_b.append(tf.reshape(proj_depth_t[i]*is_val, [1,C_SZ,C_SZ,1]))
    ps_b.append(tf.reshape(proj_sift_t[i]*is_val,  [1,C_SZ,C_SZ,128]))
    pr_b.append(tf.reshape(proj_rgb_t[i]*is_val,   [1,C_SZ,C_SZ,3]))

proj_depth = tf.concat(pd_b, axis=0)  # [B,256,256,1]
proj_sift  = tf.concat(ps_b, axis=0)  # [B,256,256,128]
proj_rgb   = tf.concat(pr_b, axis=0)  # [B,256,256,3]

# VisibNet
if prm.input_attr=='depth':
    vinp = proj_depth
elif prm.input_attr=='depth_sift':
    vinp = tf.concat((proj_depth, proj_sift/127.5-1.), axis=3)
elif prm.input_attr=='depth_rgb':
    vinp = tf.concat((proj_depth, proj_rgb/127.5-1.), axis=3)
elif prm.input_attr=='depth_sift_rgb':
    vinp = tf.concat((proj_depth, proj_rgb/127.5-1., proj_sift/127.5-1.), axis=3)
V = VisibNet(vinp, bn='test', outp_act=True)
vpred = tf.cast(tf.greater(V.pred, 0.5), tf.float32)

# CoarseNet input
if prm.input_attr=='depth':
    cinp = proj_depth*vpred
elif prm.input_attr=='depth_sift':
    cinp = tf.concat((proj_depth*vpred, proj_sift*vpred/127.5-1.), axis=3)
elif prm.input_attr=='depth_rgb':
    cinp = tf.concat((proj_depth*vpred, proj_rgb*vpred/127.5-1.), axis=3)
elif prm.input_attr=='depth_sift_rgb':
    cinp = tf.concat((proj_depth*vpred, proj_sift*vpred/127.5-1., proj_rgb*vpred/127.5-1.), axis=3)

C = CoarseNet(cinp, bn=prm.bn, outp_act=False)
cpred = tf.clip_by_value((C.pred+1.)*127.5, 0., 255.)

#########################################################################
# Session

try: init_all_vars = tf.global_variables_initializer()
except: init_all_vars = tf.initialize_all_variables()
sess = tf.Session()
sess.run(init_all_vars)

ut.mprint("Loading VisibNet from " + prm.vnet_model)
V.load(sess, prm.vnet_model)
ut.mprint("Loading CoarseNet from " + prm.weights)
C.load(sess, prm.weights)
sess.run(V.unset_ifdo)
sess.run(C.unset_ifdo)
ut.mprint("Done!")

#########################################################################
# Inference — process in batches of B, save individual samples

anns = ut.load_annotations(prm.val_anns)
saved = 0
idx = 0
while saved < prm.num_samples:
    rows = [anns[(idx+i) % len(anns)] for i in range(B)]
    idx += B
    fd = getfeed(rows)
    preds, depths = sess.run([cpred, proj_depth], feed_dict=fd)
    gts = fd[gt_rgb_ph]

    for j in range(B):
        if saved >= prm.num_samples:
            break
        pred_img = preds[j].astype(np.uint8)
        gt_img   = gts[j].astype(np.uint8)

        d = depths[j,:,:,0]
        dmax = d.max()
        d_vis = ((d/dmax*255) if dmax>0 else np.zeros_like(d)).astype(np.uint8)
        d_vis = np.stack([d_vis]*3, axis=-1)

        montage = np.concatenate([d_vis, gt_img, pred_img], axis=1)
        out_path = os.path.join(prm.out_dir, 'sample_{:03d}.png'.format(saved))
        Image.fromarray(montage).save(out_path)
        print('Saved {}'.format(out_path))
        saved += 1

print('Done.')
