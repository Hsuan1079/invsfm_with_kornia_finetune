# eval_coarsenet.py
# Evaluate CoarseNet val loss on Kornia SIFT annotations.
# Uses the same double-buffer mechanism as train_coarse_kornia.py to ensure
# gt_rgb and proj_* are cropped from the same location.
#
# Usage:
#   python eval_coarsenet.py --weights <path> [--input_attr depth_sift] [--val_anns ...] [--val_iter 256]

import os
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import utils as ut
import load_data_tflo as ld
from models import VisibNet, CoarseNet, VGG16

parser = ut.MyParser(description='Evaluate CoarseNet val loss')
parser.add_argument("--weights", type=str, required=True,
                    help="Path to CoarseNet weights (.cmodel.npz or .model.npz)")
parser.add_argument("--vnet_model", type=str, default=None,
                    help="Path to VisibNet weights (default: wts/pretrained/{input_attr}/visibnet.model.npz)")
parser.add_argument("--vgg16_model", type=str, default='wts/vgg16.model.npz')
parser.add_argument("--input_attr", type=str, default='depth_sift',
                    choices=['depth','depth_sift','depth_rgb','depth_sift_rgb'])
parser.add_argument("--val_anns", type=str, default='data/anns/full_kornia/val.txt')
parser.add_argument("--val_iter", type=int, default=256)
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--crop_size", type=int, default=256)
parser.add_argument("--scale_size",
                    type=lambda s: [int(i) for i in s.split(',')], default=[296,394,512])
parser.add_argument("--pct_3D_points",
                    type=lambda s: [float(i) for i in s.split(',')][:2], default=[5.,100.])
parser.add_argument("--per_loss_wt", type=float, default=1.)
parser.add_argument("--pix_loss_wt", type=float, default=1.)
prm = parser.parse_args()

if prm.vnet_model is None:
    prm.vnet_model = 'wts/pretrained/{}/visibnet.model.npz'.format(prm.input_attr)

print('Weights:   ', prm.weights)
print('VisibNet:  ', prm.vnet_model)
print('val_anns:  ', prm.val_anns)
print('val_iter:  ', prm.val_iter)
print()

#########################################################################
# Data placeholders (same as train_coarse_kornia.py)

camera_fps   = [tf.placeholder(tf.string) for i in range(prm.batch_size)]
pts_xyz_fps  = [tf.placeholder(tf.string) for i in range(prm.batch_size)]
pts_rgb_fps  = [tf.placeholder(tf.string) for i in range(prm.batch_size)]
pts_sift_fps = [tf.placeholder(tf.string) for i in range(prm.batch_size)]
gt_rgb_fps   = [tf.placeholder(tf.string) for i in range(prm.batch_size)]

getfeed = lambda fps: \
          dict([(ph,'data/'+fps[i,3]) for i,ph in enumerate(camera_fps)]+\
               [(ph,'data/'+fps[i,0]) for i,ph in enumerate(pts_xyz_fps)]+\
               [(ph,'data/'+fps[i,2]) for i,ph in enumerate(pts_sift_fps)]+\
               [(ph,'data/'+fps[i,1]) for i,ph in enumerate(pts_rgb_fps)]+\
               [(ph,'data/'+fps[i,4]) for i,ph in enumerate(gt_rgb_fps)])

gt_rgb = ld.load_img_bch(gt_rgb_fps, prm.crop_size, prm.scale_size, isval=False, binary=False)
proj_depth, proj_sift, proj_rgb = ld.load_proj_bch(
    camera_fps, pts_xyz_fps, pts_sift_fps, pts_rgb_fps,
    prm.crop_size, prm.scale_size, isval=False)

pd_b=[]; ps_b=[]; pr_b=[]
keep_prob = tf.random_uniform([prm.batch_size],
                              minval=prm.pct_3D_points[0]/100.,
                              maxval=prm.pct_3D_points[1]/100.,
                              dtype=tf.float32)

for i in range(prm.batch_size):
    is_val = tf.to_float(tf.greater(proj_depth[i], 0.))
    pd = proj_depth[i]*is_val
    ps = proj_sift[i]*is_val
    pr = proj_rgb[i]*is_val
    pd = tf.nn.dropout(pd, keep_prob[i], noise_shape=[prm.crop_size,prm.crop_size,1])*keep_prob[i]
    ps = tf.nn.dropout(ps, keep_prob[i], noise_shape=[prm.crop_size,prm.crop_size,1])*keep_prob[i]
    pr = tf.nn.dropout(pr, keep_prob[i], noise_shape=[prm.crop_size,prm.crop_size,1])*keep_prob[i]
    pd_b.append(tf.reshape(pd,[1,prm.crop_size,prm.crop_size,1]))
    ps_b.append(tf.reshape(ps,[1,prm.crop_size,prm.crop_size,128]))
    pr_b.append(tf.reshape(pr,[1,prm.crop_size,prm.crop_size,3]))

proj_depth = tf.concat(pd_b, axis=0)
proj_sift  = tf.concat(ps_b, axis=0)
proj_rgb   = tf.concat(pr_b, axis=0)

#########################################################################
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

# Double buffer (same as train_coarse_kornia.py val loop)
if prm.input_attr=='depth':
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,1]
elif prm.input_attr=='depth_sift':
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,129]
elif prm.input_attr=='depth_rgb':
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,4]
elif prm.input_attr=='depth_sift_rgb':
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,132]

cgt_sz = [prm.batch_size,prm.crop_size,prm.crop_size,3]
cinp_buf = tf.Variable(tf.zeros(cinp_sz, dtype=tf.float32))
cgt_buf  = tf.Variable(tf.zeros(cgt_sz,  dtype=tf.float32))
fetchOp  = [cinp_buf.assign(cinp).op, cgt_buf.assign(gt_rgb).op]

C = CoarseNet(cinp_buf, bn='train', outp_act=False)
cpred = (C.pred+1.)*127.5

pinp = tf.concat((cgt_buf, cpred), axis=0)
P = VGG16(pinp, stop_layer='conv3_3')
ppred = P.pred

cpixloss = tf.reduce_mean(tf.abs(cgt_buf - cpred))
cperloss = (tf.reduce_mean(tf.squared_difference(ppred['conv1_1'][:prm.batch_size], ppred['conv1_1'][prm.batch_size:])) +
            tf.reduce_mean(tf.squared_difference(ppred['conv2_2'][:prm.batch_size], ppred['conv2_2'][prm.batch_size:])) +
            tf.reduce_mean(tf.squared_difference(ppred['conv3_3'][:prm.batch_size], ppred['conv3_3'][prm.batch_size:]))) / 3
closs = prm.pix_loss_wt*cpixloss + prm.per_loss_wt*cperloss

#########################################################################
# Session

try: init_all_vars = tf.global_variables_initializer()
except: init_all_vars = tf.initialize_all_variables()
sess = tf.Session()
sess.run(init_all_vars)

ut.mprint("Loading VGG16 from " + prm.vgg16_model)
P.load(sess, prm.vgg16_model)
ut.mprint("Loading VisibNet from " + prm.vnet_model)
V.load(sess, prm.vnet_model)
ut.mprint("Loading CoarseNet from " + prm.weights)
C.load(sess, prm.weights)
sess.run(V.unset_ifdo)
sess.run(C.unset_ifdo)
ut.mprint("Done! Starting evaluation...")

vbchr = ut.batcher(prm.val_anns, prm.batch_size, 0)
losses = []
pix_losses = []
per_losses = []
for i in range(prm.val_iter):
    try:
        fps = vbchr.get_batch()
        fd = getfeed(fps)
        sess.run(fetchOp, feed_dict=fd)
        total, pix, per, pred_vals, gt_vals = sess.run([closs, cpixloss, cperloss, cpred, cgt_buf])
        losses.append(total)
        pix_losses.append(pix)
        per_losses.append(per)
        if i == 0:
            print('DEBUG batch 0:')
            print('  cpred min={:.2f} max={:.2f} mean={:.2f}'.format(pred_vals.min(), pred_vals.max(), pred_vals.mean()))
            print('  cgt   min={:.2f} max={:.2f} mean={:.2f}'.format(gt_vals.min(), gt_vals.max(), gt_vals.mean()))
            print('  pix={:.4f} per={:.4f} total={:.4f}'.format(pix, per, total))
        if (i+1) % 32 == 0:
            print('[{}/{}] total={:.4f} pix={:.4f} per={:.4f}'.format(
                i+1, prm.val_iter, np.mean(losses), np.mean(pix_losses), np.mean(per_losses)))
    except Exception as e:
        print('Skipped batch {}: {}'.format(i, e))

print()
print('val loss ({} batches): total={:.6f} pix={:.6f} per={:.6f}'.format(
    len(losses), np.mean(losses), np.mean(pix_losses), np.mean(per_losses)))
