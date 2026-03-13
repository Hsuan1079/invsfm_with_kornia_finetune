# calibrate_bn_kornia.py
# Run forward passes with bn='train' to update BN running stats for Kornia SIFT input,
# without updating conv weights. Then save calibrated weights.

import os
import sys
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import utils as ut
import load_data_tflo as ld
from models import VisibNet, CoarseNet

parser = ut.MyParser(description='BN Calibration for Kornia SIFT')
parser.add_argument("--weights", type=str, required=True, help="CoarseNet weights to calibrate")
parser.add_argument("--out_weights", type=str, required=True, help="Output calibrated weights path")
parser.add_argument("--vnet_model", type=str, default=None)
parser.add_argument("--input_attr", type=str, default='depth_sift',
                    choices=['depth','depth_sift','depth_rgb','depth_sift_rgb'])
parser.add_argument("--trn_anns", type=str, default='data/anns/full_v1_kornia/train.txt')
parser.add_argument("--n_batches", type=int, default=500, help="Number of batches for calibration")
parser.add_argument("--batch_size", type=int, default=4)
parser.add_argument("--crop_size", type=int, default=256)
parser.add_argument("--scale_size", type=lambda s: [int(i) for i in s.split(',')], default=[296,394,512])
parser.add_argument("--pct_3D_points", type=lambda s: [float(i) for i in s.split(',')][:2], default=[5.,100.])
prm = parser.parse_args()

if prm.vnet_model is None:
    prm.vnet_model = 'wts/pretrained/{}/visibnet.model.npz'.format(prm.input_attr)

print('Weights:     ', prm.weights)
print('Out weights: ', prm.out_weights)
print('n_batches:   ', prm.n_batches)

#########################################################################
# Build graph

camera_fps   = [tf.placeholder(tf.string) for _ in range(prm.batch_size)]
pts_xyz_fps  = [tf.placeholder(tf.string) for _ in range(prm.batch_size)]
pts_rgb_fps  = [tf.placeholder(tf.string) for _ in range(prm.batch_size)]
pts_sift_fps = [tf.placeholder(tf.string) for _ in range(prm.batch_size)]
gt_rgb_fps   = [tf.placeholder(tf.string) for _ in range(prm.batch_size)]

getfeed = lambda fps: \
    dict([(ph,'data/'+fps[i,3]) for i,ph in enumerate(camera_fps)] +
         [(ph,'data/'+fps[i,0]) for i,ph in enumerate(pts_xyz_fps)] +
         [(ph,'data/'+fps[i,2]) for i,ph in enumerate(pts_sift_fps)] +
         [(ph,'data/'+fps[i,1]) for i,ph in enumerate(pts_rgb_fps)] +
         [(ph,'data/'+fps[i,4]) for i,ph in enumerate(gt_rgb_fps)])

proj_depth_t, proj_sift_t, proj_rgb_t = ld.load_proj_bch(
    camera_fps, pts_xyz_fps, pts_sift_fps, pts_rgb_fps,
    prm.crop_size, prm.scale_size, isval=False)

keep_prob = tf.random_uniform([prm.batch_size], minval=prm.pct_3D_points[0]/100.,
                              maxval=prm.pct_3D_points[1]/100., dtype=tf.float32)
pd_b=[]; ps_b=[]; pr_b=[]
for i in range(prm.batch_size):
    is_val = tf.to_float(tf.greater(proj_depth_t[i], 0.))
    pd = tf.nn.dropout(proj_depth_t[i]*is_val, keep_prob[i], noise_shape=[prm.crop_size,prm.crop_size,1])*keep_prob[i]
    ps = tf.nn.dropout(proj_sift_t[i]*is_val,  keep_prob[i], noise_shape=[prm.crop_size,prm.crop_size,1])*keep_prob[i]
    pr = tf.nn.dropout(proj_rgb_t[i]*is_val,   keep_prob[i], noise_shape=[prm.crop_size,prm.crop_size,1])*keep_prob[i]
    pd_b.append(tf.reshape(pd,[1,prm.crop_size,prm.crop_size,1]))
    ps_b.append(tf.reshape(ps,[1,prm.crop_size,prm.crop_size,128]))
    pr_b.append(tf.reshape(pr,[1,prm.crop_size,prm.crop_size,3]))
proj_depth = tf.concat(pd_b, axis=0)
proj_sift  = tf.concat(ps_b, axis=0)
proj_rgb   = tf.concat(pr_b, axis=0)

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

if prm.input_attr=='depth':
    cinp = proj_depth*vpred
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,1]
elif prm.input_attr=='depth_sift':
    cinp = tf.concat((proj_depth*vpred, proj_sift*vpred/127.5-1.), axis=3)
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,129]
elif prm.input_attr=='depth_rgb':
    cinp = tf.concat((proj_depth*vpred, proj_rgb*vpred/127.5-1.), axis=3)
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,4]
elif prm.input_attr=='depth_sift_rgb':
    cinp = tf.concat((proj_depth*vpred, proj_sift*vpred/127.5-1., proj_rgb*vpred/127.5-1.), axis=3)
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,132]

cinp_buf = tf.Variable(tf.zeros(cinp_sz, dtype=tf.float32))
fetchOp = cinp_buf.assign(cinp).op

# CoarseNet with bn='set': uses batch stats for normalization AND stores _mn/_vr
# so the running stats can be saved and later used with bn='test'
# Patch InvNet to init bn_outs before construction
import models as _models
_orig_invnet_init = _models.InvNet.__init__
def _patched_invnet_init(self, *args, **kwargs):
    self.bn_outs = {}
    _orig_invnet_init(self, *args, **kwargs)
_models.InvNet.__init__ = _patched_invnet_init

C = CoarseNet(cinp_buf, bn='set', outp_act=False)
# Accumulate batch stats (unbiased running average: sum then divide by n_batches)
bn_update_ops = []
for nm in C.bn_outs:
    if nm.endswith('_mn'):
        base = nm[:-3]
        bn_update_ops.append(C.weights[base+'_mn'].assign(
            C.weights[base+'_mn'] + C.bn_outs[base+'_mn']))
        bn_update_ops.append(C.weights[base+'_vr'].assign(
            C.weights[base+'_vr'] + C.bn_outs[base+'_vr']))
fwdOp = [C.pred] + bn_update_ops

#########################################################################
# Session

try: init_all_vars = tf.global_variables_initializer()
except: init_all_vars = tf.initialize_all_variables()
sess = tf.Session()
sess.run(init_all_vars)

ut.mprint("Loading VisibNet from " + prm.vnet_model)
V.load(sess, prm.vnet_model)
sess.run(V.unset_ifdo)
ut.mprint("Loading CoarseNet from " + prm.weights)
C.load(sess, prm.weights)
sess.run(C.unset_ifdo)  # no dropout during calibration
ut.mprint("Done!")

#########################################################################
# Calibration loop

ut.mprint("Loading annotations")
batcher = ut.batcher(prm.trn_anns, prm.batch_size, 0)
ut.mprint("Starting BN calibration ({} batches)...".format(prm.n_batches))

n_ok = 0
for i in range(prm.n_batches):
    try:
        fps = batcher.get_batch()
        fd = getfeed(fps)
        sess.run(fetchOp, feed_dict=fd)
        sess.run(fwdOp)
        n_ok += 1
    except:
        pass
    if (i+1) % 50 == 0:
        print('\r  [{}/{}]'.format(i+1, prm.n_batches), end='', flush=True)

print()
ut.mprint("Calibration done! ({} successful batches)".format(n_ok))

# Divide accumulated sums by n_ok to get true means
bn_div_ops = []
for nm in C.bn_outs:
    if nm.endswith('_mn'):
        base = nm[:-3]
        bn_div_ops.append(C.weights[base+'_mn'].assign(
            C.weights[base+'_mn'] / float(n_ok)))
        bn_div_ops.append(C.weights[base+'_vr'].assign(
            C.weights[base+'_vr'] / float(n_ok)))
sess.run(bn_div_ops)

#########################################################################
# Save calibrated weights

os.makedirs(os.path.dirname(prm.out_weights), exist_ok=True)
C.save(sess, prm.out_weights)
ut.mprint("Saved calibrated weights to " + prm.out_weights)