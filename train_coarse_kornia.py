# Copyright (c) Microsoft Corporation.
# Copyright (c) University of Florida Research Foundation, Inc.
# Licensed under the MIT License.
#
# train_coarse_kornia.py
# Training script for CoarseNet using Kornia SIFT descriptors (patch_size=32).
#
# Differences from train_coarse.py:
#   1. Weights are saved to wts/{input_attr}/coarsenet_kornia/ to keep them
#      separate from the original COLMAP-SIFT weights.
#   2. Descriptor normalisation: Kornia SIFT descriptors are stored as uint8
#      in [0, 255] after L2 normalisation in [0,1].  When fed to the network
#      they are re-normalised to [-1, 1] via  desc/127.5 - 1.0  (same formula
#      as the original, so no other code changes are needed).
#   3. The annotation files (--trn_anns / --val_anns) should point to lists
#      whose sift column (column index 2) references the Kornia .bin files
#      produced by compute_kornia_sift.py.

import os
import sys
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import ctrlc
import utils as ut
import load_data_tflo as ld
from models import VisibNet
from models import CoarseNet
from models import VGG16

#########################################################################

parser = ut.MyParser(description='Configure')
parser.add_argument("-log_file", default=False, action='store_true',
                    help="%(type)s: Print stdout and stderr to log and err files")
parser.add_argument("--input_attr", type=str, default='depth_sift_rgb',
                    choices=['depth','depth_sift','depth_rgb','depth_sift_rgb'],
                    help="%(type)s: Per-point attributes to include in input tensor (default: %(default)s)")
parser.add_argument("--trn_anns", type=str, default='data/anns/demo_5k/train_kornia.txt',
                    help="%(type)s: Path to annotation file for training samples (default: %(default)s)")
parser.add_argument("--val_anns", type=str, default='data/anns/demo_5k/val_kornia.txt',
                    help="%(type)s: Path to annotation file for validation samples (default: %(default)s)")
parser.add_argument("--vnet_model", type=str, default=None,
                    help="%(type)s: Path to pre-trained VisibNet model")
parser.add_argument("--vgg16_model", type=str, default='wts/vgg16.model.npz',
                    help="%(type)s: Path to pre-trained vgg16 model (default: %(default)s)")
parser.add_argument("--batch_size", type=int, default=4,
                    help="%(type)s: Number of images in batch (default: %(default)s)")
parser.add_argument("--crop_size", type=int, default=256,
                    help="%(type)s: Size to crop images to (default: %(default)s)")
parser.add_argument("--scale_size",
                    type=lambda s: [int(i) for i in s.split(',')], default=[296,394,512],
                    help="int,int,int: Sizes to randomly scale images to before cropping them (default: 296,394,512)")
parser.add_argument("--pct_3D_points",
                    type=lambda s: [float(i) for i in s.split(',')][:2], default=[5.,100.],
                    help="float,float: Min and max percent of 3D points to keep (default: 5.,100.)")
parser.add_argument("--per_loss_wt", type=float, default=1.,
                    help="%(type)s: Perceptual loss weight (default: %(default)s)")
parser.add_argument("--pix_loss_wt", type=float, default=1.,
                    help="%(type)s: Pixel loss weight (default: %(default)s)")
parser.add_argument("--max_iter", type=int, default=1e6,
                    help="%(type)s: Stop training after MAX_ITER iterations (default: %(default)s)")
parser.add_argument("--log_freq", type=int, default=25,
                    help="%(type)s: Log training stats every LOG_FREQ iterations (default: %(default)s)")
parser.add_argument("--chkpt_freq", type=int, default=1e4,
                    help="%(type)s: Save model state every CHKPT_FREQ iterations (default: %(default)s)")
parser.add_argument("--save_freq", type=int, default=5e4,
                    help="%(type)s: Permanently save model state every SAVE_FREQ iterations (default: %(default)s)")
parser.add_argument("--val_freq", type=int, default=5e3,
                    help="%(type)s: Run validation loop every VAL_FREQ iterations (default: %(default)s)")
parser.add_argument("--val_iter", type=int, default=128,
                    help="%(type)s: Number of validation samples per validation loop (default: %(default)s)")
parser.add_argument("--adam_eps", type=float, default=1e-8,
                    help="%(type)s: Epsilon parameter for adam optimizer (default: %(default)s)")
parser.add_argument("--adam_mom", type=float, default=.9,
                    help="%(type)s: Momentum parameter for adam optimizer (default: %(default)s)")
parser.add_argument("--adam_lr", type=float, default=1e-4,
                    help="%(type)s: Learning rate parameter for adam optimizer (default: %(default)s)")
parser.add_argument("--exp_suffix", type=str, default="", help="%(type)s: Suffix appended to exp_dir (default: empty)")
parser.add_argument("--pretrained_weights", type=str, default=None, help="%(type)s: Path to pretrained CoarseNet weights to fine-tune from (only used if no checkpoint exists)")
parser.add_argument("--last_layers", type=str, default=None, help="Comma-separated layer prefixes to train (e.g. 'dc7,dc8,dc9'). If None, train all layers.")
prm = parser.parse_args()

prm_str = 'Arguments:\n'+'\n'.join(['{} {}'.format(k.upper(),v) for k,v in vars(prm).items()])
print(prm_str+'\n')

#########################################################################

# Weights saved under a separate sub-dir to distinguish from COLMAP-SIFT run
exp_dir = 'wts/{}/coarsenet_kornia{}'.format(prm.input_attr, prm.exp_suffix)
os.system('mkdir -p {}'.format(exp_dir))

# Default VisibNet weights path (reuse pretrained from original SIFT run)
if prm.vnet_model is None:
    prm.vnet_model = 'wts/pretrained/{}/visibnet.model.npz'.format(prm.input_attr)

if prm.log_file:
    sys.stdout = open(exp_dir+'/train.log', 'a')
    sys.stderr = open(exp_dir+'/info.log', 'a')

# Check for saved weights & find iter
csave = ut.ckpter(exp_dir+'/iter_*.cmodel.npz')
osave = ut.ckpter(exp_dir+'/iter_*.opt.npz')
cpath = lambda itr: '%s/iter_%07d.cmodel.npz'%(exp_dir,itr)
opath = lambda itr: '%s/iter_%07d.opt.npz'%(exp_dir,itr)
niter = csave.iter

# Load annotations
ut.mprint("Loading annotations")
tbchr = ut.batcher(prm.trn_anns,prm.batch_size,niter)
vbchr = ut.batcher(prm.val_anns,prm.batch_size,niter)
ut.mprint("Done!")

#########################################################################

# Set up data fetch
# Annotation columns: 0=pts_xyz, 1=pts_rgb, 2=pts_sift(kornia), 3=camera, 4=gt_rgb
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

gt_rgb = ld.load_img_bch(gt_rgb_fps,prm.crop_size,prm.scale_size,isval=False,binary=False)
proj_depth,proj_sift,proj_rgb = ld.load_proj_bch(
    camera_fps,pts_xyz_fps,pts_sift_fps,pts_rgb_fps,
    prm.crop_size,prm.scale_size,isval=False)

pd_b=[]; ps_b=[]; pr_b=[]
keep_prob = tf.random_uniform([prm.batch_size],
                              minval=prm.pct_3D_points[0]/100.,
                              maxval=prm.pct_3D_points[1]/100.,
                              dtype=tf.float32,seed=niter)

for i in range(prm.batch_size):
    # Mask out invalid (depth == 0) pixels
    is_val = tf.to_float(tf.greater(proj_depth[i], 0.))
    pd = proj_depth[i]*is_val
    ps = proj_sift[i]*is_val
    pr = proj_rgb[i]*is_val

    # Random point dropout for data augmentation
    pd = tf.nn.dropout(pd,keep_prob[i],noise_shape=[prm.crop_size,prm.crop_size,1],seed=niter)*keep_prob[i]
    ps = tf.nn.dropout(ps,keep_prob[i],noise_shape=[prm.crop_size,prm.crop_size,1],seed=niter)*keep_prob[i]
    pr = tf.nn.dropout(pr,keep_prob[i],noise_shape=[prm.crop_size,prm.crop_size,1],seed=niter)*keep_prob[i]

    pd_b.append(tf.reshape(pd,[1,prm.crop_size,prm.crop_size,1]))
    ps_b.append(tf.reshape(ps,[1,prm.crop_size,prm.crop_size,128]))
    pr_b.append(tf.reshape(pr,[1,prm.crop_size,prm.crop_size,3]))

proj_depth = tf.concat(pd_b,axis=0)
proj_sift  = tf.concat(ps_b,axis=0)
proj_rgb   = tf.concat(pr_b,axis=0)

#########################################################################

# Init VisibNet
# Kornia SIFT descriptors are stored as uint8 in [0,255] (L2-normalised then
# scaled).  We use the same /127.5-1. normalisation as the original SIFT
# pipeline so that the pre-trained VisibNet weights remain compatible.
if prm.input_attr=='depth':
    vinp = proj_depth
elif prm.input_attr=='depth_sift':
    vinp = tf.concat((proj_depth, proj_sift/127.5-1.),axis=3)
elif prm.input_attr=='depth_rgb':
    vinp = tf.concat((proj_depth, proj_rgb/127.5-1.),axis=3)
elif prm.input_attr=='depth_sift_rgb':
    vinp = tf.concat((proj_depth, proj_rgb/127.5-1., proj_sift/127.5-1.),axis=3)
V = VisibNet(vinp,bn='test',outp_act=True)
vpred = tf.cast(tf.greater(V.pred,0.5),tf.float32)

# Set up pre-fetching buffers for CoarseNet
if prm.input_attr=='depth':
    cinp = proj_depth*vpred
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,1]
elif prm.input_attr=='depth_sift':
    cinp = tf.concat((proj_depth*vpred, proj_sift*vpred/127.5-1.),axis=3)
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,129]
elif prm.input_attr=='depth_rgb':
    cinp = tf.concat((proj_depth*vpred, proj_rgb*vpred/127.5-1.),axis=3)
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,4]
elif prm.input_attr=='depth_sift_rgb':
    cinp = tf.concat((proj_depth*vpred, proj_sift*vpred/127.5-1., proj_rgb*vpred/127.5-1.),axis=3)
    cinp_sz = [prm.batch_size,prm.crop_size,prm.crop_size,132]

cinp_b0 = tf.Variable(tf.zeros(cinp_sz,dtype=tf.float32))
cinp_b1 = tf.Variable(tf.zeros(cinp_sz,dtype=tf.float32))

cgt = gt_rgb
cgt_sz = [prm.batch_size,prm.crop_size,prm.crop_size,3]
cgt_b0 = tf.Variable(tf.zeros(cgt_sz,dtype=tf.float32))
cgt_b1 = tf.Variable(tf.zeros(cgt_sz,dtype=tf.float32))

tldr_fetchOp = [cinp_b0.assign(cinp).op, cgt_b0.assign(cgt).op]
vldr_fetchOp = [cinp_b1.assign(cinp).op, cgt_b1.assign(cgt).op]
tldr_swapOp  = [cinp_b1.assign(cinp_b0).op, cgt_b1.assign(cgt_b0).op]

# Init CoarseNet
C = CoarseNet(cinp_b1,bn='train',outp_act=False)
cpred = (C.pred+1.)*127.5

# Init perceptual network (VGG16)
pinp = tf.concat((cgt_b1,cpred),axis=0)
P = VGG16(pinp,stop_layer='conv3_3')
ppred = P.pred

#########################################################################

# Optimizer
cvars = C.trainable_variables()
if prm.last_layers is not None:
    prefixes = tuple(p.strip() for p in prm.last_layers.split(','))
    cvars = {v: k for v, k in cvars.items() if k.startswith(prefixes)}
    ut.mprint("Training only layers: " + str(list(cvars.values())))
optC = tf.train.AdamOptimizer(prm.adam_lr,prm.adam_mom,epsilon=prm.adam_eps)

# Loss
cpixloss = tf.reduce_mean(tf.abs(cgt_b1-cpred))
cperloss = (tf.reduce_mean(tf.squared_difference(ppred['conv1_1'][:prm.batch_size],ppred['conv1_1'][prm.batch_size:])) +
            tf.reduce_mean(tf.squared_difference(ppred['conv2_2'][:prm.batch_size],ppred['conv2_2'][prm.batch_size:])) +
            tf.reduce_mean(tf.squared_difference(ppred['conv3_3'][:prm.batch_size],ppred['conv3_3'][prm.batch_size:]))) / 3
closs = prm.pix_loss_wt*cpixloss + prm.per_loss_wt*cperloss
cStep = optC.minimize(closs,var_list=list(cvars.keys()))

#########################################################################

# Start TF session
try: init_all_vars = tf.global_variables_initializer()
except: init_all_vars = tf.initialize_all_variables()
nthr = os.getenv('OMP_NUM_THREADS')
if nthr is None: sess=tf.Session()
else: sess=tf.Session(config=tf.ConfigProto(intra_op_parallelism_threads=int(nthr)))
sess.run(init_all_vars)

tb_dir = os.path.join(exp_dir, 'tb')
tb_writer = tf.summary.FileWriter(tb_dir, sess.graph)

#########################################################################
# Load saved models & optimizers

ut.mprint("Restoring VGG16 from " + prm.vgg16_model)
P.load(sess,prm.vgg16_model)
ut.mprint("Done!")

ut.mprint("Restoring VisibNet from " + prm.vnet_model)
V.load(sess,prm.vnet_model)
ut.mprint("Done!")
sess.run(V.unset_ifdo)

if csave.latest != None:
    ut.mprint("Restoring CoarseNet from " + csave.latest)
    C.load(sess,csave.latest)
    ut.mprint("Done!")
elif prm.pretrained_weights is not None:
    ut.mprint("Fine-tuning CoarseNet from pretrained weights: " + prm.pretrained_weights)
    C.load(sess,prm.pretrained_weights)
    ut.mprint("Done!")

optlist = [[optC,cvars]]
if osave.latest != None:
    ut.mprint("Restoring optimizers from " + osave.latest)
    ut.loadopts(osave.latest,optlist,[],sess)
    ut.mprint("Done!")

#########################################################################

# Main Training loop
sess.run(C.set_ifdo)
saviter = niter
tLossAcc=[]
vlog=''

fd=getfeed(tbchr.get_batch())
sess.run(tldr_fetchOp,feed_dict=fd)

ut.mprint("Starting from Iteration %d" % niter)
while not ctrlc.stop and niter < prm.max_iter:

    # Validation loop
    if niter % prm.val_freq == 0:
        ut.mprint("Validating networks")
        sess.run(C.unset_ifdo)
        vLossAcc=[]
        for i in range(0,prm.val_iter):
            try:
                fps=vbchr.get_batch()
                fd=getfeed(fps)
                sess.run(vldr_fetchOp,feed_dict=fd)
                vLossAcc.append(sess.run([closs]))
            except:
                pass
        sess.run(C.set_ifdo)
        if len(vLossAcc) == 0:
            vlog=' val.loss N/A'
        else:
            args = list(np.mean(vLossAcc,axis=0))
            vlog=' val.loss {:.6f}'.format(*args)
            summary = tf.Summary(value=[
                tf.Summary.Value(tag='val/loss', simple_value=float(args[0])),
            ])
            tb_writer.add_summary(summary, niter)

    # Swap data buffers
    sess.run(tldr_swapOp)

    # Fetch next batch
    fps=tbchr.get_batch()
    fd=getfeed(fps)

    # Update CoarseNet
    try:
        tLossAcc.append(sess.run([closs,cStep]+tldr_fetchOp,feed_dict=fd)[:1])
    except:
        pass

    niter+=1
    if niter % prm.log_freq == 0:
        if len(tLossAcc) == 0:
            tlog = '[{:09d}] . trn.loss N/A'.format(niter)
        else:
            tmean = np.mean(tLossAcc, axis=0)
            args = [niter]+list(tmean)
            tlog = '[{:09d}] . trn.loss {:.6f}'.format(*args)
            summary = tf.Summary(value=[
                tf.Summary.Value(tag='train/loss', simple_value=float(tmean[0])),
            ])
            tb_writer.add_summary(summary, niter)
        ut.mprint(tlog+vlog)
        tLossAcc=[]; vlog=''

    # Checkpoint
    if niter % prm.chkpt_freq == 0:
        C.save(sess,cpath(niter))
        csave.clean(every=prm.save_freq,last=1)
        ut.mprint("Saved weights to "+cpath(niter))

        ut.saveopts(opath(niter),optlist,{},sess)
        osave.clean(last=1)
        ut.mprint("Saved optimizers to "+opath(niter))

# Final save
if niter > csave.iter:
    C.save(sess,cpath(niter))
    csave.clean(every=prm.save_freq,last=1)
    ut.mprint("Saved weights to "+cpath(niter))

    ut.saveopts(opath(niter),optlist,{},sess)
    osave.clean(last=1)
    ut.mprint("Saved optimizers to "+opath(niter))
