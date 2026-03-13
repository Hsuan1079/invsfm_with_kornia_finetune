"""
Sanity check: 检查 VisibNet 训练数据的正负样本比例
"""
import os, sys
import numpy as np
os.chdir('/work/u313553047/invsfm')
sys.path.insert(0, '/work/u313553047/invsfm')

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import load_data_tflo as ld

vis_thresh = 0.05
crop_size = 256
scale_size = [512]
batch_size = 4
ann_file = 'data/anns/full_kornia/val.txt'

# 读取 annotations
with open(ann_file) as f:
    lines = [l.strip().split() for l in f.readlines()]

data_dir = '/work/u313553047/invsfm/data'
anns = []
for parts in lines:
    anns.append({
        'xyz':    os.path.join(data_dir, parts[0]),
        'rgb':    os.path.join(data_dir, parts[1]),
        'sift':   os.path.join(data_dir, parts[2]),
        'camera': os.path.join(data_dir, parts[3]),
        'image':  os.path.join(data_dir, parts[4]),
        'depth':  os.path.join(data_dir, parts[5]),
    })

# 建立 TF graph（和训练一样的方式）
camera_fps = [tf.placeholder(tf.string) for _ in range(batch_size)]
pcl_xyz_fps = [tf.placeholder(tf.string) for _ in range(batch_size)]
pcl_sift_fps = [tf.placeholder(tf.string) for _ in range(batch_size)]
pcl_rgb_fps = [tf.placeholder(tf.string) for _ in range(batch_size)]
img_fps = [tf.placeholder(tf.string) for _ in range(batch_size)]
dep_fps = [tf.placeholder(tf.string) for _ in range(batch_size)]

proj_depth, proj_sift, proj_rgb = ld.load_proj_bch(
    camera_fps, pcl_xyz_fps, pcl_sift_fps, pcl_rgb_fps,
    crop_size, scale_size, isval=True)
gt_depth = ld.load_img_bch(dep_fps, crop_size, scale_size, isval=True, binary=True)

# 计算 visibility label（和训练代码一样）
is_vis_list = []
is_val_list = []
for i in range(batch_size):
    proj_is_val = tf.to_float(tf.greater(proj_depth[i], 0.))
    gt_is_val = tf.to_float(tf.greater(gt_depth[i], 0.))
    is_val = proj_is_val * gt_is_val
    pd = proj_depth[i] * is_val
    pct_diff = (pd - gt_depth[i]) / (gt_depth[i] + 1e-8)
    is_vis = tf.to_float(tf.less(pct_diff, vis_thresh)) * is_val
    is_vis_list.append(is_vis)
    is_val_list.append(is_val)

is_visible = tf.concat(is_vis_list, axis=0)
is_valid = tf.concat(is_val_list, axis=0)

sess = tf.Session()

# 跑 10 个 batch，统计正负样本
n_batches = 10
total_vis = 0
total_invis = 0
total_valid = 0

print(f"检查 {n_batches} 个 batch（每 batch {batch_size} 张图）...")
for b in range(n_batches):
    idx = np.random.choice(len(anns), batch_size, replace=False)
    batch = [anns[i] for i in idx]

    fd = {}
    for i in range(batch_size):
        fd[camera_fps[i]] = batch[i]['camera']
        fd[pcl_xyz_fps[i]] = batch[i]['xyz']
        fd[pcl_sift_fps[i]] = batch[i]['sift']
        fd[pcl_rgb_fps[i]] = batch[i]['rgb']
        fd[img_fps[i]] = batch[i]['image']
        fd[dep_fps[i]] = batch[i]['depth']

    try:
        vis_np, val_np = sess.run([is_visible, is_valid], feed_dict=fd)
        n_valid = val_np.sum()
        n_vis = vis_np.sum()
        n_invis = n_valid - n_vis
        total_valid += n_valid
        total_vis += n_vis
        total_invis += n_invis
        ratio = n_vis / (n_valid + 1e-8)
        print(f"  batch {b+1:2d}: valid={int(n_valid):6d}  visible={int(n_vis):6d}  invisible={int(n_invis):6d}  vis_ratio={ratio:.3f}")
    except Exception as e:
        print(f"  batch {b+1}: ERROR {e}")

print()
print(f"总计: valid={int(total_valid)}  visible={int(total_vis)}  invisible={int(total_invis)}")
print(f"可见比例: {total_vis/(total_valid+1e-8):.3f}  ({total_vis/(total_valid+1e-8)*100:.1f}%)")
print(f"不可见比例: {total_invis/(total_valid+1e-8):.3f}  ({total_invis/(total_valid+1e-8)*100:.1f}%)")
