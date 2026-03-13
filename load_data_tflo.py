# Copyright (c) Microsoft Corporation.
# Copyright (c) University of Florida Research Foundation, Inc.
# Licensed under the MIT License.
# 
# Permission is hereby granted, free of charge, to any person obtaining a copy of
# this software and associated documentation files (the "Software"), to deal in 
# the Software without restriction, including without limitation the rights to 
# use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies 
# of the Software, and to permit persons to whom the Software is furnished to do 
# so, subject to the following conditions:
# 
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
# 
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR 
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, 
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER 
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING 
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS 
# IN THE SOFTWARE.
#
# tf_load_data.py
# Tensorflow functions for loading invsfm data
# Author: Francesco Pittaluga

import numpy as np
import tensorflow.compat.v1 as tf


# Load Images & Depth Maps
def log10(x):
    numerator = tf.log(x)
    denominator = tf.log(tf.constant(10, dtype=numerator.dtype))
    return numerator / denominator

def num_digits(x):
    return tf.floor(log10(x)) + 1

def load_img(fp,dtype=None,binary=False):
    img = tf.read_file(fp)
    if not binary:
        code = tf.decode_raw(img,tf.uint8)[0]
        img = tf.cond(tf.equal(code,137),
                      lambda: tf.image.decode_png(img,channels=3),
                      lambda: tf.image.decode_jpeg(img,channels=3))
    else:
        hwc = tf.string_split([img],delimiter='&').values[:3]
        w = tf.string_to_number(hwc[0],out_type=tf.float32)
        h = tf.string_to_number(hwc[1],out_type=tf.float32)
        c = tf.string_to_number(hwc[2],out_type=tf.float32)
        start = tf.cast(3+num_digits(w)+num_digits(h)+num_digits(c),tf.int64)
        img = tf.substr(img,start,-1)
        img = tf.cast(tf.decode_raw(img,tf.float16),tf.float32)
        img = tf.reshape(img,tf.cast(tf.stack([h,w,c]),tf.int64))
    return img

# Load binary files
def load_bin_file(fp,dtype,shape):
    data = tf.read_file(fp)
    data = tf.decode_raw(data,dtype)
    data = tf.reshape(data,shape)
    return data

# Load camera from binary file
def load_camera(fp):
    cam = load_bin_file(fp,tf.float32,[23])
    K = tf.reshape(cam[:9],(3,3))
    R = tf.reshape(cam[9:18],(3,3))
    T = tf.reshape(cam[18:21],(3,1))
    h = cam[21]
    w = cam[22]
    return K,R,T,h,w

# set scale and crop for data augmentation
def scale_crop(h,w,crxy,crsz,scsz,isval,niter=0):
    scsz = tf.constant(np.float32(scsz),dtype=tf.float32)
    hw = tf.stack([h,w])
    if isval:
        sc = scsz[0]/tf.reduce_min(hw)
        new_sz = tf.to_int32(tf.ceil(sc*hw))
        cry = (new_sz[0]-crsz)//2
        crx = (new_sz[1]-crsz)//2
    else:
        sc = tf.random_shuffle(scsz,seed=niter)[0]/tf.reduce_min(hw)
        new_sz = tf.to_int32(tf.ceil(sc*hw))
        cry = tf.cast(tf.floor(crxy[0]*tf.to_float(new_sz[0]-crsz)),tf.int32)
        crx = tf.cast(tf.floor(crxy[1]*tf.to_float(new_sz[1]-crsz)),tf.int32)
    return sc,new_sz,cry,crx

# load and augment (random scale & crop) image batch 
def load_img_bch(img_paths,crsz,scsz,niter=0,isval=False,binary=False):
    img_batch = []
    crxy = tf.random_uniform([len(img_paths),2],minval=0.,maxval=1.,seed=niter)
    for i in range(len(img_paths)):
        img = load_img(img_paths[i],binary=binary)
        h = tf.to_float(tf.shape(img)[0])
        w = tf.to_float(tf.shape(img)[1])
        nch = tf.shape(img)[2]
        _,dep_sz,dep_cry,dep_crx = scale_crop(h,w,crxy[i],crsz,scsz,isval,niter)
        img = tf.image.resize_images(img,dep_sz)
        img = img[dep_cry:dep_cry+crsz,dep_crx:dep_crx+crsz,:]
        if not isval:
            img = tf.image.random_flip_left_right(img,seed=niter)
        img_batch.append(tf.reshape(img,[1,crsz,crsz,nch]))
    return tf.concat(img_batch,axis=0)

# load batch of sfm projections (xyz, color, depth, sift descriptor)
def load_proj_bch(camera_paths,pcl_xyz_paths,pcl_sift_paths,pcl_rgb_paths,
                  crsz,scsz,isval=False,niter=0,gt_img_paths=None):

    bsz = len(camera_paths)
    proj_depth_batch = []
    proj_sift_batch = []
    proj_rgb_batch = []

    INT32_MAX = 2147483647
    INT32_MIN = -2147483648
    crxy = tf.random_uniform([bsz,2],minval=0.,maxval=1.,seed=niter)

    for i in range(bsz):
        # load data from files
        K,R,T,h,w = load_camera(camera_paths[i])
        pcl_xyz  = load_bin_file(pcl_xyz_paths[i],tf.float32,[-1,3])
        pcl_sift = tf.cast(load_bin_file(pcl_sift_paths[i],tf.uint8,[-1,128]),tf.float32)
        pcl_rgb  = tf.cast(load_bin_file(pcl_rgb_paths[i],tf.uint8,[-1,3]),tf.float32)
        # depth/rgb use all xyz points; sift uses only as many points as sift file has
        N_sift = tf.minimum(tf.shape(pcl_xyz)[0], tf.shape(pcl_sift)[0])
        N_rgb  = tf.minimum(tf.shape(pcl_xyz)[0], tf.shape(pcl_rgb)[0])
        sc,_,cry,crx = scale_crop(h,w,crxy[i],crsz,scsz,isval,niter)

        # --- shared projection of all xyz points (for depth) ---
        P = tf.matmul(K,tf.concat((R,T),axis=1))
        xyz_world = tf.concat((pcl_xyz,tf.ones([tf.shape(pcl_xyz)[0],1])),axis=1)
        xyz_proj = tf.transpose(tf.matmul(P,tf.transpose(xyz_world)))
        z_all = xyz_proj[:,2]
        x_all = xyz_proj[:,0]/z_all
        y_all = xyz_proj[:,1]/z_all

        mask_x_all = tf.logical_and(tf.greater(x_all,-1.),tf.less(x_all,tf.to_float(w)))
        mask_y_all = tf.logical_and(tf.greater(y_all,-1.),tf.less(y_all,tf.to_float(h)))
        mask_z_all = tf.logical_and(tf.greater(z_all,0.),tf.logical_not(tf.is_nan(z_all)))
        mask_all   = tf.logical_and(mask_z_all,tf.logical_and(mask_x_all,mask_y_all))

        # depth: project all points
        px_all = tf.boolean_mask(x_all, mask_all)
        py_all = tf.boolean_mask(y_all, mask_all)
        pz_all = tf.boolean_mask(z_all, mask_all)
        proj_depth = tf.expand_dims(pz_all, axis=1)

        # rgb: project points that have rgb (same count as N_rgb)
        mask_rgb = tf.logical_and(mask_all, tf.less(tf.range(tf.shape(pcl_xyz)[0]), N_rgb))
        px_rgb = tf.boolean_mask(x_all, mask_rgb)
        py_rgb = tf.boolean_mask(y_all, mask_rgb)
        pz_rgb = tf.boolean_mask(z_all, mask_rgb)
        proj_rgb = tf.boolean_mask(pcl_rgb[:N_rgb], mask_rgb[:N_rgb], axis=0)

        # sift: project only points that have sift descriptor
        mask_sift = tf.logical_and(mask_all, tf.less(tf.range(tf.shape(pcl_xyz)[0]), N_sift))
        px_sift = tf.boolean_mask(x_all, mask_sift)
        py_sift = tf.boolean_mask(y_all, mask_sift)
        pz_sift = tf.boolean_mask(z_all, mask_sift)
        proj_sift = tf.boolean_mask(pcl_sift[:N_sift], mask_sift[:N_sift], axis=0)

        # scale
        h_sc = h * sc
        w_sc = w * sc
        h_int = tf.cast(h_sc, tf.int32)
        w_int = tf.cast(w_sc, tf.int32)

        def scatter_channel(px, py, pz, vals, H, W):
            px_s = tf.round(px * sc)
            py_s = tf.round(py * sc)
            px_s = tf.clip_by_value(px_s, 0., tf.cast(W-1, tf.float32))
            py_s = tf.clip_by_value(py_s, 0., tf.cast(H-1, tf.float32))
            _,inds_sort = tf.nn.top_k(-1.*pz, k=tf.shape(pz)[0])
            px_s = tf.gather(px_s, inds_sort)
            py_s = tf.gather(py_s, inds_sort)
            seg_ids = tf.cast(py_s * tf.cast(W, tf.float32) + px_s, tf.int32)
            data = tf.range(tf.shape(seg_ids)[0])
            inds_pix = tf.unsorted_segment_min(data, seg_ids, tf.reduce_max(seg_ids)+1)
            inds_pix = tf.boolean_mask(inds_pix, tf.less(inds_pix, INT32_MAX))
            vals_sorted = tf.gather(tf.gather(vals, inds_sort), inds_pix)
            pyx = tf.cast(tf.concat((
                tf.gather(py_s, inds_pix)[:,None],
                tf.gather(px_s, inds_pix)[:,None]), axis=1), tf.int32)
            return tf.scatter_nd(pyx, vals_sorted, [H, W, tf.shape(vals)[1]])

        proj_depth = scatter_channel(px_all,  py_all,  pz_all,  proj_depth,         h_int, w_int)
        proj_sift  = scatter_channel(px_sift, py_sift, pz_sift, proj_sift,           h_int, w_int)
        proj_rgb   = scatter_channel(px_rgb,  py_rgb,  pz_rgb,  proj_rgb,            h_int, w_int)

        h = h_int
        w = w_int
        ################

        # If gt_img_paths provided, resize proj map to gt image's scaled size and
        # use gt image's center crop offset so proj aligns with gt_rgb.
        if gt_img_paths is not None:
            gt_img = load_img(gt_img_paths[i], binary=False)
            gt_h = tf.to_float(tf.shape(gt_img)[0])
            gt_w = tf.to_float(tf.shape(gt_img)[1])
            _,gt_new_sz,cry,crx = scale_crop(gt_h,gt_w,crxy[i],crsz,scsz,isval,niter)
            proj_depth = tf.image.resize_images(proj_depth, gt_new_sz, method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
            proj_sift  = tf.image.resize_images(proj_sift,  gt_new_sz, method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)
            proj_rgb   = tf.image.resize_images(proj_rgb,   gt_new_sz, method=tf.image.ResizeMethod.NEAREST_NEIGHBOR)

        # crop proj
        proj_depth = proj_depth[cry:cry+crsz,crx:crx+crsz,:]
        proj_sift = proj_sift[cry:cry+crsz,crx:crx+crsz,:]
        proj_rgb = proj_rgb[cry:cry+crsz,crx:crx+crsz,:]

        # randomly flip proj
        if not isval:
            proj_depth = tf.image.random_flip_left_right(proj_depth,seed=niter)
            proj_sift = tf.image.random_flip_left_right(proj_sift,seed=niter)
            proj_rgb = tf.image.random_flip_left_right(proj_rgb,seed=niter)

        proj_depth_batch.append(proj_depth)
        proj_rgb_batch.append(proj_rgb)
        proj_sift_batch.append(proj_sift)
    
    return proj_depth_batch, proj_sift_batch, proj_rgb_batch
