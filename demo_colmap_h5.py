# Modified demo_colmap.py for loading features from h5 files (e.g., NinjaDesc, hloc output)
# Based on original demo_colmap.py by Francesco Pittaluga

import os
import sys
import argparse
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import h5py
from PIL import Image, ImageFont, ImageDraw
import utils as ut
import colmap.read_model as read_model
from models import VisibNet
from models import CoarseNet
from models import RefineNet
from skimage.transform import resize

################################################################################

def load_points_from_h5(h5_path, images_fp, points3D_fp, desc_threshold=0.):
    """
    Load point cloud with per-point descriptors from h5 file and COLMAP reconstruction.

    Args:
        h5_path: Path to h5 file containing features (descriptors, keypoints)
        images_fp: Path to COLMAP images.bin
        points3D_fp: Path to COLMAP points3D.bin

    Returns:
        pcl_xyz: Nx3 array of 3D point coordinates
        pcl_rgb: Nx3 array of RGB colors
        pcl_desc: Nx128 array of descriptors (scaled to uint8 range)
    """
    # Load COLMAP reconstruction (bin or txt)
    images = read_model.read_images_binary(images_fp) if images_fp.endswith('.bin') else read_model.read_images_text(images_fp)
    points3D = read_model.read_points3d_binary(points3D_fp) if points3D_fp.endswith('.bin') else read_model.read_points3D_text(points3D_fp)

    # Build image_id to name mapping
    id_to_name = {img_id: img.name for img_id, img in images.items()}

    # Build name to keypoints/descriptors mapping from h5
    print(f'Loading features from {h5_path}...')
    features = {}
    with h5py.File(h5_path, 'r') as f:
        def visit_fn(name, obj):
            if isinstance(obj, h5py.Group) and 'descriptors' in obj:
                # name is like "seq-01/frame-000000.color.png"
                descs = obj['descriptors'][:]  # shape: NxD
                colmap_kp_idx = obj['colmap_kp_index'][:] if 'colmap_kp_index' in obj else None
                # Build mapping: colmap keypoint index -> row in descs
                if colmap_kp_idx is not None:
                    kp_to_row = {int(kp): row for row, kp in enumerate(colmap_kp_idx)}
                else:
                    kp_to_row = {row: row for row in range(len(descs))}
                features[name] = {
                    'descriptors': descs,
                    'kp_to_row': kp_to_row,
                }
        f.visititems(visit_fn)
    print(f'Loaded features for {len(features)} images')

    pcl_xyz = []
    pcl_rgb = []
    pcl_desc = []
    missing_count = 0

    for pt3D in points3D.values():
        # Randomly pick one observation
        i = np.random.randint(len(pt3D.image_ids))
        image_id = pt3D.image_ids[i]
        point2D_idx = pt3D.point2D_idxs[i]

        if image_id not in id_to_name:
            missing_count += 1
            continue

        image_name = id_to_name[image_id]

        if image_name not in features:
            missing_count += 1
            continue

        feat = features[image_name]
        kp_to_row = feat['kp_to_row']
        if point2D_idx not in kp_to_row:
            missing_count += 1
            continue

        row = kp_to_row[point2D_idx]
        desc = feat['descriptors']

        pcl_xyz.append(pt3D.xyz)
        pcl_rgb.append(pt3D.rgb)

        # Get descriptor and scale to uint8 range
        d = desc[row].astype(np.float32)
        norm = np.linalg.norm(d)
        if norm > 2.0:
            # Already in uint8 range (COLMAP style, norm ~512)
            d = np.clip(d, 0, 255)
        else:
            # L2-normalized float [0,1] (Kornia style, norm ~1) -> scale same as extract_kornia_sift.py
            d = np.clip(d * 255.0, 0, 255)
        if desc_threshold > 0:
            d[d < desc_threshold] = 0.
        pcl_desc.append(d)

    if missing_count > 0:
        print(f'Warning: {missing_count} points skipped due to missing features')

    pcl_xyz = np.vstack(pcl_xyz).astype(np.float32)
    pcl_rgb = np.vstack(pcl_rgb).astype(np.uint8)
    pcl_desc = np.vstack(pcl_desc).astype(np.uint8)

    print(f'Loaded {len(pcl_xyz)} 3D points')
    return pcl_xyz, pcl_rgb, pcl_desc


def load_cameras_colmap(images_fp, cameras_fp):
    """Load camera matrices from COLMAP images.bin and cameras.bin files"""
    images = read_model.read_images_binary(images_fp) if images_fp.endswith('.bin') else read_model.read_images_text(images_fp)
    cameras = read_model.read_cameras_binary(cameras_fp) if cameras_fp.endswith('.bin') else read_model.read_cameras_text(cameras_fp)

    src_img_nms = []
    K = []; T = []; R = []; w = []; h = []

    for i in images.keys():
        R.append(read_model.qvec2rotmat(images[i].qvec))
        T.append((images[i].tvec)[..., None])
        k = np.eye(3)
        cam = cameras[images[i].camera_id]
        k[0, 0] = cam.params[0]
        k[1, 1] = cam.params[0]
        k[0, 2] = cam.params[1]
        k[1, 2] = cam.params[2]
        K.append(k)
        w.append(cam.width)
        h.append(cam.height)
        src_img_nms.append(images[i].name)

    return K, R, T, h, w, src_img_nms


def project_points(pcl_xyz, pcl_rgb, pcl_desc, proj_mat, h, w, scale_size, crop_size):
    """Project 3D points to 2D and create depth/descriptor/rgb maps"""
    # Project points
    pts_h = np.hstack((pcl_xyz, np.ones((len(pcl_xyz), 1))))
    pts_2d = (proj_mat @ pts_h.T).T

    # Get depth and normalize
    depth = pts_2d[:, 2]
    pts_2d = pts_2d[:, :2] / (depth[:, None] + 1e-8)

    # Filter points in front of camera and within image bounds
    valid = (depth > 0) & (pts_2d[:, 0] >= 0) & (pts_2d[:, 0] < w) & \
            (pts_2d[:, 1] >= 0) & (pts_2d[:, 1] < h)

    pts_2d = pts_2d[valid]
    depth = depth[valid]
    rgb = pcl_rgb[valid]
    desc = pcl_desc[valid]

    # Scale coordinates
    scale = scale_size / max(h, w)
    pts_2d = pts_2d * scale
    new_h, new_w = int(h * scale), int(w * scale)

    # Create maps
    depth_map = np.zeros((new_h, new_w, 1), dtype=np.float32)
    rgb_map = np.zeros((new_h, new_w, 3), dtype=np.uint8)
    desc_map = np.zeros((new_h, new_w, 128), dtype=np.uint8)

    # Fill maps (use depth for z-buffering)
    for i in range(len(pts_2d)):
        x, y = int(pts_2d[i, 0]), int(pts_2d[i, 1])
        if 0 <= x < new_w and 0 <= y < new_h:
            if depth_map[y, x, 0] == 0 or depth[i] < depth_map[y, x, 0]:
                depth_map[y, x, 0] = depth[i]
                rgb_map[y, x] = rgb[i]
                desc_map[y, x] = desc[i]

    # Normalize depth
    valid_depth = depth_map[depth_map > 0]
    if len(valid_depth) > 0:
        depth_map = depth_map / (valid_depth.max() + 1e-8)

    # Center crop
    start_h = (new_h - crop_size) // 2
    start_w = (new_w - crop_size) // 2
    end_h = start_h + crop_size
    end_w = start_w + crop_size

    # Pad if necessary
    if start_h < 0 or start_w < 0 or end_h > new_h or end_w > new_w:
        pad_h = max(0, crop_size - new_h)
        pad_w = max(0, crop_size - new_w)
        depth_map = np.pad(depth_map, ((pad_h//2, pad_h-pad_h//2), (pad_w//2, pad_w-pad_w//2), (0, 0)))
        rgb_map = np.pad(rgb_map, ((pad_h//2, pad_h-pad_h//2), (pad_w//2, pad_w-pad_w//2), (0, 0)))
        desc_map = np.pad(desc_map, ((pad_h//2, pad_h-pad_h//2), (pad_w//2, pad_w-pad_w//2), (0, 0)))
        new_h, new_w = depth_map.shape[:2]
        start_h = (new_h - crop_size) // 2
        start_w = (new_w - crop_size) // 2
        end_h = start_h + crop_size
        end_w = start_w + crop_size

    depth_crop = depth_map[start_h:end_h, start_w:end_w]
    rgb_crop = rgb_map[start_h:end_h, start_w:end_w]
    desc_crop = desc_map[start_h:end_h, start_w:end_w]

    return depth_crop, rgb_crop, desc_crop


################################################################################

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='InvSfM demo with h5 features')
    parser.add_argument("--h5_path", type=str, required=True,
                        help="Path to h5 file containing features")
    parser.add_argument("--colmap_path", type=str, required=True,
                        help="Path to COLMAP sparse reconstruction folder")
    parser.add_argument("--output_dir", type=str, default="viz/demo_custom",
                        help="Output directory for visualizations")
    parser.add_argument("--input_attr", type=str, default='depth_sift',
                        choices=['depth', 'depth_sift', 'depth_rgb', 'depth_sift_rgb'],
                        help="Per-point attributes to include in input tensor")
    parser.add_argument("--crop_size", type=int, default=512, choices=[256, 512],
                        help="Size to crop images to")
    parser.add_argument("--scale_size", type=int, default=512, choices=[256, 394, 512],
                        help="Size to scale images to before crop")
    parser.add_argument("--num_samples", type=int, default=16,
                        help="Number of samples to process/visualize")
    parser.add_argument("--pct_3D_points", type=float, default=100.,
                        help="Percent of available 3D points to include")
    parser.add_argument("--desc_threshold", type=float, default=0.,
                        help="Zero out descriptor values below this threshold (e.g. 20 to match COLMAP sparsity)")
    parser.add_argument("--wts_dir", type=str, default=None,
                        help="Override weight directory (default: wts/pretrained/{input_attr})")
    parser.add_argument("--skip_visibnet", action='store_true',
                        help="Skip VisibNet masking (force all points visible)")
    parser.add_argument("--only_vnet", action='store_true',
                        help="Use fine-tuned VisibNet only, pretrained CoarseNet/RefineNet")
    parser.add_argument("--bn_coarse", type=str, default='test', choices=['train', 'test'],
                        help="BN mode for CoarseNet (default: test)")
    parser.add_argument("--bn_refine", type=str, default='train', choices=['train', 'test'],
                        help="BN mode for RefineNet (default: train)")
    args = parser.parse_args()

    if args.scale_size < args.crop_size:
        parser.error("scale_size must be >= crop_size")

    print(f'Parameters:')
    for k, v in vars(args).items():
        print(f'  {k}: {v}')
    print()

    # Set paths
    h5_path = args.h5_path
    points_ext = '.bin' if os.path.exists(os.path.join(args.colmap_path, 'points3D.bin')) else '.txt'
    cameras_ext = '.bin' if os.path.exists(os.path.join(args.colmap_path, 'cameras.bin')) else '.txt'
    images_ext = '.bin' if os.path.exists(os.path.join(args.colmap_path, 'images.bin')) else '.txt'
    points3D_fp = os.path.join(args.colmap_path, f'points3D{points_ext}')
    cameras_fp = os.path.join(args.colmap_path, f'cameras{cameras_ext}')
    images_fp = os.path.join(args.colmap_path, f'images{images_ext}')

    # Weight paths
    pretrained = f'wts/pretrained/{args.input_attr}'
    finetuned = args.wts_dir

    def pick_wts(net, finetuned_name, pretrained_name):
        if finetuned and os.path.exists(f'{finetuned}/{net}/{finetuned_name}'):
            return f'{finetuned}/{net}/{finetuned_name}'
        if finetuned and os.path.exists(f'{finetuned}/{pretrained_name}'):
            return f'{finetuned}/{pretrained_name}'
        return f'{pretrained}/{pretrained_name}'

    vnet_wts_fp = pick_wts('visibnet', 'iter_0020000.vmodel.npz', 'visibnet.model.npz')
    cnet_wts_fp = pick_wts('coarsenet', 'iter_0040000.cmodel.npz', 'coarsenet.model.npz')
    rnet_wts_fp = pick_wts('refinenet', 'iter_0040000.rmodel.npz', 'refinenet.model.npz')

    if args.only_vnet:
        cnet_wts_fp = f'{pretrained}/coarsenet.model.npz'
        rnet_wts_fp = f'{pretrained}/refinenet.model.npz'
    print(f'  vnet_wts: {vnet_wts_fp}')
    print(f'  cnet_wts: {cnet_wts_fp}')
    print(f'  rnet_wts: {rnet_wts_fp}')

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    ############################################################################

    # Load point cloud
    print('Loading point cloud...')
    pcl_xyz, pcl_rgb, pcl_desc = load_points_from_h5(h5_path, images_fp, points3D_fp, args.desc_threshold)
    print('Done!')

    # Load cameras
    print('Loading cameras...')
    K, R, T, h, w, img_names = load_cameras_colmap(images_fp, cameras_fp)
    print(f'Loaded {len(K)} cameras')
    print('Done!')

    # Generate projections
    print('Generating projections...')
    proj_depth = []
    proj_desc = []
    proj_rgb = []

    step = max(1, len(K) // args.num_samples)
    for i in range(0, len(K), step)[:args.num_samples]:
        proj_mat = K[i].dot(np.hstack((R[i], T[i])))
        pdepth, prgb, pdesc = project_points(
            pcl_xyz, pcl_rgb, pcl_desc, proj_mat,
            h[i], w[i], args.scale_size, args.crop_size
        )
        proj_depth.append(pdepth[None, ...])
        proj_desc.append(pdesc[None, ...])
        proj_rgb.append(prgb[None, ...])

    proj_depth = np.vstack(proj_depth)
    proj_desc = np.vstack(proj_desc)
    proj_rgb = np.vstack(proj_rgb)
    print(f'Generated {len(proj_depth)} projections')
    print('Done!')

    ############################################################################

    # Build TensorFlow Graph
    print('Building graph...')
    proj_depth_p = tf.placeholder(tf.float32, shape=[1, args.crop_size, args.crop_size, 1])
    proj_rgb_p = tf.placeholder(tf.uint8, shape=[1, args.crop_size, args.crop_size, 3])
    proj_desc_p = tf.placeholder(tf.uint8, shape=[1, args.crop_size, args.crop_size, 128])

    pdepth = proj_depth_p
    prgb = tf.to_float(proj_rgb_p)
    pdesc = tf.to_float(proj_desc_p)

    keep = args.pct_3D_points / 100.
    pdepth = tf.nn.dropout(pdepth, keep, noise_shape=[1, args.crop_size, args.crop_size, 1], seed=0) * keep
    prgb = tf.nn.dropout(prgb, keep, noise_shape=[1, args.crop_size, args.crop_size, 1], seed=0) * keep
    pdesc = tf.nn.dropout(pdesc, keep, noise_shape=[1, args.crop_size, args.crop_size, 1], seed=0) * keep
    valid = tf.greater(pdepth, 0.)

    # Set up VisibNet input based on input attributes
    if args.input_attr == 'depth':
        vinp = pdepth
    elif args.input_attr == 'depth_rgb':
        vinp = tf.concat((pdepth, prgb / 127.5 - 1.), axis=3)
    elif args.input_attr == 'depth_sift':
        vinp = tf.concat((pdepth, pdesc / 127.5 - 1.), axis=3)
    elif args.input_attr == 'depth_sift_rgb':
        vinp = tf.concat((pdepth, pdesc / 127.5 - 1., prgb / 127.5 - 1.), axis=3)

    vnet = VisibNet(vinp, bn='test')
    vpred = tf.logical_and(tf.greater(vnet.pred, .5), valid)
    if args.skip_visibnet:
        vpredf = tf.to_float(valid)
    else:
        vpredf = tf.to_float(vpred) * 0. + 1.

    # Set up CoarseNet input
    if args.input_attr == 'depth':
        cinp = pdepth * vpredf
    elif args.input_attr == 'depth_rgb':
        cinp = tf.concat((pdepth * vpredf, prgb * vpredf / 127.5 - 1.), axis=3)
    elif args.input_attr == 'depth_sift':
        cinp = tf.concat((pdepth * vpredf, pdesc * vpredf / 127.5 - 1.), axis=3)
    elif args.input_attr == 'depth_sift_rgb':
        cinp = tf.concat((pdepth * vpredf, pdesc * vpredf / 127.5 - 1., prgb * vpredf / 127.5 - 1.), axis=3)

    cnet = CoarseNet(cinp, bn=args.bn_coarse)
    cpred = cnet.pred

    # Set up RefineNet
    rinp = tf.concat((cpred, cinp), axis=3)
    rnet = RefineNet(rinp, bn=args.bn_refine)
    rpred = rnet.pred

    # Scale outputs
    cpred = (cpred + 1.) * 127.5
    rpred = (rpred + 1.) * 127.5

    print('Done!')

    ############################################################################

    # Run inference
    print('Running inference...')
    sess = tf.Session()
    try:
        sess.run(tf.global_variables_initializer())
    except:
        sess.run(tf.initialize_all_variables())

    # Load weights
    vnet.load(sess, vnet_wts_fp)
    cnet.load(sess, cnet_wts_fp)
    rnet.load(sess, rnet_wts_fp)
    sess.run([vnet.unset_ifdo, cnet.unset_ifdo, rnet.unset_ifdo])

    vpred_img = []
    cpred_img = []
    rpred_img = []
    valid_img = []

    for i in range(len(proj_depth)):
        fd = {
            proj_depth_p: proj_depth[i:i+1],
            proj_rgb_p: proj_rgb[i:i+1],
            proj_desc_p: proj_desc[i:i+1]
        }
        out = sess.run([vpred, cpred, rpred, valid], feed_dict=fd)
        vpred_img.append(out[0])
        cpred_img.append(out[1])
        rpred_img.append(out[2])
        valid_img.append(out[3])
        print(f'  Processed {i+1}/{len(proj_depth)}')

    vpred_img = np.vstack(vpred_img)
    cpred_img = np.vstack(cpred_img)
    rpred_img = np.vstack(rpred_img)
    valid_img = np.vstack(valid_img)

    print('Done!')

    ############################################################################

    # Generate visualization
    print('Generating visualization...')
    vpred_vis = np.vstack(vpred_img)
    valid_vis = np.vstack(valid_img)
    zero = np.zeros(valid_vis.shape, dtype=bool)
    vpred_img_vis = np.ones([vpred_vis.shape[0], args.crop_size, 3]) * 255.
    vpred_img_vis[np.dstack((valid_vis, valid_vis, valid_vis))] = 0.
    vpred_img_vis[np.dstack((np.logical_and(valid_vis, np.logical_not(vpred_vis)), zero, zero))] = 255.
    vpred_img_vis[np.dstack((zero, zero, np.logical_and(valid_vis, vpred_vis)))] = 255.

    # Build results montage
    header_size = 60
    mntg = np.hstack((
        vpred_img_vis.astype(np.uint8),
        np.vstack(cpred_img).astype(np.uint8),
        np.vstack(rpred_img).astype(np.uint8)
    ))
    header_bot = np.ones((header_size, args.crop_size * 3, 3)) * 127.
    header_top = np.zeros((header_size, args.crop_size * 3, 3))
    mntg = np.vstack((header_top, header_bot, mntg))

    # Add titles
    mntg = Image.fromarray(mntg.astype(np.uint8))
    im_draw = ImageDraw.Draw(mntg)
    try:
        font = ImageFont.truetype("FreeMonoBold.ttf", 36)
    except:
        font = ImageFont.load_default()

    column_titles = ['VisibNet Prediction', 'CoarseNet Prediction', 'RefineNet Prediction']
    figure_title = 'Input Attributes: ' + args.input_attr.replace('_', ', ')

    for i, title in enumerate(column_titles):
        try:
            text_width = font.getsize(title)[0]
        except:
            text_width = len(title) * 10
        xpos = args.crop_size * i + args.crop_size // 2 - text_width // 2
        im_draw.text((xpos, 70), title, font=font, fill=(255, 255, 255))

    try:
        title_width = font.getsize(figure_title)[0]
    except:
        title_width = len(figure_title) * 10
    xpos = header_top.shape[1] // 2 - title_width // 2
    im_draw.text((xpos, 10), figure_title, font=font, fill=(255, 255, 255))

    # Save montage
    output_fp = os.path.join(args.output_dir, f'{args.input_attr}.png')
    print(f'Saving visualization to {output_fp}...')
    mntg.save(output_fp)

    # Also save individual results
    for i in range(len(cpred_img)):
        individual_fp = os.path.join(args.output_dir, f'result_{i:03d}.png')
        result = np.hstack((
            vpred_img_vis[i*args.crop_size:(i+1)*args.crop_size].astype(np.uint8),
            cpred_img[i].astype(np.uint8),
            rpred_img[i].astype(np.uint8)
        ))
        Image.fromarray(result).save(individual_fp)

    print('Done!')
    sess.close()
