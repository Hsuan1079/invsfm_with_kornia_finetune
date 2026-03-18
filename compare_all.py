"""
Compare 4 demo outputs vs gt_crops with visual montage.
Each result image is 1536x512 (3 cols: visibnet | coarsenet | refinenet).
We use the rightmost column (512x512) as the prediction.
"""
import os, sys, argparse
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as ssim

parser = argparse.ArgumentParser()
parser.add_argument('--lpips', action='store_true', help='Compute LPIPS (slow)')
args = parser.parse_args()

if args.lpips:
    import torch
    import lpips as lpips_lib

BASE = '/work/u313553047/invsfm/7scenes_demo'
DIRS = ['original_sift', 'demo_kornia_no_finetune','chess_v2nyu_kornia_original', 'chess_v2nyu_kornia_protect', 'chess_v2nyu_ninjadesc_protect']
GT_DIR = os.path.join(BASE, 'gt_crops')
OUT_MONTAGE = os.path.join(BASE, 'comparison_montage.png')
OUT_STATS = os.path.join(BASE, 'comparison_stats.txt')

def get_pred(result_path):
    """Extract rightmost 512x512 column from 1536x512 result image."""
    img = np.array(Image.open(result_path).convert('RGB'))
    return img[:, 1024:, :]  # rightmost column

def compute_metrics(pred, gt):
    mae = np.mean(np.abs(pred.astype(float) - gt.astype(float)))
    s = ssim(pred, gt, channel_axis=2, data_range=255)
    return mae, s

# Collect gt files sorted by index
gt_files = sorted([f for f in os.listdir(GT_DIR) if f.endswith('.png')])
n = len(gt_files)
print(f"Found {n} gt images")

# Verify all dirs have matching result files
for d in DIRS:
    if d == 'gt_crops':
        print(f"{d}: {n} results")
    else:
        results = sorted([f for f in os.listdir(os.path.join(BASE, d)) if f.startswith('result_')])
        print(f"{d}: {len(results)} results")

# LPIPS model (VGG, perceptual metric)
if args.lpips:
    lpips_fn = lpips_lib.LPIPS(net='vgg').eval()

def compute_lpips(pred, gt):
    t = lambda x: torch.from_numpy(x).permute(2,0,1).unsqueeze(0).float() / 127.5 - 1.
    with torch.no_grad():
        return lpips_fn(t(pred), t(gt)).item()

# Per-directory stats
all_mae = {d: [] for d in DIRS}
all_ssim = {d: [] for d in DIRS}
all_lpips = {d: [] for d in DIRS}

# Also build montage: for each sample, row = [gt, orig_sift_pred, kornia_pred, md390k_pred, v2nyu_pred]
# Each cell: 512x512
cell_w, cell_h = 512, 512
label_h = 30
cols = 1 + len(DIRS)  # gt + 4 preds

montage_rows = []

for i, gt_fname in enumerate(gt_files):
    gt_img = np.array(Image.open(os.path.join(GT_DIR, gt_fname)).convert('RGB'))

    row_imgs = [gt_img]
    for d in DIRS:
        if d == 'gt_crops':
            pred = gt_img.copy()
        else:
            result_path = os.path.join(BASE, d, f'result_{i:03d}.png')
            pred = get_pred(result_path)
        mae, s = compute_metrics(pred, gt_img)
        lp = compute_lpips(pred, gt_img) if args.lpips else 0.
        all_mae[d].append(mae)
        all_ssim[d].append(s)
        all_lpips[d].append(lp)
        row_imgs.append(pred)

    montage_rows.append((gt_fname, row_imgs))

# Print stats
print("\n=== Per-directory mean stats ===")
stats_lines = ["=== Per-directory mean stats ===\n"]
for d in DIRS:
    mean_mae = np.mean(all_mae[d])
    mean_ssim = np.mean(all_ssim[d])
    line = f"{d:40s}  MAE={mean_mae:.2f}  SSIM={mean_ssim:.4f}"
    if args.lpips:
        line += f"  LPIPS={np.mean(all_lpips[d]):.4f}"
    print(line)
    stats_lines.append(line + "\n")

# Print per-sample stats
print("\n=== Per-sample stats ===")
stats_lines.append("\n=== Per-sample stats ===\n")
header = f"{'sample':40s}" + "".join([f"  {d[:12]:>12s}_MAE  {d[:12]:>12s}_SSIM" for d in DIRS])
print(header)
stats_lines.append(header + "\n")
for i, (gt_fname, _) in enumerate(montage_rows):
    row_str = f"{gt_fname:40s}"
    for d in DIRS:
        row_str += f"  {all_mae[d][i]:14.2f}  {all_ssim[d][i]:14.4f}"
    print(row_str)
    stats_lines.append(row_str + "\n")

with open(OUT_STATS, 'w') as f:
    f.writelines(stats_lines)
print(f"\nStats saved to {OUT_STATS}")

# Build visual montage
from PIL import ImageDraw, ImageFont
labels = ['gt'] + DIRS
font = None
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 14)
except:
    font = ImageFont.load_default()

rows_per_page = n
total_h = rows_per_page * (cell_h + label_h)
total_w = cols * cell_w
montage = Image.new('RGB', (total_w, total_h), (30, 30, 30))

for row_idx, (gt_fname, row_imgs) in enumerate(montage_rows):
    y_off = row_idx * (cell_h + label_h)
    for col_idx, img_arr in enumerate(row_imgs):
        x_off = col_idx * cell_w
        # Paste label strip
        label_strip = Image.new('RGB', (cell_w, label_h), (50, 50, 50))
        draw = ImageDraw.Draw(label_strip)
        if col_idx == 0:
            label_text = f"{gt_fname[:20]}"
        else:
            d = DIRS[col_idx - 1]
            mae_val = all_mae[d][row_idx]
            ssim_val = all_ssim[d][row_idx]
            lp_val = all_lpips[d][row_idx]
            label_text = f"{d[:14]} M={mae_val:.1f} S={ssim_val:.3f} L={lp_val:.3f}"
        draw.text((4, 8), label_text, fill=(220, 220, 220), font=font)
        montage.paste(label_strip, (x_off, y_off))
        # Paste image
        cell_img = Image.fromarray(img_arr.astype(np.uint8))
        montage.paste(cell_img, (x_off, y_off + label_h))

montage.save(OUT_MONTAGE)
print(f"Montage saved to {OUT_MONTAGE}  ({total_w}x{total_h})")

# Also save per-sample individual comparisons (smaller for viewing)
OUT_PER_SAMPLE = os.path.join(BASE, 'per_sample')
os.makedirs(OUT_PER_SAMPLE, exist_ok=True)
for row_idx, (gt_fname, row_imgs) in enumerate(montage_rows):
    row_img = Image.new('RGB', (cols * cell_w, cell_h + label_h), (30, 30, 30))
    for col_idx, img_arr in enumerate(row_imgs):
        x_off = col_idx * cell_w
        label_strip = Image.new('RGB', (cell_w, label_h), (50, 50, 50))
        draw = ImageDraw.Draw(label_strip)
        if col_idx == 0:
            label_text = f"GT: {gt_fname[:20]}"
        else:
            d = DIRS[col_idx - 1]
            mae_val = all_mae[d][row_idx]
            ssim_val = all_ssim[d][row_idx]
            lp_val = all_lpips[d][row_idx]
            label_text = f"{d[:14]} M={mae_val:.1f} S={ssim_val:.3f} L={lp_val:.3f}"
        draw.text((4, 8), label_text, fill=(220, 220, 220), font=font)
        row_img.paste(label_strip, (x_off, 0))
        row_img.paste(Image.fromarray(img_arr.astype(np.uint8)), (x_off, label_h))
    out_path = os.path.join(OUT_PER_SAMPLE, f'sample_{row_idx:03d}.png')
    row_img.save(out_path)

print(f"Per-sample images saved to {OUT_PER_SAMPLE}/")
