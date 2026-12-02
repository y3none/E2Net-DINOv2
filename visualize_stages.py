#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E2Net 三阶段中间过程可视化
===========================
对单张（或多张）真实样本，保存：
  input.png                  原始 RGB 输入
  y_coarse.npy / .png        LFSM 粗定位（Stage 1）
  y_refined.npy / .png       CFZM 细化（Stage 2）
  y_final.npy  / _gray.png / _bin.png   CCM 最终分割（Stage 3）

预处理与 dataset.py 测试分支严格一致：cv2(BGR) → (x-mean)/std → resize → CHW。
所有 stage 输出在模型 forward 内已上采样到输入分辨率且经过 Sigmoid，值域 [0,1]。

用法示例：
  python visualize_stages.py \
      --checkpoint checkpoint/E2Net_dinov2_alpha_18/E2Net_alpha_best.pth \
      --image ../dataset/TestDataset/COD10K/Image/COD10K-CAM-1-Aquatic-1-Fish-1.jpg \
      --image_size 518 --cmap jet --vis_dir vis
"""
import os, argparse
import numpy as np
import cv2
import torch
from PIL import Image
import matplotlib

from E2Net_dinov2 import E2Net_DINOv2

# 与 dataset.py 完全一致的归一化统计量（注意：cv2 读入为 BGR）
MEAN = np.array([[[124.55, 118.90, 102.94]]])
STD  = np.array([[[ 56.77,  55.97,  57.50]]])


def preprocess(path, image_size):
    img_bgr = cv2.imread(path)
    if img_bgr is None:
        raise FileNotFoundError(path)
    orig_h, orig_w = img_bgr.shape[:2]
    x = (img_bgr.astype(np.float64) - MEAN) / STD
    x = cv2.resize(x, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).float()
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return x, rgb, (orig_w, orig_h)


def colorize(arr, cmap='jet'):
    """[0,1] 概率图 → RGB uint8（感知色图）。"""
    arr = np.clip(arr.astype(np.float32), 0, 1)
    cm = matplotlib.colormaps[cmap]
    rgba = cm(arr)
    return (rgba[..., :3] * 255).astype(np.uint8)


def save_stage(arr, size_wh, out_base, cmap, gray=False, binary=False):
    """arr: [H,W] float -> resize 回原图分辨率，存 npy + 上色 png。"""
    w, h = size_wh
    arr = cv2.resize(arr.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    np.save(out_base + '.npy', arr)
    Image.fromarray(colorize(arr, cmap)).save(out_base + '.png')
    if gray:
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(out_base + '_gray.png')
    if binary:
        Image.fromarray(((arr > 0.5) * 255).astype(np.uint8)).save(out_base + '_bin.png')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--image', required=True, help='单张真实样本路径（.jpg）')
    ap.add_argument('--encoder_size', default='base', choices=['small', 'base', 'large', 'giant'])
    ap.add_argument('--unified_channels', type=int, default=256)
    ap.add_argument('--adapter_at', type=int, nargs='+', default=[3, 6, 9, 11])
    ap.add_argument('--image_size', type=int, default=518, help='须与训练/测试一致')
    ap.add_argument('--cmap', default='jet', help='matplotlib 色图：jet / turbo / viridis / inferno')
    ap.add_argument('--vis_dir', default='vis')
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()

    os.makedirs(args.vis_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    model = E2Net_DINOv2(
        encoder_size=args.encoder_size,
        freeze_encoder=True,
        unified_channels=args.unified_channels,
        adapter_at=args.adapter_at,
    )
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device).eval()
    print('✓ checkpoint loaded')

    x, rgb, size_wh = preprocess(args.image, args.image_size)
    x = x.to(device)

    with torch.no_grad():
        Y_coarse, Y_refined, Y_final = model(x)   # 均为 [1,1,H,W]，∈[0,1]

    yc = Y_coarse[0, 0].cpu().numpy()
    yr = Y_refined[0, 0].cpu().numpy()
    yf = Y_final[0, 0].cpu().numpy()

    Image.fromarray(rgb).save(os.path.join(args.vis_dir, 'input.png'))
    save_stage(yc, size_wh, os.path.join(args.vis_dir, 'y_coarse'),  args.cmap)
    save_stage(yr, size_wh, os.path.join(args.vis_dir, 'y_refined'), args.cmap)
    save_stage(yf, size_wh, os.path.join(args.vis_dir, 'y_final'),   args.cmap, gray=True, binary=True)

    print('✓ saved to', args.vis_dir)
    for n in ['input.png', 'y_coarse.png', 'y_refined.png',
              'y_final.png', 'y_final_gray.png', 'y_final_bin.png']:
        print('   ', n)


if __name__ == '__main__':
    main()
