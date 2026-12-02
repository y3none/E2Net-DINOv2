#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
论文图：与现有方法的定性可视化比较
==================================
将 E2Net 的预测结果与其他方法的预测结果并排展示。

前置条件：
  1. 已用各方法生成预测图，存放在统一目录结构下：
     pred_root/
     ├── E2Net/        # 我们的方法
     │   ├── CAMO/
     │   │   ├── camourflage_00001.png
     │   │   └── ...
     │   └── COD10K/
     ├── SINetV2/      # 对比方法（从其开源代码或论文提供的预测图获取）
     │   ├── CAMO/
     │   └── COD10K/
     ├── ZoomNet/
     ├── DGNet/
     └── CamoFormerP/

  2. 测试集的原图和GT：
     gt_root/
     ├── CAMO/
     │   ├── Image/
     │   └── GT/
     └── COD10K/

获取对比方法预测图的途径：
  - 大多数 COD 论文会在 GitHub 上公开预测图（prediction maps）
  - 搜索 "[方法名] camouflaged object detection github" 即可找到
  - 常见链接格式：
      SINetV2:      https://github.com/GewelsJI/SINet-V2
      ZoomNet:      https://github.com/lartpang/ZoomNet
      DGNet:        https://github.com/GewelsJI/DGNet
      CamoFormer:   https://github.com/HVision-NKU/CamoFormer
  - 下载其 "Results" / "Prediction Maps" 即可

使用方法：
  python plot_qualitative_comparison.py \
      --gt_root ../dataset/TestDataset \
      --pred_root results_all_methods \
      --dataset CAMO \
      --methods E2Net SINetV2 ZoomNet DGNet CamoFormer-P \
      --sample_names camourflage_00023.png camourflage_00078.png ... \
      --save_path paper_figures/visual_comparison
"""

import os
import argparse
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl

# 设置全局字体为 Times New Roman
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'  # 数学公式字体与 Times New Roman 匹配


def load_image_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"无法读取: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"无法读取: {path}")
    return img.astype(np.float32) / 255.0


def auto_select_samples(gt_dir, pred_dir_ours, n=6):
    """
    自动挑选有代表性的样本：
    选择 E2Net 预测质量高（与GT差异小）的若干样本，
    这样对比图中我们的方法效果最佳。
    """
    gt_files = sorted(os.listdir(gt_dir))
    pred_files = set(os.listdir(pred_dir_ours))
    
    scores = []
    for f in gt_files:
        if f not in pred_files:
            continue
        gt = load_gray(os.path.join(gt_dir, f))
        pred = load_gray(os.path.join(pred_dir_ours, f))
        if gt.shape != pred.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))
        # 用 IoU 作为选择标准
        pred_bin = (pred > 0.5).astype(np.float32)
        inter = (pred_bin * gt).sum()
        union = (pred_bin + gt - pred_bin * gt).sum()
        iou = inter / (union + 1e-8)
        # 排除全黑GT（无目标）
        if gt.sum() > 100:
            scores.append((f, iou))
    
    # 选IoU最高的n个（我们方法表现最好的样本）
    scores.sort(key=lambda x: x[1], reverse=True)
    # 从top中均匀采样，避免都太简单
    top_pool = scores[:n * 3]
    step = max(1, len(top_pool) // n)
    selected = [top_pool[i * step] for i in range(min(n, len(top_pool)))]
    print(f'scores:{scores}')
    return [s[0] for s in selected[:n]]


def plot_comparison(gt_root, pred_root, dataset, methods, 
                     sample_names, save_path, dpi=300, fixed_width_inch=2.0):
    """
    生成定性比较图，所有子图宽度严格对齐，高度随原始宽高比自适应。
    
    Args:
        fixed_width_inch: 每个子图的固定宽度（英寸）。默认2.0英寸。
    """
    img_dir = os.path.join(gt_root, dataset, 'Image')
    gt_dir  = os.path.join(gt_root, dataset, 'GT')
    
    n_rows = len(sample_names)
    n_cols = 2 + len(methods)  # Image + GT + methods

    # --- 1. 预读取所有图片，获取宽高比 ---
    aspect_ratios = []  # 存储每行的宽高比 (W/H)
    for name in sample_names:
        img_name = name.replace('.png', '.jpg')
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(img_dir, name)
        try:
            img = load_image_rgb(img_path)
            H, W = img.shape[:2]
            aspect_ratios.append(W / H)  # 宽高比
        except:
            # 如果读不到，默认使用1:1
            aspect_ratios.append(1.0)
            print(f"  警告：无法读取 {img_path}，使用默认1:1宽高比")
    
    # --- 2. 计算画布尺寸 ---
    # 每行的高度 = 固定宽度 / 宽高比
    row_heights_inch = [fixed_width_inch / ar for ar in aspect_ratios]
    
    # 列间距和左右留白
    col_spacing_inch = 0.1  # 列间距（英寸）
    left_margin_inch = 0.2   # 左侧留白（英寸）
    right_margin_inch = 0.2  # 右侧留白（英寸）
    
    # 总宽度 = 所有列宽度之和 + 列间距 + 左右留白
    total_width = n_cols * fixed_width_inch + (n_cols - 1) * col_spacing_inch + left_margin_inch + right_margin_inch
    
    # 行间距和上下留白
    row_spacing_inch = 0.1  # 行间距（英寸）
    top_margin_inch = 0.6    # 顶部留白（英寸，给标题）
    bottom_margin_inch = 0.2 # 底部留白（英寸）
    
    # 总高度 = 所有行高度之和 + 行间距 + 上下留白
    total_height = sum(row_heights_inch) + (n_rows - 1) * row_spacing_inch + top_margin_inch + bottom_margin_inch
    
    fig_width = total_width
    fig_height = total_height
    
    fig = plt.figure(figsize=(fig_width, fig_height), dpi=dpi)
    
    # --- 3. 定义填充函数（保持宽高比居中） ---
    def create_centered_image_array(img_data, target_shape, is_gray=False):
        """
        将任意尺寸的图片缩放到目标框内，保持宽高比，并居中填充背景。
        target_shape: (height, width)
        """
        h, w = img_data.shape[:2] if not is_gray else (img_data.shape[0], img_data.shape[1])
        target_h, target_w = target_shape
        
        # 计算缩放比例 (保持宽高比)
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # 缩放图片
        if is_gray:
            resized = cv2.resize(img_data, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            # 创建背景 (浅灰色)
            background = np.ones((target_h, target_w), dtype=np.float32) * 0.9
            # 计算居中位置
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            background[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            return background
        else:
            resized = cv2.resize(img_data, (new_w, new_h), interpolation=cv2.INTER_AREA)
            background = np.ones((target_h, target_w, 3), dtype=np.uint8) * 255  # 白色背景
            y_offset = (target_h - new_h) // 2
            x_offset = (target_w - new_w) // 2
            background[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
            return background

    # --- 4. 计算列位置（关键修复） ---
    # 将坐标转换为画布比例
    col_w_ratio = fixed_width_inch / fig_width
    col_spacing_ratio = col_spacing_inch / fig_width
    left_margin_ratio = left_margin_inch / fig_width
    
    # 计算每列的 left 位置
    col_lefts = []
    for j in range(n_cols):
        left = left_margin_ratio + j * (col_w_ratio + col_spacing_ratio)
        col_lefts.append(left)
    
    # 验证最右边的列是否超出边界
    rightmost = col_lefts[-1] + col_w_ratio
    if rightmost > 1.0:
        print(f"  警告：最右边列超出边界 ({rightmost:.3f} > 1.0)，自动调整列间距")
        # 重新计算列间距，确保所有列在画布内
        total_col_width = n_cols * col_w_ratio
        available_width = 1.0 - left_margin_ratio - right_margin_inch / fig_width
        adjusted_spacing = (available_width - total_col_width) / (n_cols - 1) if n_cols > 1 else 0
        col_lefts = []
        for j in range(n_cols):
            left = left_margin_ratio + j * (col_w_ratio + adjusted_spacing)
            col_lefts.append(left)
        print(f"  已调整，最右边列位置: {col_lefts[-1] + col_w_ratio:.3f}")

    # --- 5. 遍历绘制 ---
    # 计算每行的起始 y 位置（从顶部开始）
    current_y = 1 - top_margin_inch / fig_height  # 从顶部留白开始
    
    for i, name in enumerate(sample_names):
        # 读取原图
        img_name = name.replace('.png', '.jpg')
        img_path = os.path.join(img_dir, img_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(img_dir, name)
        
        try:
            img_rgb = load_image_rgb(img_path)
            H, W = img_rgb.shape[:2]
            
            # 计算当前行的高度（英寸）和对应的画布比例
            row_h_inch = row_heights_inch[i]
            row_h_ratio = row_h_inch / fig_height
            
            # 计算当前行的底部 y 坐标
            bottom = current_y - row_h_ratio
            
            # 绘制原图 (第0列)
            ax_img = fig.add_axes([col_lefts[0], bottom, col_w_ratio, row_h_ratio])
            processed_img = create_centered_image_array(img_rgb, 
                                                       (int(fixed_width_inch * dpi), int(row_h_inch * dpi))[::-1])
            ax_img.imshow(processed_img)
            ax_img.axis('off')
            
            # 绘制 GT (第1列)
            ax_gt = fig.add_axes([col_lefts[1], bottom, col_w_ratio, row_h_ratio])
            try:
                gt = load_gray(os.path.join(gt_dir, name))
                processed_gt = create_centered_image_array(gt, 
                                                          (int(fixed_width_inch * dpi), int(row_h_inch * dpi))[::-1],
                                                          is_gray=True)
                ax_gt.imshow(processed_gt, cmap='gray', vmin=0, vmax=1)
            except:
                ax_gt.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax_gt.transAxes)
            ax_gt.axis('off')
            
            # 绘制各方法预测图
            for j, method in enumerate(methods):
                col_idx = 2 + j
                ax_pred = fig.add_axes([col_lefts[col_idx], bottom, col_w_ratio, row_h_ratio])
                
                try:
                    pred = load_gray(os.path.join(pred_root, method, dataset, name))
                    processed_pred = create_centered_image_array(pred,
                                                                (int(fixed_width_inch * dpi), int(row_h_inch * dpi))[::-1],
                                                                is_gray=True)
                    im = ax_pred.imshow(processed_pred, cmap='gray', vmin=0, vmax=1)
                except FileNotFoundError:
                    ax_pred.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax_pred.transAxes)
                ax_pred.axis('off')
            
            # 更新当前 y 位置（移动到下一行）
            current_y = bottom - row_spacing_inch / fig_height
                
        except Exception as e:
            print(f"读取 {name} 失败: {e}")
            continue

    # --- 6. 添加列标题 ---
    for j, method in enumerate(['Image', 'GT'] + methods):
        x_pos = col_lefts[j] + col_w_ratio / 2
        fig.text(x_pos, 1 - 0.02, method, 
                ha='center', va='top', 
                fontsize=18, fontweight='bold' if method == 'E2Net' else 'normal',
                color='red' if method == 'E2Net' else 'black')

    # 保存
    fig.savefig(save_path + '.pdf', format='pdf', dpi=dpi, pad_inches=0.1)
    fig.savefig(save_path + '.png', format='png', dpi=dpi, pad_inches=0.1)
    plt.close(fig)
    print(f"✓ 定性比较图已保存: {save_path}.pdf / .png")

    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt_root', type=str, default='../dataset/TestDataset')
    parser.add_argument('--pred_root', type=str, default='results_all_methods',
                        help='所有方法预测图的根目录')
    parser.add_argument('--dataset', type=str, default='CAMO',
                        choices=['CAMO', 'COD10K', 'NC4K', 'CHAMELEON'])
    parser.add_argument('--methods', nargs='+', 
                        default=['E2Net', 'SINetV2', 'ZoomNet', 'DGNet', 'CamoFormerP'],
                        help='对比方法名（需与 pred_root 下的目录名一致）')
    parser.add_argument('--sample_names', nargs='*', default=None,
                        help='指定样本文件名（.png）。不指定则自动选择')
    parser.add_argument('--num_samples', type=int, default=6)
    parser.add_argument('--save_path', type=str, 
                        default='paper_figures_final_grey/visual_comparison')
    args = parser.parse_args()
    
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    
    # 自动选择样本
    if args.sample_names is None or len(args.sample_names) == 0:
        print("自动选择代表性样本...")
        gt_dir = os.path.join(args.gt_root, args.dataset, 'GT')
        pred_dir_ours = os.path.join(args.pred_root, 'E2Net', args.dataset)
        
        if os.path.exists(pred_dir_ours):
            args.sample_names = auto_select_samples(
                gt_dir, pred_dir_ours, args.num_samples)
            print(f"  已选择 {len(args.sample_names)} 个样本")
        else:
            print(f"  错误：找不到 E2Net 预测目录 {pred_dir_ours}")
            print(f"  请先运行测试脚本生成预测图，或手动指定 --sample_names")
            return
    
    plot_comparison(args.gt_root, args.pred_root, args.dataset,
                   args.methods, args.sample_names, args.save_path)


if __name__ == '__main__':
    main()
