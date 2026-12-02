#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E2Net 论文可视化脚本
====================
生成两类论文级可视化图：
  1. 三阶段逐步细化可视化（Y_coarse → Y_refined → Y_final）
  2. CFZM 调制前后特征图对比（G_i vs G'_i）

使用方法：
  python visualize_for_paper.py \
      --checkpoint checkpoint/E2Net_dinov2_alpha_18/E2Net_alpha_best.pth \
      --test_root ../dataset/TestDataset/CAMO \
      --save_dir paper_figures \
      --num_samples 6 \
      --image_size 518

输出文件：
  paper_figures/
  ├── stage_visualization.pdf      # 三阶段预测可视化（论文用）
  ├── stage_visualization.png      # 同上（PNG 备用）
  ├── feature_visualization.pdf    # CFZM 调制前后特征图（论文用）
  ├── feature_visualization.png    # 同上（PNG 备用）
  └── individual/                  # 每张图的单独结果（可选查看）
      ├── sample_0_stages.png
      ├── sample_0_features.png
      └── ...
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

# plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']  # Windows/Mac 常用黑体，Mac 也可换 'Arial Unicode MS'
# plt.rcParams['font.sans-serif'] = ['Songti SC']
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
# 让数学公式（$...$）也用 Times New Roman：mathtext 自定义为 Times，其余符号回退 STIX（外观接近 Times）
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Times New Roman'
plt.rcParams['mathtext.it'] = 'Times New Roman:italic'
plt.rcParams['mathtext.bf'] = 'Times New Roman:bold'
plt.rcParams['axes.unicode_minus'] = False    # 解决负号显示为方框的问题
# PDF 中嵌入 TrueType 字体（type 42），避免被转成 type 3 位图轮廓
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
# ═══════════════════════════════════════════════════════════════════════
# 1. 修改版前向传播：返回所有中间结果
# ═══════════════════════════════════════════════════════════════════════

def forward_with_intermediates(model, x):
    """
    与 E2Net_DINOv2.forward() 相同的数据流，但额外返回中间特征。
    
    返回:
        results: dict，包含：
            - 'Y_coarse':   [B,1,H,W]  Stage 1 粗略预测
            - 'Y_refined':  [B,1,H,W]  Stage 2 细化预测
            - 'Y_final':    [B,1,H,W]  Stage 3 最终预测
            - 'G_features': list of [B,C,h,w] × 4  CAEM 输出（调制前）
            - 'G_prime_features': list of [B,C,h,w] × 4  CFZM 输出（调制后）
            - 'attention_weights': list of [B,1,h,w] × 4  CFZM 注意力权重
    """
    B, C, H, W = x.shape
    
    # ── 编码器 ─────────────────────────────────────────────────
    features = model.encoder(x)  # [F1, F2, F3, F4]
    
    # ── CAEM ───────────────────────────────────────────────────
    unified_features = model.caem(features)  # [G1, G2, G3, G4]
    
    # ── Stage 1: LFSM ─────────────────────────────────────────
    Y_coarse = model.lfsm(unified_features[3])  # G4 → Y_coarse
    
    # ── Stage 2: CFZM（手动展开以提取注意力权重）────────────────
    G_prime_features = []
    attention_weights = []
    Y_maps = []
    
    for i, Gi in enumerate(unified_features):
        Ai = F.interpolate(Y_coarse, size=Gi.shape[2:], 
                          mode='bilinear', align_corners=False)
        attn_w = torch.sigmoid(Ai)  # 双重 Sigmoid 后的注意力权重
        attention_weights.append(attn_w.detach())
        
        Gi_prime = Gi * attn_w + Gi  # G'i = Gi ⊙ σ(Ai) + Gi
        Gi_prime = model.cfzm.enhance_convs[i](Gi_prime)
        G_prime_features.append(Gi_prime)
        
        Yi = model.cfzm.pred_heads[i](Gi_prime)
        Y_maps.append(Yi)
    
    Y_refined = Y_maps[0]
    
    # ── Stage 3: CCM ──────────────────────────────────────────
    Y_final = model.ccm(G_prime_features)
    
    # ── 上采样到输入分辨率 ─────────────────────────────────────
    Y_coarse_up = F.interpolate(Y_coarse, size=(H, W), 
                                mode='bilinear', align_corners=False)
    Y_refined_up = F.interpolate(Y_refined, size=(H, W), 
                                 mode='bilinear', align_corners=False)
    Y_final_up = F.interpolate(Y_final, size=(H, W), 
                               mode='bilinear', align_corners=False)
    
    return {
        'Y_coarse': Y_coarse_up.detach(),
        'Y_refined': Y_refined_up.detach(),
        'Y_final': Y_final_up.detach(),
        'G_features': [g.detach() for g in unified_features],
        'G_prime_features': [g.detach() for g in G_prime_features],
        'attention_weights': attention_weights,
    }


# ═══════════════════════════════════════════════════════════════════════
# 2. 特征图可视化辅助函数
# ═══════════════════════════════════════════════════════════════════════

def feature_to_heatmap(feat, target_size=None):
    """
    将多通道特征图 [C, H, W] 转为单通道热力图 [H, W]。
    方法：对通道维度取均值 → 归一化到 [0, 1]。
    """
    if feat.dim() == 4:
        feat = feat[0]  # 取 batch 中第一张
    heatmap = feat.mean(dim=0).cpu().numpy()  # [H, W]
    # 归一化
    hmin, hmax = heatmap.min(), heatmap.max()
    if hmax - hmin > 1e-8:
        heatmap = (heatmap - hmin) / (hmax - hmin)
    else:
        heatmap = np.zeros_like(heatmap)
    if target_size is not None:
        heatmap = cv2.resize(heatmap, (target_size[1], target_size[0]),
                            interpolation=cv2.INTER_LINEAR)
    return heatmap


def pred_to_numpy(pred):
    """将 [B, 1, H, W] 预测图转为 [H, W] numpy 数组。"""
    return pred[0, 0].cpu().numpy()


# ═══════════════════════════════════════════════════════════════════════
# 3. 图1：三阶段逐步细化可视化
# ═══════════════════════════════════════════════════════════════════════

# def plot_stage_visualization(samples, save_path, dpi=300):
#     """
#     生成论文级三阶段可视化图。
    
#     参数:
#         samples: list of dict，每个包含：
#             'image': [H, W, 3] 原始图像 (BGR → RGB)
#             'gt':    [H, W] 真实标注 (0/1)
#             'Y_coarse':  [H, W] 粗略预测
#             'Y_refined': [H, W] 细化预测
#             'Y_final':   [H, W] 最终预测
#     """
#     n = len(samples)
#     cols = 5  # Image, GT, Y_coarse, Y_refined, Y_final
#     col_titles = ['Image', 'GT', r'$Y_{\mathrm{coarse}}$ (Stage 1)',
#                   r'$Y_{\mathrm{refined}}$ (Stage 2)',
#                   r'$Y_{\mathrm{final}}$ (Stage 3)']
    
#     fig, axes = plt.subplots(n, cols, figsize=(cols * 2.5, n * 2.5))
#     if n == 1:
#         axes = axes.reshape(1, -1)
    
#     for i, sample in enumerate(samples):
#         # Image
#         axes[i, 0].imshow(sample['image'])
#         # GT
#         axes[i, 1].imshow(sample['gt'], cmap='gray', vmin=0, vmax=1)
#         # Y_coarse
#         axes[i, 2].imshow(sample['Y_coarse'], cmap='jet', vmin=0, vmax=1)
#         # Y_refined
#         axes[i, 3].imshow(sample['Y_refined'], cmap='jet', vmin=0, vmax=1)
#         # Y_final
#         axes[i, 4].imshow(sample['Y_final'], cmap='gray', vmin=0, vmax=1)
        
#         for j in range(cols):
#             axes[i, j].axis('off')
    
#     # 列标题
#     for j, title in enumerate(col_titles):
#         axes[0, j].set_title(title, fontsize=18, fontweight='bold', pad=8)
    
#     plt.tight_layout(pad=0.5)
#     fig.savefig(save_path + '.pdf', format='pdf', dpi=dpi, bbox_inches='tight')
#     fig.savefig(save_path + '.png', format='png', dpi=dpi, bbox_inches='tight')
#     plt.close(fig)
#     print(f"  ✓ 三阶段可视化已保存: {save_path}.pdf / .png")

def plot_stage_visualization(samples, save_path, dpi=300, fixed_width_inch=2.0):
    """
    生成论文级三阶段可视化图（采用绝对坐标布局，实现绝对等宽+绝对等距+保持长宽比）。
    
    Args:
        samples: list of dict，每个包含 'image', 'gt', 'Y_coarse', 'Y_refined', 'Y_final'
        save_path: 保存路径（不含后缀）
        dpi: 图片分辨率
        fixed_width_inch: 每个子图的固定宽度（英寸），默认2.0英寸
    """
    n_rows = len(samples)
    n_cols = 5  # Image, GT, Y_coarse, Y_refined, Y_final
    col_titles = ['Image', 'GT', r'$Y_{\mathrm{coarse}}$ (Stage 1)',
                  r'$Y_{\mathrm{refined}}$ (Stage 2)',
                  r'$Y_{\mathrm{final}}$ (Stage 3)']

    # --- 2. 预计算每行的宽高比与高度 ---
    aspect_ratios = []
    for sample in samples:
        img = sample['image']
        H, W = img.shape[:2]
        aspect_ratios.append(W / H)  # 宽高比
    
    # 每行的高度 = 固定宽度 / 宽高比 (保持原图比例)
    row_heights_inch = [fixed_width_inch / ar for ar in aspect_ratios]

    # --- 3. 计算画布总尺寸与间距 ---
    col_spacing_inch = 0.1   # 列间距（英寸）
    left_margin_inch = 0.2   # 左侧留白
    right_margin_inch = 0.2  # 右侧留白
    
    # 总宽度 = 所有列宽度 + 列间距 + 左右留白
    total_width = n_cols * fixed_width_inch + (n_cols - 1) * col_spacing_inch + left_margin_inch + right_margin_inch
    
    row_spacing_inch = 0.1   # 行间距（英寸）
    top_margin_inch = 0.6    # 顶部留白（给标题）
    bottom_margin_inch = 0.2 # 底部留白
    
    # 总高度 = 所有行高度 + 行间距 + 上下留白
    total_height = sum(row_heights_inch) + (n_rows - 1) * row_spacing_inch + top_margin_inch + bottom_margin_inch

    fig = plt.figure(figsize=(total_width, total_height), dpi=dpi)

    # --- 4. 核心逻辑：计算绝对坐标（转换为画布比例） ---
    col_w_ratio = fixed_width_inch / total_width
    col_spacing_ratio = col_spacing_inch / total_width
    left_margin_ratio = left_margin_inch / total_width

    # 计算每列的 left 起始位置
    col_lefts = []
    for j in range(n_cols):
        left = left_margin_ratio + j * (col_w_ratio + col_spacing_ratio)
        col_lefts.append(left)

    # --- 5. 遍历绘制每个子图 ---
    current_y = 1 - top_margin_inch / total_height  # 从顶部开始向下绘制

    for i, sample in enumerate(samples):
        # 当前行的高度比例
        row_h_inch = row_heights_inch[i]
        row_h_ratio = row_h_inch / total_height
        bottom = current_y - row_h_ratio  # 当前行的底部 y 坐标

        # 提取当前样本的图片数据
        images = [sample['image'], sample['gt'], sample['Y_coarse'], 
                  sample['Y_refined'], sample['Y_final']]
        cmaps = [None, 'gray', 'jet', 'jet', 'gray']
        v_ranges = [None, (0, 1), (0, 1), (0, 1), (0, 1)]

        for j in range(n_cols):
            # 使用 add_axes 手动创建子图，实现绝对定位
            ax = fig.add_axes([col_lefts[j], bottom, col_w_ratio, row_h_ratio])
            
            img_data = images[j]
            # 保持原始长宽比居中显示
            ax.imshow(img_data, cmap=cmaps[j], vmin=v_ranges[j][0] if v_ranges[j] else None, 
                      vmax=v_ranges[j][1] if v_ranges[j] else None, aspect='equal')
            ax.axis('off')
        
        # 更新 y 坐标，移动到下一行（减去当前行高和行间距）
        current_y = bottom - row_spacing_inch / total_height

    # --- 6. 添加列标题 ---
    for j, title in enumerate(col_titles):
        x_pos = col_lefts[j] + col_w_ratio / 2
        # 标题固定在顶部留白区域的下方
        fig.text(x_pos, 1 - top_margin_inch / total_height + 0.02, title, 
                ha='center', va='bottom', fontsize=18, fontweight='bold')

    # 7. 保存和关闭画布
    fig.savefig(save_path + '.pdf', format='pdf', dpi=dpi, pad_inches=0.1)
    fig.savefig(save_path + '.png', format='png', dpi=dpi, pad_inches=0.1)
    plt.close(fig)
    print(f"  ✓ 三阶段可视化已保存: {save_path}.pdf / .png")

# ═══════════════════════════════════════════════════════════════════════
# 4. 图2：CFZM 调制前后特征图可视化
# ═══════════════════════════════════════════════════════════════════════

# def plot_feature_visualization(samples, save_path, dpi=300):
#     """
#     生成论文级 CFZM 调制前后特征图对比。
    
#     参数:
#         samples: list of dict，每个包含：
#             'image': [H, W, 3] 原始图像
#             'gt':    [H, W] 真实标注
#             'G_heatmaps':      list of [H, W] × 4  调制前特征热力图
#             'G_prime_heatmaps': list of [H, W] × 4  调制后特征热力图
#             'attn_heatmap':    [H, W] 注意力权重热力图
#     """
#     n = len(samples)
#     # 布局：Image | GT | G1 G2 G3 G4 | Attn | G'1 G'2 G'3 G'4
#     cols = 11
#     col_titles = ['Image', 'GT',
#                   '$G_1$', '$G_2$', '$G_3$', '$G_4$',
#                   '$\\sigma(A)$',
#                   "$G'_1$", "$G'_2$", "$G'_3$", "$G'_4$"]
    
#     fig, axes = plt.subplots(n, cols, figsize=(cols * 1.6, n * 1.8), constrained_layout=True)
#     if n == 1:
#         axes = axes.reshape(1, -1)
    
#     for i, sample in enumerate(samples):
#         axes[i, 0].imshow(sample['image'])
#         axes[i, 1].imshow(sample['gt'], cmap='gray', vmin=0, vmax=1)
        
#         for j in range(4):
#             axes[i, 2+j].imshow(sample['G_heatmaps'][j], cmap='jet', vmin=0, vmax=1)
        
#         axes[i, 6].imshow(sample['attn_heatmap'], cmap='hot', vmin=0.5, vmax=0.75)
        
#         for j in range(4):
#             axes[i, 7+j].imshow(sample['G_prime_heatmaps'][j], cmap='jet', vmin=0, vmax=1)
        
#         for j in range(cols):
#             axes[i, j].axis('off')
    
#     # 列标题
#     for j, title in enumerate(col_titles):
#         axes[0, j].set_title(title, fontsize=14, fontweight='bold', pad=6)
    
#     # 添加分组标注
#     fig.text(0.32, 0.01, 'CAEM 输出（调制前）', ha='center', fontsize=18, 
#              style='italic', color='#1565C0')
#     fig.text(0.78, 0.01, 'CFZM 输出（调制后）', ha='center', fontsize=18,
#              style='italic', color='#C62828')
    
#     plt.tight_layout(pad=0.3, rect=[0, 0.03, 1, 1])
#     fig.savefig(save_path + '.pdf', format='pdf', dpi=dpi, bbox_inches='tight')
#     fig.savefig(save_path + '.png', format='png', dpi=dpi, bbox_inches='tight')
#     plt.close(fig)
#     print(f"  ✓ 特征图可视化已保存: {save_path}.pdf / .png")

def plot_feature_visualization(samples, save_path, dpi=300, fixed_width_inch=1.3):
    """
    生成论文级 CFZM 调制前后特征图对比（采用绝对坐标布局）。
    
    参数:
        samples: list of dict，每个包含：
            'image': [H, W, 3] 原始图像
            'gt':    [H, W] 真实标注
            'G_heatmaps':      list of [H, W] × 4  调制前特征热力图
            'G_prime_heatmaps': list of [H, W] × 4  调制后特征热力图
            'attn_heatmap':    [H, W] 注意力权重热力图
        fixed_width_inch: 每个子图的固定宽度（英寸），特征图通常可以比原图稍小一点
    """
    n_rows = len(samples)
    n_cols = 11  # Image, GT, G1-4, Attn, G'1-4
    col_titles = ['Image', 'GT',
                  '$G_1$', '$G_2$', '$G_3$', '$G_4$',
                  r'$\sigma(A)$',
                  "$G'_1$", "$G'_2$", "$G'_3$", "$G'_4$"]
    
    # 2. 预计算每行的宽高比与高度
    aspect_ratios = []
    for sample in samples:
        img = sample['image']
        H, W = img.shape[:2]
        aspect_ratios.append(W / H)
    
    # 每行的高度由固定宽度和宽高比决定
    row_heights_inch = [fixed_width_inch / ar for ar in aspect_ratios]

    # 3. 计算画布总尺寸与间距
    col_spacing_inch = 0.08   # 列间距（特征图较多，间距可以稍微紧凑一点）
    left_margin_inch = 0.2
    right_margin_inch = 0.2
    
    # 总宽度
    total_width = n_cols * fixed_width_inch + (n_cols - 1) * col_spacing_inch + left_margin_inch + right_margin_inch
    
    row_spacing_inch = 0.1
    top_margin_inch = 0.5
    bottom_margin_inch = 0.5 # 底部留白稍微大一点，给分组标注文字
    
    # 总高度
    total_height = sum(row_heights_inch) + (n_rows - 1) * row_spacing_inch + top_margin_inch + bottom_margin_inch

    fig = plt.figure(figsize=(total_width, total_height), dpi=dpi)

    # 4. 核心逻辑：计算绝对坐标
    col_w_ratio = fixed_width_inch / total_width
    col_spacing_ratio = col_spacing_inch / total_width
    left_margin_ratio = left_margin_inch / total_width

    # 计算每列的 left 起始位置
    col_lefts = []
    for j in range(n_cols):
        left = left_margin_ratio + j * (col_w_ratio + col_spacing_ratio)
        col_lefts.append(left)

    # 5. 遍历绘制每个子图
    current_y = 1 - top_margin_inch / total_height

    for i, sample in enumerate(samples):
        row_h_inch = row_heights_inch[i]
        row_h_ratio = row_h_inch / total_height
        bottom = current_y - row_h_ratio

        # 按照列顺序提取图片数据
        images = [sample['image']] + \
                 [sample['gt']] + \
                 sample['G_heatmaps'] + \
                 [sample['attn_heatmap']] + \
                 sample['G_prime_heatmaps']
        
        # 对应的颜色映射和数值范围
        cmaps = [None, 'gray'] + ['jet'] * 4 + ['hot'] + ['jet'] * 4
        v_ranges = [None, (0, 1)] + [(0, 1)] * 4 + [(0.5, 0.75)] + [(0, 1)] * 4

        for j in range(n_cols):
            ax = fig.add_axes([col_lefts[j], bottom, col_w_ratio, row_h_ratio])
            img_data = images[j]
            ax.imshow(img_data, cmap=cmaps[j], 
                      vmin=v_ranges[j][0] if v_ranges[j] else None, 
                      vmax=v_ranges[j][1] if v_ranges[j] else None, 
                      aspect='equal')
            ax.axis('off')
        
        # 移动到下一行
        current_y = bottom - row_spacing_inch / total_height

    # 6. 添加列标题
    for j, title in enumerate(col_titles):
        x_pos = col_lefts[j] + col_w_ratio / 2
        fig.text(x_pos, 1 - top_margin_inch / total_height + 0.01, title, 
                ha='center', va='bottom', fontsize=18, fontweight='bold')

    # 7. 添加底部的分组标注
    # 计算 CAEM 输出（第2到第5列，索引2-5）的中心位置
    caem_start_left = col_lefts[2]
    caem_end_left = col_lefts[5] + col_w_ratio
    caem_center_x = (caem_start_left + caem_end_left) / 2
    
    # 计算 CFZM 输出（第7到第10列，索引7-10）的中心位置
    cfzm_start_left = col_lefts[7]
    cfzm_end_left = col_lefts[10] + col_w_ratio
    cfzm_center_x = (cfzm_start_left + cfzm_end_left) / 2

    # 使用 fig.text 在绝对坐标位置添加文字
    fig.text(caem_center_x, 0.01, 'CAEM output (before modulation)', ha='center', va='bottom', 
             fontsize=18, style='italic', color='#1565C0')
    fig.text(cfzm_center_x, 0.01, 'CFZM output (after modulation)', ha='center', va='bottom', 
             fontsize=18, style='italic', color='#C62828')

    # 8. 保存和关闭画布
    fig.savefig(save_path + '.pdf', format='pdf', dpi=dpi, pad_inches=0.1)
    fig.savefig(save_path + '.png', format='png', dpi=dpi, pad_inches=0.1)
    plt.close(fig)
    print(f"  ✓ 特征图可视化已保存: {save_path}.pdf / .png")


# ═══════════════════════════════════════════════════════════════════════
# 5. 主函数
# ═══════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='E2Net 论文可视化脚本')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='模型权重路径')
    parser.add_argument('--test_root', type=str, 
                        default='../dataset/TestDataset/CAMO',
                        help='测试数据集路径（含 Image/ 和 GT/ 子目录）')
    parser.add_argument('--save_dir', type=str, default='paper_figures',
                        help='输出目录')
    parser.add_argument('--num_samples', type=int, default=6,
                        help='可视化样本数')
    parser.add_argument('--image_size', type=int, default=518,
                        help='输入图像尺寸')
    parser.add_argument('--encoder_size', type=str, default='base')
    parser.add_argument('--unified_channels', type=int, default=256)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    os.makedirs(args.save_dir, exist_ok=True)
    os.makedirs(os.path.join(args.save_dir, 'individual'), exist_ok=True)
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # ── 加载模型 ───────────────────────────────────────────────
    print("加载模型...")
    from E2Net_dinov2 import E2Net_DINOv2
    
    model = E2Net_DINOv2(
        encoder_size=args.encoder_size,
        freeze_encoder=True,
        unified_channels=args.unified_channels,
        adapter_at=[3, 6, 9, 11]  # Ours4 推荐配置
    )
    
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()
    print("✓ 模型加载完成")
    
    # ── 归一化参数 ─────────────────────────────────────────────
    mean = np.array([[[124.55, 118.90, 102.94]]])
    std  = np.array([[[56.77,  55.97,  57.50]]])
    
    # ── 收集样本 ───────────────────────────────────────────────
    img_dir = os.path.join(args.test_root, 'Image')
    gt_dir  = os.path.join(args.test_root, 'GT')
    
    img_names = sorted(os.listdir(img_dir))[:args.num_samples]
    
    stage_samples = []
    feature_samples = []
    
    print(f"处理 {len(img_names)} 个样本...")
    
    with torch.no_grad():
        for idx, name in enumerate(img_names):
            print(f"  [{idx+1}/{len(img_names)}] {name}")
            
            # 读取原图和 GT
            img_path = os.path.join(img_dir, name)
            gt_path  = os.path.join(gt_dir, 
                                    name.replace('.jpg', '.png'))
            
            img_raw = cv2.imread(img_path)
            if img_raw is None:
                print(f"    跳过：无法读取 {img_path}")
                continue
            
            H_orig, W_orig = img_raw.shape[:2]
            img_rgb = cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB)
            
            gt_raw = cv2.imread(gt_path, 0)
            if gt_raw is not None:
                gt_mask = (gt_raw.astype(np.float32) / 255.0)
            else:
                gt_mask = np.zeros((H_orig, W_orig), dtype=np.float32)
            
            # 预处理
            img_resized = cv2.resize(img_raw, (args.image_size, args.image_size),
                                    interpolation=cv2.INTER_LINEAR)
            img_norm = (img_resized.astype(np.float32) - mean) / std
            img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0)
            img_tensor = img_tensor.to(device, dtype=torch.float32)
            
            # 前向传播（含中间结果）
            results = forward_with_intermediates(model, img_tensor)
            
            # ── 收集三阶段可视化数据 ──────────────────────────
            y_coarse  = cv2.resize(pred_to_numpy(results['Y_coarse']),
                                   (W_orig, H_orig))
            y_refined = cv2.resize(pred_to_numpy(results['Y_refined']),
                                   (W_orig, H_orig))
            y_final   = cv2.resize(pred_to_numpy(results['Y_final']),
                                   (W_orig, H_orig))
            
            stage_samples.append({
                'image': img_rgb,
                'gt': gt_mask,
                'Y_coarse': y_coarse,
                'Y_refined': y_refined,
                'Y_final': y_final,
            })
            
            # ── 收集特征图可视化数据 ──────────────────────────
            target_hw = (H_orig, W_orig)
            
            G_heatmaps = [
                feature_to_heatmap(results['G_features'][j], target_hw)
                for j in range(4)
            ]
            G_prime_heatmaps = [
                feature_to_heatmap(results['G_prime_features'][j], target_hw)
                for j in range(4)
            ]
            attn_heatmap = cv2.resize(
                results['attention_weights'][0][0, 0].cpu().numpy(),
                (W_orig, H_orig), interpolation=cv2.INTER_LINEAR
            )
            
            feature_samples.append({
                'image': img_rgb,
                'gt': gt_mask,
                'G_heatmaps': G_heatmaps,
                'G_prime_heatmaps': G_prime_heatmaps,
                'attn_heatmap': attn_heatmap,
            })
    
    # ── 生成论文图 ─────────────────────────────────────────────
    print("\n生成论文可视化图...")
    
    plot_stage_visualization(
        stage_samples,
        os.path.join(args.save_dir, 'stage_visualization')
    )
    
    plot_feature_visualization(
        feature_samples,
        os.path.join(args.save_dir, 'feature_visualization')
    )
    
    print(f"\n✓ 全部完成！输出目录: {args.save_dir}/")
    print("  - stage_visualization.pdf    → 论文图：三阶段逐步细化")
    print("  - feature_visualization.pdf  → 论文图：CFZM 调制前后特征图")


if __name__ == '__main__':
    main()