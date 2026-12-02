#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
骨干归因基线：DINOv2 (冻结) + 朴素 Semantic-FPN 解码器
=====================================================
目的：隔离“骨干 DINOv2 的贡献” vs “CAEM+LFSM+CFZM+CCM 四个自定义模块的贡献”。

设计原则（保证审稿人认可其公平性）：
  - 编码器与你的主模型完全一致：同一个冻结的 DINOv2 + 同一套投影金字塔
    （直接复用 dinov2_encoder_v4.DINOv2Encoder，连 adapter_at 都可传相同值）
  - 仅把 CAEM / LFSM / CFZM / CCM 四个模块整体替换为一个标准 Semantic-FPN 头
  - FPN 头是分割领域公认的通用解码器（Kirillov et al., Panoptic FPN, CVPR2019），
    非 COD 专用、无搜索-识别等与本文创新重叠的设计 —— 这正是“朴素对照”的要义

与主模型的接口兼容：
  - forward 返回 (Y, Y, Y)，与 E2Net_DINOv2 的 (Y_coarse, Y_refined, Y_final) 同形
  - 因此可直接沿用 train_alpha_newloss.py / test_*.py，无需改训练/测试代码
  - 训练时请加 --lambda_aux 0，使辅助损失归零（FPN 只有单一输出，无中间阶段）

用法：
  1) 训练：把 train_alpha_newloss.py 里
        from E2Net_dinov2 import E2Net_DINOv2
        model = E2Net_DINOv2(...)
     换成
        from fpn_baseline import DINOv2_FPN
        model = DINOv2_FPN(encoder_size='base', freeze_encoder=True,
                           unified_channels=256, adapter_at=[])   # 无适配器对照
     并在命令行加 --lambda_aux 0
  2) 若想公平对比“有适配器”版本，再跑一次 adapter_at=[3,6,9,11]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dinov2_encoder_v4 import DINOv2Encoder


class FPNDecoder(nn.Module):
    """标准 Semantic-FPN 解码头。

    输入：四级特征金字塔 [F1, F2, F3, F4]
        通道 = in_channels（如 [192, 384, 768, 768]）
        步幅 = {1/4, 1/8, 1/16, 1/32}
    输出：单通道显著性图 [B, 1, H, W]（Sigmoid，值域 [0,1]）
    """

    def __init__(self, in_channels, fpn_channels: int = 256):
        super().__init__()
        assert len(in_channels) == 4, "需要 4 级金字塔特征"

        # ── 横向连接：1×1 conv 统一到 fpn_channels ────────────────────────
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, fpn_channels, kernel_size=1) for c in in_channels
        ])

        # ── 自顶向下融合后的 3×3 平滑 ──────────────────────────────────────
        self.smooth = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(fpn_channels),
                nn.ReLU(inplace=True),
            ) for _ in range(4)
        ])

        # ── 语义分支：每级各 1 个 3×3 conv，上采样到 1/4 后逐元素求和 ──────
        self.seg = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(fpn_channels),
                nn.ReLU(inplace=True),
            ) for _ in range(4)
        ])

        # ── 预测头 ─────────────────────────────────────────────────────────
        self.pred = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(fpn_channels // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_channels // 2, 1, kernel_size=1),
        )

    def forward(self, features):
        f1, f2, f3, f4 = features  # 1/4, 1/8, 1/16, 1/32

        # 横向 1×1
        c1 = self.lateral[0](f1)
        c2 = self.lateral[1](f2)
        c3 = self.lateral[2](f3)
        c4 = self.lateral[3](f4)

        # 自顶向下（nearest 上采样 + 相加），随后 3×3 平滑
        p4 = self.smooth[3](c4)
        p3 = self.smooth[2](c3 + F.interpolate(p4, size=c3.shape[-2:], mode='nearest'))
        p2 = self.smooth[1](c2 + F.interpolate(p3, size=c2.shape[-2:], mode='nearest'))
        p1 = self.smooth[0](c1 + F.interpolate(p2, size=c1.shape[-2:], mode='nearest'))

        # 语义分支：各级统一上采样到 1/4 分辨率后逐元素相加
        target = p1.shape[-2:]
        s = self.seg[0](p1)
        for seg_conv, p in zip(self.seg[1:], [p2, p3, p4]):
            s = s + F.interpolate(seg_conv(p), size=target, mode='bilinear', align_corners=False)

        logit = self.pred(s)  # [B, 1, H/4, W/4]
        return logit


class DINOv2_FPN(nn.Module):
    """DINOv2 (冻结) + 朴素 FPN 解码器。构造签名与 E2Net_DINOv2 对齐。"""

    def __init__(
        self,
        encoder_size: str = 'base',
        freeze_encoder: bool = True,
        unified_channels: int = 256,
        adapter_at=None,          # 传 [] 得到无适配器对照；传 [3,6,9,11] 得到稀疏适配器对照
        adapter_reduction: int = 4,
        adapter_scale: float = 1e-3,
    ):
        super().__init__()
        if adapter_at is None:
            adapter_at = []

        self.encoder = DINOv2Encoder(
            model_size        = encoder_size,
            freeze            = freeze_encoder,
            pretrained        = True,
            adapter_at        = adapter_at,
            adapter_reduction = adapter_reduction,
            adapter_scale     = adapter_scale,
        )
        self.decoder = FPNDecoder(
            in_channels=self.encoder.out_channels,
            fpn_channels=unified_channels,
        )

    def forward(self, x):
        H, W = x.shape[-2:]
        features = self.encoder(x)          # [F1, F2, F3, F4]
        logit = self.decoder(features)      # [B, 1, H/4, W/4]
        logit = F.interpolate(logit, size=(H, W), mode='bilinear', align_corners=False)
        y = torch.sigmoid(logit)

        # 返回三元组以兼容现有 train/test 脚本；训练时用 --lambda_aux 0 使辅助项归零
        return y, y, y


if __name__ == '__main__':
    # 快速自检 + 参数量对比
    m = DINOv2_FPN(encoder_size='base', freeze_encoder=True,
                   unified_channels=256, adapter_at=[])
    x = torch.randn(1, 3, 518, 518)
    ys = m(x)
    print('output shapes :', [t.shape for t in ys])
    total     = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    print(f'Params — Total:{total:,}  Trainable:{trainable:,}  Frozen:{total-trainable:,}')