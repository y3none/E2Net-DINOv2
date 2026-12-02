# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# 三阶段流水线消融测试脚本
# ========================
# 基于已训练的 E2Net checkpoint，同时保存三个阶段的预测结果：
#   - Y_coarse  (Stage 1: LFSM)
#   - Y_refined (Stage 2: CFZM)
#   - Y_final   (Stage 3: CCM)

# 用法：
#   python test_three_stages.py \
#       --checkpoint checkpoint/E2Net_dinov2_alpha_19/E2Net_alpha_best.pth \
#       --test_datasets CAMO COD10K CHAMELEON NC4K \
#       --test_root ../dataset/TestDataset \
#       --save_dir results/three_stages \
#       --image_size 518 \
#       --device cuda

# 之后分别对三个子目录运行 eval.py 即可获得消融数据：
#   python eval.py --model E2Net_Stage1 --GT_root ./dataset/TestDataset \
#       --pred_root results/three_stages/stage1_coarse --BR on
#   python eval.py --model E2Net_Stage2 --GT_root ./dataset/TestDataset \
#       --pred_root results/three_stages/stage2_refined --BR on
#   python eval.py --model E2Net_Stage3 --GT_root ./dataset/TestDataset \
#       --pred_root results/three_stages/stage3_final --BR on
# """

# import os
# import argparse
# import torch
# import numpy as np
# from PIL import Image
# from tqdm import tqdm
# import cv2
# from torch.utils.data import DataLoader

# from E2Net_dinov2 import E2Net_DINOv2
# from dataset import Data, Config


# def save_prediction(pred, save_path):
#     """将预测图（值域 0-1）保存为 PNG"""
#     pred = (pred * 255).astype(np.uint8)
#     Image.fromarray(pred).save(save_path)


# def test_three_stages(model, test_loader, save_dirs, device):
#     """
#     同时保存三个阶段的预测结果。

#     参数:
#         model: E2Net 模型
#         test_loader: 测试数据加载器
#         save_dirs: dict，键为 'coarse' / 'refined' / 'final'，值为保存路径
#         device: 运行设备
#     """
#     model.eval()

#     for d in save_dirs.values():
#         os.makedirs(d, exist_ok=True)

#     with torch.no_grad():
#         pbar = tqdm(test_loader, desc='Testing 3 stages')

#         for images, shapes, names in pbar:
#             images = images.to(device, dtype=torch.float32)

#             # 前向传播，获取三个阶段的输出
#             Y_coarse, Y_refined, Y_final = model(images)

#             # 逐张处理
#             for i in range(Y_final.size(0)):
#                 H, W = shapes[0][i].item(), shapes[1][i].item()
#                 name = names[i].replace('.jpg', '.png')

#                 for stage_key, stage_output in [
#                     ('coarse',  Y_coarse),
#                     ('refined', Y_refined),
#                     ('final',   Y_final),
#                 ]:
#                     pred = stage_output[i, 0].cpu().numpy()
#                     pred = cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR)
#                     pred = (pred > 0.5).astype(np.float32)
#                     save_prediction(pred, os.path.join(save_dirs[stage_key], name))

#     print("✓ Three-stage predictions saved.")


# def main():
#     parser = argparse.ArgumentParser(
#         description='三阶段流水线消融：保存 Y_coarse / Y_refined / Y_final'
#     )
#     parser.add_argument('--checkpoint', type=str, required=True)
#     parser.add_argument('--encoder_size', type=str, default='base')
#     parser.add_argument('--unified_channels', type=int, default=256)
#     parser.add_argument('--test_datasets', type=str, nargs='+',
#                         default=['CAMO', 'COD10K', 'CHAMELEON', 'NC4K'])
#     parser.add_argument('--test_root', type=str, default='../dataset/TestDataset')
#     parser.add_argument('--save_dir', type=str, default='results/three_stages')
#     parser.add_argument('--image_size', type=int, default=518)
#     parser.add_argument('--device', type=str, default='cuda')
#     args = parser.parse_args()

#     device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
#     print(f"Device: {device}")

#     # ── 加载模型 ──────────────────────────────────────────────────────
#     print("Loading E2Net...")
#     model = E2Net_DINOv2(
#         encoder_size=args.encoder_size,
#         freeze_encoder=True,
#         unified_channels=args.unified_channels,
#         adapter_at=[3, 6, 9, 11],
#     )
#     ckpt = torch.load(args.checkpoint, map_location=device)
#     model.load_state_dict(ckpt['model_state_dict'])
#     model = model.to(device)
#     model.eval()
#     print("✓ Model loaded")

#     # ── 三个阶段的保存根目录 ──────────────────────────────────────────
#     stage_roots = {
#         'coarse':  os.path.join(args.save_dir, 'stage1_coarse'),
#         'refined': os.path.join(args.save_dir, 'stage2_refined'),
#         'final':   os.path.join(args.save_dir, 'stage3_final'),
#     }

#     # ── 逐数据集测试 ─────────────────────────────────────────────────
#     for dataset_name in args.test_datasets:
#         print(f"\n{'='*60}")
#         print(f"Dataset: {dataset_name}")
#         print(f"{'='*60}")

#         test_path = os.path.join(args.test_root, dataset_name)
#         if not os.path.exists(test_path):
#             print(f"  ✗ {test_path} 不存在，跳过")
#             continue

#         cfg = Config(
#             datapath=test_path, mode='test',
#             snapshot=None, batch_size=1,
#             image_size=args.image_size,
#         )
#         test_data = Data(cfg, 'E2Net')
#         test_loader = DataLoader(
#             test_data, batch_size=1, shuffle=False,
#             num_workers=4, pin_memory=(device.type == 'cuda'),
#         )
#         print(f"  Samples: {len(test_data)}")

#         # 每个阶段在各数据集下的子目录
#         save_dirs = {
#             k: os.path.join(v, dataset_name)
#             for k, v in stage_roots.items()
#         }
#         test_three_stages(model, test_loader, save_dirs, device)

#     # ── 打印后续 eval 命令 ────────────────────────────────────────────
#     print("\n" + "="*60)
#     print("预测结果已保存，请依次运行以下命令进行评估：")
#     print("="*60)
#     for tag, root in stage_roots.items():
#         print(f"""
# python eval.py \\
#     --model  'E2Net_{tag}' \\
#     --GT_root  '{args.test_root}' \\
#     --pred_root '{root}' \\
#     --record_path '{root}/eval_record.txt' \\
#     --BR 'on'
# """)
#     print("Done!")


# if __name__ == '__main__':
#     main()


#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
三阶段流水线消融测试脚本
========================
基于已训练的 E2Net checkpoint，同时保存三个阶段的预测结果：
  - Y_coarse  (Stage 1: LFSM)
  - Y_refined (Stage 2: CFZM)
  - Y_final   (Stage 3: CCM)

【关键修复】
  三个阶段的预测图均保存为「连续灰度概率图」(0-255)，不再做 0.5 二值化。
  原因与 test_with_dinov2.py 相同：metrics.py / eval.py 的 max-F / max-E
  需在 256 个阈值上扫曲线，二值图会使曲线退化、系统性低估 maxEm/maxFm；
  且必须与主表口径一致。如确需二值图，加 --binary 显式开启。

用法：
  python test_three_stages.py \
      --checkpoint checkpoint/E2Net_dinov2_alpha_18/E2Net_alpha_best.pth \
      --test_datasets CAMO COD10K CHAMELEON NC4K \
      --test_root ../dataset/TestDataset \
      --save_dir results/three_stages \
      --image_size 518 \
      --device cuda

之后分别对三个子目录运行 eval.py 即可获得消融数据：
  python eval.py --model E2Net_Stage1 --GT_root ./dataset/TestDataset \
      --pred_root results/three_stages/stage1_coarse --BR on
  python eval.py --model E2Net_Stage2 --GT_root ./dataset/TestDataset \
      --pred_root results/three_stages/stage2_refined --BR on
  python eval.py --model E2Net_Stage3 --GT_root ./dataset/TestDataset \
      --pred_root results/three_stages/stage3_final --BR on
"""

import os
import argparse
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
import cv2
from torch.utils.data import DataLoader

from E2Net_dinov2 import E2Net_DINOv2
from dataset import Data, Config


def save_prediction(pred, save_path):
    """将预测图（值域 0-1）保存为 PNG（连续灰度）"""
    pred = (np.clip(pred, 0.0, 1.0) * 255).astype(np.uint8)
    Image.fromarray(pred).save(save_path)


def test_three_stages(model, test_loader, save_dirs, device, binary=False):
    """
    同时保存三个阶段的预测结果。

    参数:
        model: E2Net 模型
        test_loader: 测试数据加载器
        save_dirs: dict，键为 'coarse' / 'refined' / 'final'，值为保存路径
        device: 运行设备
        binary: 若 True 则按 0.5 阈值保存二值图（默认 False，保存连续灰度概率图）
    """
    model.eval()

    for d in save_dirs.values():
        os.makedirs(d, exist_ok=True)

    with torch.no_grad():
        pbar = tqdm(test_loader, desc='Testing 3 stages')

        for images, shapes, names in pbar:
            images = images.to(device, dtype=torch.float32)

            # 前向传播，获取三个阶段的输出（均已 Sigmoid，值域 [0,1]）
            Y_coarse, Y_refined, Y_final = model(images)

            # 逐张处理
            for i in range(Y_final.size(0)):
                H, W = shapes[0][i].item(), shapes[1][i].item()
                name = names[i].replace('.jpg', '.png')

                for stage_key, stage_output in [
                    ('coarse',  Y_coarse),
                    ('refined', Y_refined),
                    ('final',   Y_final),
                ]:
                    pred = stage_output[i, 0].cpu().numpy()
                    # 线性插值回原图尺寸，保持连续概率
                    pred = cv2.resize(pred, (W, H), interpolation=cv2.INTER_LINEAR)
                    # 默认保存连续灰度概率图；仅在显式要求时二值化
                    if binary:
                        pred = (pred > 0.5).astype(np.float32)
                    save_prediction(pred, os.path.join(save_dirs[stage_key], name))

    print(f"✓ Three-stage predictions saved.  [{'binary' if binary else 'grayscale prob'}]")


def main():
    parser = argparse.ArgumentParser(
        description='三阶段流水线消融：保存 Y_coarse / Y_refined / Y_final'
    )
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--encoder_size', type=str, default='base')
    parser.add_argument('--unified_channels', type=int, default=256)
    parser.add_argument('--test_datasets', type=str, nargs='+',
                        default=['CAMO', 'COD10K', 'CHAMELEON', 'NC4K'])
    parser.add_argument('--test_root', type=str, default='../dataset/TestDataset')
    parser.add_argument('--save_dir', type=str, default='results/three_stages')
    parser.add_argument('--image_size', type=int, default=518)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--binary', action='store_true',
                        help='保存二值图(阈值0.5)。默认关闭——评测务必用连续灰度图。')
    args = parser.parse_args()

    if args.binary:
        print("\n[!] --binary 已开启：将保存二值图，"
              "此模式不适用于 maxFm/maxEm/Sm/MAE 的标准评测。")

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ── 加载模型 ──────────────────────────────────────────────────────
    print("Loading E2Net...")
    model = E2Net_DINOv2(
        encoder_size=args.encoder_size,
        freeze_encoder=True,
        unified_channels=args.unified_channels,
        adapter_at=[3, 6, 9, 11],
    )
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(device)
    model.eval()
    print("✓ Model loaded")

    # ── 三个阶段的保存根目录 ──────────────────────────────────────────
    stage_roots = {
        'coarse':  os.path.join(args.save_dir, 'stage1_coarse'),
        'refined': os.path.join(args.save_dir, 'stage2_refined'),
        'final':   os.path.join(args.save_dir, 'stage3_final'),
    }

    # ── 逐数据集测试 ─────────────────────────────────────────────────
    for dataset_name in args.test_datasets:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*60}")

        test_path = os.path.join(args.test_root, dataset_name)
        if not os.path.exists(test_path):
            print(f"  ✗ {test_path} 不存在，跳过")
            continue

        cfg = Config(
            datapath=test_path, mode='test',
            snapshot=None, batch_size=1,
            image_size=args.image_size,
        )
        test_data = Data(cfg, 'E2Net')
        test_loader = DataLoader(
            test_data, batch_size=1, shuffle=False,
            num_workers=4, pin_memory=(device.type == 'cuda'),
        )
        print(f"  Samples: {len(test_data)}")

        # 每个阶段在各数据集下的子目录
        save_dirs = {
            k: os.path.join(v, dataset_name)
            for k, v in stage_roots.items()
        }
        test_three_stages(model, test_loader, save_dirs, device, binary=args.binary)

    # ── 打印后续 eval 命令 ────────────────────────────────────────────
    print("\n" + "="*60)
    print("预测结果已保存，请依次运行以下命令进行评估：")
    print("="*60)
    for tag, root in stage_roots.items():
        print(f"""
python eval.py \\
    --model  'E2Net_{tag}' \\
    --GT_root  '{args.test_root}' \\
    --pred_root '{root}' \\
    --record_path '{root}/eval_record.txt' \\
    --BR 'on'
""")
    print("Done!")


if __name__ == '__main__':
    main()