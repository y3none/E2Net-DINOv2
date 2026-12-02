#!/bin/bash
# 测试 DINOv2 + FPN 基线，生成灰度概率图（供后续 eval）
# ⚠️ 运行前先在 test_with_dinov2.py 中把模型换成 DINOv2_FPN，且 adapter_at 与训练一致

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "============================================================"
echo "Testing DINOv2 + FPN baseline"
echo "============================================================"

CHECKPOINT="checkpoint/DINOv2_FPN_4adapter/E2Net_alpha_final.pth"
TEST_ROOT="../dataset/TestDataset"
SAVE_DIR="results/DINOv2_FPN_4adapter_final_grey"

TEST_DATASETS="CAMO COD10K CHAMELEON NC4K"
DEVICE="cuda"

python test_with_dinov2.py \
    --checkpoint $CHECKPOINT \
    --test_datasets $TEST_DATASETS \
    --test_root $TEST_ROOT \
    --save_dir $SAVE_DIR \
    --image_size 518 \
    --device $DEVICE

echo ""
echo "Done → results saved to: $SAVE_DIR"
