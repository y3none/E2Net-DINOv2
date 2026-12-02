#!/bin/bash
# 骨干归因基线：DINOv2 (冻结) + 朴素 FPN 解码器
# 与 train_alpha_newloss.sh 唯一区别：--lambda_aux 0（FPN 无中间阶段）+ 独立 checkpoint 目录
# ⚠️ 运行前先在 train_alpha_newloss.py 中把模型换成 DINOv2_FPN（见说明）

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "============================================================"
echo "Baseline: DINOv2 (frozen) + 朴素 FPN 解码器"
echo "============================================================"

DATAPATH="../dataset/TrainDataset"

BATCH_SIZE=4
EPOCHS=100
LR=0.0001
IMAGE_SIZE=518

ENCODER_SIZE="base"
UNIFIED_CHANNELS=256

LAMBDA_DICE=1.0
LAMBDA_BCE=1.0
LAMBDA_AUX=0.0        # ← FPN 无中间阶段，辅助损失归零

CHECKPOINT_DIR="checkpoint/DINOv2_FPN_4adapter"
SAVE_FREQ=10
DEVICE="cuda"

mkdir -p $CHECKPOINT_DIR

python train_alpha_newloss.py \
    --datapath          $DATAPATH          \
    --batch_size        $BATCH_SIZE        \
    --epochs            $EPOCHS            \
    --lr                $LR                \
    --image_size        $IMAGE_SIZE        \
    --encoder_size      $ENCODER_SIZE      \
    --unified_channels  $UNIFIED_CHANNELS  \
    --freeze_encoder                       \
    --lambda_dice       $LAMBDA_DICE       \
    --lambda_bce        $LAMBDA_BCE        \
    --lambda_aux        $LAMBDA_AUX        \
    --checkpoint_dir    $CHECKPOINT_DIR    \
    --save_freq         $SAVE_FREQ         \
    --device            $DEVICE

echo ""
echo "Done → ${CHECKPOINT_DIR}/E2Net_alpha_final.pth"
