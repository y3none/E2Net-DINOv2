#!/bin/bash
# ══════════════════════════════════════════════════════════════════════
# 三阶段流水线消融实验
# ══════════════════════════════════════════════════════════════════════
# 步骤 1: 用已有 checkpoint 生成三个阶段的预测图
# 步骤 2: 分别对三个阶段运行 eval.py 评估
#
# 使用方法：
#   bash test_three_stages.sh
# ══════════════════════════════════════════════════════════════════════

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# ── 配置（请根据实际路径修改）─────────────────────────────────────────
CHECKPOINT="checkpoint/E2Net_dinov2_alpha_18/E2Net_alpha_final.pth"
TEST_ROOT="../dataset/TestDataset"
SAVE_DIR="results/three_stages_ablation_final_grey"
IMAGE_SIZE=518
DEVICE="cuda"
TEST_DATASETS="CAMO COD10K CHAMELEON NC4K"

echo "============================================================"
echo "三阶段流水线消融实验"
echo "============================================================"
echo "Checkpoint : ${CHECKPOINT}"
echo "Save dir   : ${SAVE_DIR}"
echo ""

# ── 步骤 1：生成三个阶段的预测结果 ────────────────────────────────────
echo "[Step 1] 生成 Y_coarse / Y_refined / Y_final 预测图..."
python test_three_stages.py \
    --checkpoint    $CHECKPOINT    \
    --test_datasets $TEST_DATASETS \
    --test_root     $TEST_ROOT     \
    --save_dir      $SAVE_DIR      \
    --image_size    $IMAGE_SIZE    \
    --device        $DEVICE

echo ""
echo "[Step 1] Done."
echo ""

# ── 步骤 2：分别评估三个阶段 ──────────────────────────────────────────
echo "[Step 2] 评估各阶段指标..."
echo ""

for STAGE in stage1_coarse stage2_refined stage3_final; do
    PRED_ROOT="${SAVE_DIR}/${STAGE}"
    RECORD="${PRED_ROOT}/eval_record.txt"

    echo "────────────────────────────────────────────────────────"
    echo "评估: ${STAGE}"
    echo "  pred_root   : ${PRED_ROOT}"
    echo "  record_path : ${RECORD}"
    echo "────────────────────────────────────────────────────────"

    python ../eval.py \
        --model       "E2Net_${STAGE}" \
        --GT_root     "$TEST_ROOT"     \
        --pred_root   "$PRED_ROOT"     \
        --record_path "$RECORD"        \
        --BR 'on'

    echo ""
done

echo "============================================================"
echo "三阶段消融实验完成！"
echo ""
echo "评估结果："
for STAGE in stage1_coarse stage2_refined stage3_final; do
    RECORD="${SAVE_DIR}/${STAGE}/eval_record.txt"
    if [ -f "$RECORD" ]; then
        echo ""
        echo "── ${STAGE} ──"
        cat "$RECORD"
    fi
done
echo ""
echo "============================================================"
