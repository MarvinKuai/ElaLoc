#!/bin/bash
# Run evaluation on MomentSeeker or LongVALE dataset
# Usage:
#   bash run_eval.sh --dataset momentseeker [options]
#   bash run_eval.sh --dataset longvale   [options]
#
# Examples:
#   bash run_eval.sh --dataset momentseeker --gpus 0,1,2,3
#   bash run_eval.sh --dataset longvale --top_k 10 --batch_size 8
#   bash run_eval.sh --dataset momentseeker --model_path /path/to/model

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"

# Defaults
DATASET=""
MODEL_PATH="${PROJECT_ROOT}/models/Qwen3-VL-Embedding-2B"
GPUS="0,1,2,3"
BATCH_SIZE=16
NUM_WORKERS=8
TOP_K=10
SLIDE_STEP=1.0
NUM_LEFT_SHIFTS=3
NUM_RIGHT_SHIFTS=3

# Dataset-specific defaults
MOMENTSEEKER_DIR="${PROJECT_ROOT}/MomentSeeker/test_grounding"
MOMENTSEEKER_VIDEOS="${PROJECT_ROOT}/MomentSeeker/test_grounding/videos"
LONGVALE_ANNOTATIONS="${PROJECT_ROOT}/LongVALE/test_grounding/longvale-annotations-eval.json"
LONGVALE_VIDEOS="${PROJECT_ROOT}/LongVALE/test_grounding/video_test_1171"
OUTPUT_DIR="${PROJECT_ROOT}/output/embeddings"

usage() {
    echo "Usage: bash run_eval.sh --dataset <momentseeker|longvale> [options]"
    echo ""
    echo "Required:"
    echo "  --dataset          Dataset to evaluate: momentseeker or longvale"
    echo ""
    echo "Options:"
    echo "  --model_path       Model path (default: ${MODEL_PATH})"
    echo "  --gpus             GPU IDs (default: ${GPUS})"
    echo "  --batch_size       Batch size (default: ${BATCH_SIZE})"
    echo "  --num_workers      Data loading workers (default: ${NUM_WORKERS})"
    echo "  --top_k            Top-k candidates for Stage 2 (default: ${TOP_K})"
    echo "  --slide_step       Sliding window step in seconds (default: ${SLIDE_STEP})"
    echo "  --num_left_shifts  Number of left shifts (default: ${NUM_LEFT_SHIFTS})"
    echo "  --num_right_shifts Number of right shifts (default: ${NUM_RIGHT_SHIFTS})"
    echo "  --output_dir       Output directory (default: ${OUTPUT_DIR})"
    echo ""
    echo "MomentSeeker-specific:"
    echo "  --momentseeker_dir    Dataset directory (default: ${MOMENTSEEKER_DIR})"
    echo "  --momentseeker_videos Video directory (default: ${MOMENTSEEKER_VIDEOS})"
    echo ""
    echo "LongVALE-specific:"
    echo "  --longvale_annotations  Annotation file (default: ${LONGVALE_ANNOTATIONS})"
    echo "  --longvale_videos       Video directory (default: ${LONGVALE_VIDEOS})"
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)          DATASET="$2"; shift 2 ;;
        --model_path)       MODEL_PATH="$2"; shift 2 ;;
        --gpus)             GPUS="$2"; shift 2 ;;
        --batch_size)       BATCH_SIZE="$2"; shift 2 ;;
        --num_workers)      NUM_WORKERS="$2"; shift 2 ;;
        --top_k)            TOP_K="$2"; shift 2 ;;
        --slide_step)       SLIDE_STEP="$2"; shift 2 ;;
        --num_left_shifts)  NUM_LEFT_SHIFTS="$2"; shift 2 ;;
        --num_right_shifts) NUM_RIGHT_SHIFTS="$2"; shift 2 ;;
        --output_dir)       OUTPUT_DIR="$2"; shift 2 ;;
        --momentseeker_dir)    MOMENTSEEKER_DIR="$2"; shift 2 ;;
        --momentseeker_videos) MOMENTSEEKER_VIDEOS="$2"; shift 2 ;;
        --longvale_annotations) LONGVALE_ANNOTATIONS="$2"; shift 2 ;;
        --longvale_videos)      LONGVALE_VIDEOS="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1"; usage ;;
    esac
done

if [ -z "$DATASET" ]; then
    echo "Error: --dataset is required"
    usage
fi

COMMON_ARGS="--model_name_or_path ${MODEL_PATH} \
    --gpus ${GPUS} \
    --batch_size ${BATCH_SIZE} \
    --num_workers ${NUM_WORKERS} \
    --top_k ${TOP_K} \
    --slide_step ${SLIDE_STEP} \
    --num_left_shifts ${NUM_LEFT_SHIFTS} \
    --num_right_shifts ${NUM_RIGHT_SHIFTS} \
    --output_dir ${OUTPUT_DIR}"

case "$DATASET" in
    momentseeker)
        SCRIPT="${SCRIPT_DIR}/evaluate_momentseeker/ElaPrompt_momentseeker.py"
        if [ ! -f "$SCRIPT" ]; then
            echo "Error: Script not found: $SCRIPT"
            exit 1
        fi
        echo "============================================"
        echo "Evaluating on MomentSeeker dataset"
        echo "============================================"
        echo "Model:      ${MODEL_PATH}"
        echo "Dataset:    ${MOMENTSEEKER_DIR}"
        echo "Videos:     ${MOMENTSEEKER_VIDEOS}"
        echo "GPUs:       ${GPUS}"
        echo "Top-K:      ${TOP_K}"
        echo "Output:     ${OUTPUT_DIR}"
        echo "============================================"
        python "$SCRIPT" \
            --dataset_dir "${MOMENTSEEKER_DIR}" \
            --video_dir "${MOMENTSEEKER_VIDEOS}" \
            ${COMMON_ARGS}
        ;;
    longvale)
        SCRIPT="${SCRIPT_DIR}/evaluate_longvale/ElaPrompt_longvale.py"
        if [ ! -f "$SCRIPT" ]; then
            echo "Error: Script not found: $SCRIPT"
            exit 1
        fi
        echo "============================================"
        echo "Evaluating on LongVALE dataset"
        echo "============================================"
        echo "Model:       ${MODEL_PATH}"
        echo "Annotations: ${LONGVALE_ANNOTATIONS}"
        echo "Videos:      ${LONGVALE_VIDEOS}"
        echo "GPUs:        ${GPUS}"
        echo "Top-K:       ${TOP_K}"
        echo "Output:      ${OUTPUT_DIR}"
        echo "============================================"
        python "$SCRIPT" \
            --annotation_path "${LONGVALE_ANNOTATIONS}" \
            --video_dir "${LONGVALE_VIDEOS}" \
            ${COMMON_ARGS}
        ;;
    *)
        echo "Error: Unknown dataset '${DATASET}'. Choose 'momentseeker' or 'longvale'."
        usage
        ;;
esac
