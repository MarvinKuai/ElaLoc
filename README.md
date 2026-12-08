<div align="center">

# 🔍 ElaLoc

**From Rigid Temporal Quantization to Elastic Localization: Training-Free Moment Retrieval in Long Videos**

A training-free coarse-to-fine pipeline for long video moment retrieval evaluation on MomentSeeker and LongVALE benchmarks

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

## 📁 Project Structure

```
ElaLoc/
├── src/                                    
│   └── models/qwen3_vl_embedding.py        # Qwen3-VL-Embedding model wrapper
├── evaluate_momentseeker/                  # MomentSeeker evaluation scripts
│   ├── ElaPrompt_momentseeker.py           # Main script (merge+slide+trim)
│   ├── ElaPrompt_momentseeker_10f.py       # Variant: 10 frames in Stage 2
│   ├── TopNtrim.py                         # Variant: top-N* Kadane trimming
│   ├── baseline.py                         # Baseline script
│   └── qwen3_embedding_momentseeker.py     
├── evaluate_longvale/                      # LongVALE evaluation scripts
│   ├── ElaPrompt_longvale.py               # Main script (merge+slide+trim)
│   └── qwen3_embedding_longvale.py         
├── run_eval.sh                             # Unified launch script
├── requirements.txt                        # Python dependencies
└── output/embeddings/                      # Evaluation results
```

> ⚠️ **Note**: Model weights (`models/`), datasets (`MomentSeeker/`, `LongVALE/`), and vendored libraries (`lib/`) are not included in the repository. See below for download instructions.

---

## 🛠️ Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Core dependencies: `torch`, `transformers`, `qwen-vl-utils`, `opencv-python`, `accelerate`

### 2. Download Model Weights

Download [Qwen3-VL-Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B) from HuggingFace:

```bash
# Option 1: huggingface-cli
huggingface-cli download Qwen/Qwen3-VL-Embedding-2B --local-dir models/Qwen3-VL-Embedding-2B

# Option 2: git lfs
git lfs install
git clone https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B models/Qwen3-VL-Embedding-2B
```

### 3. Prepare Datasets

Place the datasets in the project root directory:

```
ElaLoc/
├── MomentSeeker/test_grounding/        # MomentSeeker dataset
│   ├── videos/                         # Video files
│   └── *.json                          # Annotation files
└── LongVALE/test_grounding/            # LongVALE dataset
    ├── video_test_1171/                # Video files
    └── longvale-annotations-eval.json  # Annotation file
```

---

## 🚀 Quick Start

Use the unified launch script with the desired dataset:

```bash
# Evaluate on MomentSeeker
bash run_eval.sh --dataset momentseeker

# Evaluate on LongVALE
bash run_eval.sh --dataset longvale
```

### Custom Arguments

```bash
bash run_eval.sh --dataset momentseeker --gpus 0,1 --top_k 15 --batch_size 8
bash run_eval.sh --dataset longvale --model_path /path/to/model --slide_step 2.0
```

### Full Argument Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset` | *(required)* | Dataset: `momentseeker` or `longvale` |
| `--model_path` | `models/Qwen3-VL-Embedding-2B` | Model path |
| `--gpus` | `0,1,2,3` | GPU IDs to use (comma-separated) |
| `--batch_size` | 16 | Encoding batch size |
| `--num_workers` | 8 | Parallel threads for frame extraction |
| `--top_k` | 10 | Number of candidates from Stage 1 |
| `--slide_step` | 1.0 | Sliding window step size (seconds) |
| `--num_left_shifts` | 3 | Number of left shifts |
| `--num_right_shifts` | 3 | Number of right shifts |

### Run Python Scripts Directly

```bash
# MomentSeeker
python evaluate_momentseeker/ElaPrompt_momentseeker.py \
    --model_name_or_path models/Qwen3-VL-Embedding-2B \
    --dataset_dir MomentSeeker/test_grounding \
    --video_dir MomentSeeker/test_grounding/videos \
    --gpus 0,1

# LongVALE
python evaluate_longvale/ElaPrompt_longvale.py \
    --model_name_or_path models/Qwen3-VL-Embedding-2B \
    --annotation_path LongVALE/test_grounding/longvale-annotations-eval.json \
    --video_dir LongVALE/test_grounding/video_test_1171 \
    --gpus 0,1
```
---

## 🧪 Evaluation Variants

### 10-Frame Variant (10 frames instead of 16 in Stage 2)

```bash
python evaluate_momentseeker/ElaPrompt_momentseeker_10f.py --gpus 0,1,2,3
```

### Top-N* Trimming Variant (Kadane trimming on top-N* predictions)

```bash
python evaluate_momentseeker/TopNtrim.py --num_trim 1   # top-1 trimming
python evaluate_momentseeker/TopNtrim.py --num_trim 3   # top-3 trimming
python evaluate_momentseeker/TopNtrim.py --num_trim 5   # top-5 trimming
```

---

## 📤 Output

Evaluation results are saved in `output/embeddings/`, including:
- Evaluation metrics in JSON format (R@1, mAP@5, etc.)
- Log files in each evaluation script directory (`evaluation_*.log`)

Metrics are also printed to the terminal upon completion.

---

## 🙏 Acknowledgements

- [Qwen3-VL-Embedding](https://github.com/QwenLM/Qwen3-VL-Embedding) ([ModelScope](https://www.modelscope.cn/models/qwen/Qwen3-VL-Embedding-2B)) — Vision-language embedding model
- [MomentSeeker](https://github.com/yhy-2000/MomentSeeker) — Long video moment retrieval benchmark
- [LongVALE](https://github.com/ttgeng233/LongVALE) — Long video moment retrieval benchmark
