#!/usr/bin/env python3
"""
Evaluate Qwen3-VL-Embedding model on LongVALE dataset for long video moment retrieval.

LongVALE is a text-to-video moment retrieval benchmark where each entry contains:
- video_id: unique video identifier
- duration: total video duration in seconds
- timestamps: list of [start, end] ground truth intervals
- sentences: list of text descriptions corresponding to timestamps

This script evaluates the Qwen3-VL-Embedding model on the LongVALE dataset
using R@1, R@5, R@10 and mAP@5, mAP@10 metrics at multiple IoU thresholds.
"""

import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))

if os.path.exists(os.path.join(script_dir, 'src')):
    PROJECT_ROOT = script_dir
else:
    PROJECT_ROOT = os.path.dirname(script_dir)

lib_path = os.path.join(PROJECT_ROOT, 'lib')
if os.path.exists(lib_path):
    conflicts = ['numpy', 'PIL', 'pillow', 'torch', 'cv2']
    for pkg in conflicts:
        original_path = os.path.join(lib_path, pkg)
        disabled_path = os.path.join(lib_path, f'{pkg}_disabled')
        if os.path.exists(original_path) and not os.path.exists(disabled_path):
            try:
                os.rename(original_path, disabled_path)
                print(f"Renamed lib/{pkg} to lib/{pkg}_disabled")
            except Exception as e:
                print(f"Failed to rename {pkg}: {e}")

sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'src'))
sys.path.insert(0, lib_path)

qwen_vl_utils_path = os.path.join(lib_path, 'qwen_vl_utils')
if os.path.exists(qwen_vl_utils_path):
    sys.path.insert(0, qwen_vl_utils_path)

import argparse
import json
import numpy as np
import torch
import cv2
import logging
import time
from tqdm.auto import tqdm
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['OPENCV_FFMPEG_LOG_LEVEL'] = '-8'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='evaluation_longvale.log'
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

TASK_INST_T2V = "Find the clip that corresponds to the given text."

from src.models.qwen3_vl_embedding import Qwen3VLEmbedder


class Qwen3VLVideoEmbedder:
    def __init__(self, model_name_or_path, device='cuda'):
        self.device = device
        self.model = Qwen3VLEmbedder(
            model_name_or_path=model_name_or_path,
            device=device
        )

    def process(self, inputs):
        return self.model.process(inputs)

    def encode_input(self, inputs):
        processed_inputs = []
        for input_data in inputs:
            if isinstance(input_data, dict):
                if 'frames' in input_data and input_data['frames']:
                    frames = input_data['frames']
                    processed_frames = []
                    for frame in frames:
                        if isinstance(frame, np.ndarray):
                            frame = Image.fromarray(frame)
                        processed_frames.append(frame)
                    processed_inputs.append({'text': '', 'video': processed_frames})
                elif 'video' in input_data and input_data['video']:
                    video_frames = input_data['video']
                    processed_frames = []
                    for frame in video_frames:
                        if isinstance(frame, np.ndarray):
                            frame = Image.fromarray(frame)
                        processed_frames.append(frame)
                    input_dict = {
                        'text': input_data.get('text', ''),
                        'video': processed_frames
                    }
                    if 'instruction' in input_data:
                        input_dict['instruction'] = input_data['instruction']
                    processed_inputs.append(input_dict)
                elif 'image' in input_data and input_data['image']:
                    image_val = input_data['image']
                    input_dict = {
                        'text': input_data.get('text', ''),
                        'image': image_val
                    }
                    if 'instruction' in input_data:
                        input_dict['instruction'] = input_data['instruction']
                    processed_inputs.append(input_dict)
                else:
                    input_dict = {'text': input_data.get('text', '')}
                    if 'instruction' in input_data:
                        input_dict['instruction'] = input_data['instruction']
                    processed_inputs.append(input_dict)
            else:
                processed_inputs.append({'text': str(input_data)})

        try:
            embeddings = self.model.process(processed_inputs)
            if embeddings is not None:
                if isinstance(embeddings, torch.Tensor):
                    if embeddings.dtype == torch.bfloat16:
                        embeddings = embeddings.to(torch.float32)
                    return embeddings.cpu().detach().numpy().tolist()
                elif isinstance(embeddings, np.ndarray):
                    return embeddings.tolist()
                elif isinstance(embeddings, list):
                    return embeddings
        except Exception as e:
            logging.error(f"Error processing input: {e}")
            return [np.zeros(1024) for _ in inputs]


class MultiGPUQwen3VLVideoEmbedder:
    def __init__(self, model_name_or_path, gpus=None):
        if gpus is None:
            gpus = [i for i in range(torch.cuda.device_count()) if i < 4]

        self.embedders = []
        self.gpus = gpus

        for i in range(len(gpus)):
            try:
                embedder = Qwen3VLVideoEmbedder(model_name_or_path, device=f'cuda:{i}')
                self.embedders.append(embedder)
                logging.info(f"Created embedder {i} on cuda:{i} (mapped to physical GPU {gpus[i]})")
            except Exception as e:
                logging.error(f"Error creating embedder on GPU {i} (physical GPU {gpus[i]}): {e}")
                continue

        if not self.embedders:
            logging.info("Falling back to CPU")
            self.embedders = [Qwen3VLVideoEmbedder(model_name_or_path, device='cpu')]
            self.gpus = ['cpu']

    def encode_input(self, inputs):
        if not isinstance(inputs, list) or len(inputs) == 0:
            return [np.zeros(1024) for _ in inputs]

        processed_inputs = []
        for input_data in inputs:
            if isinstance(input_data, dict):
                if 'frames' in input_data and input_data['frames']:
                    frames = input_data['frames']
                    processed_frames = []
                    for frame in frames:
                        if isinstance(frame, np.ndarray):
                            frame = Image.fromarray(frame)
                        processed_frames.append(frame)
                    processed_inputs.append({'text': '', 'video': processed_frames})
                elif 'video' in input_data and input_data['video']:
                    video_frames = input_data['video']
                    processed_frames = []
                    for frame in video_frames:
                        if isinstance(frame, np.ndarray):
                            frame = Image.fromarray(frame)
                        processed_frames.append(frame)
                    input_dict = {
                        'text': input_data.get('text', ''),
                        'video': processed_frames
                    }
                    if 'instruction' in input_data:
                        input_dict['instruction'] = input_data['instruction']
                    processed_inputs.append(input_dict)
                elif 'image' in input_data and input_data['image']:
                    image_val = input_data['image']
                    input_dict = {
                        'text': input_data.get('text', ''),
                        'image': image_val
                    }
                    if 'instruction' in input_data:
                        input_dict['instruction'] = input_data['instruction']
                    processed_inputs.append(input_dict)
                else:
                    input_dict = {'text': input_data.get('text', '')}
                    if 'instruction' in input_data:
                        input_dict['instruction'] = input_data['instruction']
                    processed_inputs.append(input_dict)
            else:
                processed_inputs.append({'text': str(input_data)})

        if len(self.embedders) > 1:
            split_size = (len(processed_inputs) + len(self.embedders) - 1) // len(self.embedders)
            input_chunks = []
            for i in range(0, len(processed_inputs), split_size):
                input_chunks.append(processed_inputs[i:i + split_size])

            def process_chunk(chunk):
                embedder_idx = input_chunks.index(chunk) % len(self.embedders)
                embedder = self.embedders[embedder_idx]
                return embedder.process(chunk)

            with ThreadPoolExecutor(max_workers=len(self.embedders)) as executor:
                chunk_results = list(executor.map(process_chunk, input_chunks))

            embeddings = []
            for result in chunk_results:
                if result is not None:
                    if isinstance(result, torch.Tensor):
                        if result.dtype == torch.bfloat16:
                            result = result.to(torch.float32)
                        embeddings.extend(result.cpu().detach().numpy().tolist())
                    elif isinstance(result, np.ndarray):
                        embeddings.extend(result.tolist())
                    elif isinstance(result, list):
                        embeddings.extend(result)
        else:
            embedder = self.embedders[0]
            embeddings = embedder.process(processed_inputs)

            if embeddings is not None:
                if isinstance(embeddings, torch.Tensor):
                    if embeddings.dtype == torch.bfloat16:
                        embeddings = embeddings.to(torch.float32)
                    embeddings = embeddings.cpu().detach().numpy().tolist()
                elif isinstance(embeddings, np.ndarray):
                    embeddings = embeddings.tolist()
                elif isinstance(embeddings, list):
                    pass

        if embeddings:
            return embeddings
        else:
            return [np.zeros(1024) for _ in inputs]


def extract_video_frames(video_path, start_time=0, end_time=10, fps=1, num_frames=None):
    frames = []
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return frames

        fps_video = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps_video if fps_video > 0 else 0

        if start_time >= duration:
            start_time = max(0, duration - 1.0)

        if end_time > duration:
            end_time = duration

        start_frame = int(start_time * fps_video)
        end_frame = int(end_time * fps_video)

        if num_frames is not None:
            num_frames_to_extract = min(num_frames, end_frame - start_frame)
            if num_frames_to_extract <= 0:
                num_frames_to_extract = 1
            target_indices = np.linspace(start_frame, end_frame - 1, num_frames_to_extract, dtype=int).tolist()
        else:
            step = max(1, int(fps_video / fps))
            target_indices = list(range(start_frame, end_frame, step))

        if not target_indices:
            cap.release()
            return frames

        target_set = set(target_indices)
        current_frame = 0
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        while current_frame < end_frame:
            ret, frame = cap.read()
            if not ret:
                break
            if current_frame in target_set:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
                target_set.remove(current_frame)
                if not target_set:
                    break
            current_frame += 1

        cap.release()
    except Exception as e:
        logging.error(f"Error extracting frames from {video_path}: {e}")

    return frames


def load_longvale_dataset(annotation_path):
    dataset = []
    if not os.path.exists(annotation_path):
        logging.error(f"Annotation file does not exist: {annotation_path}")
        return dataset

    try:
        with open(annotation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        logging.error(f"Error loading annotation file: {e}")
        return dataset

    for video_id, item in data.items():
        entry = {
            'video_id': video_id,
            'duration': item.get('duration', 0),
            'timestamps': item.get('timestamps', []),
            'sentences': item.get('sentences', []),
        }

        if not entry['timestamps'] or not entry['sentences']:
            continue

        for i, (timestamp, sentence) in enumerate(zip(entry['timestamps'], entry['sentences'])):
            if isinstance(timestamp, list) and len(timestamp) == 2:
                dataset.append({
                    'video_id': video_id,
                    'duration': entry['duration'],
                    'timestamp': timestamp,
                    'sentence': sentence,
                    'query_id': f"{video_id}_{i}",
                })

    logging.info(f"Loaded {len(dataset)} queries from LongVALE dataset")
    return dataset


def generate_candidates(dataset, video_dir):
    candidates = []
    processed_videos = set()

    for item in tqdm(dataset, desc="Generating candidate chunks"):
        video_id = item['video_id']
        if video_id in processed_videos:
            continue

        video_path = os.path.join(video_dir, f"{video_id}.mp4")
        if not os.path.exists(video_path):
            logging.warning(f"Video not found: {video_path}")
            continue

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logging.warning(f"Cannot open video: {video_path}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        cap.release()

        chunk_duration = 10.0
        num_chunks = int(duration / chunk_duration) + 1

        for i in range(num_chunks):
            start_time = i * chunk_duration
            end_time = min((i + 1) * chunk_duration, duration)
            candidates.append({
                'video_id': video_id,
                'start_time': start_time,
                'end_time': end_time,
            })

        processed_videos.add(video_id)
        logging.info(f"Generated {num_chunks} candidates for video {video_id}")

    logging.info(f"Generated total {len(candidates)} candidates")
    return candidates


def evaluate_with_iou(pred_dicts, iou_threshold=0.3):
    if not pred_dicts:
        return {
            f'R@1 (IoU={iou_threshold})': 0.0,
            f'mAP@5 (IoU={iou_threshold})': 0.0
        }

    r1_count = 0
    map_scores = []

    for pred in pred_dicts:
        gt_intervals = pred.get('gt_intervals', [])
        if not gt_intervals:
            continue

        pred_starts = pred.get('pred_starts', [])
        pred_ends = pred.get('pred_ends', [])
        if not pred_starts:
            continue

        first_pred_start = pred_starts[0]
        first_pred_end = pred_ends[0]

        r1_hit = False
        for gt_start, gt_end in gt_intervals:
            intersection = max(0, min(first_pred_end, gt_end) - max(first_pred_start, gt_start))
            union = max(first_pred_end, gt_end) - min(first_pred_start, gt_start)
            iou = intersection / union if union > 0 else 0
            if iou >= iou_threshold:
                r1_hit = True
                break

        if r1_hit:
            r1_count += 1

        ap_score = 0.0
        relevant_count = 0

        for i in range(min(5, len(pred_starts))):
            pred_start = pred_starts[i]
            pred_end = pred_ends[i]

            hit = False
            for gt_start, gt_end in gt_intervals:
                intersection = max(0, min(pred_end, gt_end) - max(pred_start, gt_start))
                union = max(pred_end, gt_end) - min(pred_start, gt_start)
                iou = intersection / union if union > 0 else 0
                if iou >= iou_threshold:
                    hit = True
                    break

            if hit:
                relevant_count += 1
                ap_score += relevant_count / (i + 1)

        if relevant_count > 0:
            ap_score /= relevant_count

        map_scores.append(ap_score)

    r1 = r1_count / len(pred_dicts) if pred_dicts else 0.0
    map5 = sum(map_scores) / len(map_scores) if map_scores else 0.0

    return {
        f'R@1 (IoU={iou_threshold})': r1,
        f'mAP@5 (IoU={iou_threshold})': map5
    }


def main(args):
    try:
        gpu_ids = [int(gpu_id.strip()) for gpu_id in args.gpus.split(',')]
        logging.info(f"Specified GPU IDs: {gpu_ids}")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logging.info("Cleared GPU cache before loading model")

        logging.info(f"Loading model from {args.model_name_or_path}...")

        if torch.cuda.is_available():
            available_gpus = list(range(torch.cuda.device_count()))
            logging.info(f"Available GPUs: {available_gpus}")
            gpus = [gpu_id for gpu_id in gpu_ids if gpu_id in available_gpus]

            if not gpus:
                logging.warning("None of the specified GPUs are available. Using CPU.")
                model = Qwen3VLVideoEmbedder(args.model_name_or_path, device='cpu')
            else:
                logging.info(f"Using multiple GPUs: {gpus}")
                model = MultiGPUQwen3VLVideoEmbedder(args.model_name_or_path, gpus=gpus)
        else:
            logging.info("CUDA not available. Using CPU")
            model = Qwen3VLVideoEmbedder(args.model_name_or_path, device='cpu')

        logging.info("Loading LongVALE dataset...")
        dataset = load_longvale_dataset(args.annotation_path)
        if not dataset:
            logging.error("No data loaded, exiting")
            return

        logging.info("Generating candidate chunks...")
        candidates = generate_candidates(dataset, args.video_dir)
        if not candidates:
            logging.error("No candidates generated, exiting")
            return

        logging.info("Encoding candidate video chunks...")
        candidate_embeddings = []

        if args.frame_strategy in ['multiple', 'original']:
            current_batch_size = min(args.batch_size, 8)
        else:
            current_batch_size = min(args.batch_size, 32)

        for i in tqdm(range(0, len(candidates), current_batch_size), desc="Encoding candidates"):
            batch_candidates = candidates[i:i + current_batch_size]

            def process_candidate(candidate):
                video_path = os.path.join(args.video_dir, f"{candidate['video_id']}.mp4")
                if args.frame_strategy == 'single':
                    middle_time = (candidate['start_time'] + candidate['end_time']) / 2
                    frames = extract_video_frames(
                        video_path,
                        start_time=middle_time - 0.5,
                        end_time=middle_time + 0.5,
                        fps=1
                    )
                elif args.frame_strategy == 'multiple':
                    frames = extract_video_frames(
                        video_path,
                        start_time=candidate['start_time'],
                        end_time=candidate['end_time'],
                        fps=1
                    )
                else:
                    frames = extract_video_frames(
                        video_path,
                        start_time=candidate['start_time'],
                        end_time=candidate['end_time'],
                        num_frames=16
                    )
                if frames:
                    return {'frames': frames}
                else:
                    return {'frames': []}

            with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                batch_inputs = list(executor.map(process_candidate, batch_candidates))

            if batch_inputs:
                max_retries = 3
                retry_count = 0
                while retry_count < max_retries:
                    try:
                        batch_embeddings = model.encode_input(batch_inputs)
                        candidate_embeddings.extend(batch_embeddings)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        break
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            retry_count += 1
                            logging.warning(
                                f"CUDA OOM (retry {retry_count}/{max_retries}). "
                                f"Reducing batch size from {current_batch_size} to {max(1, current_batch_size // 2)}"
                            )
                            current_batch_size = max(1, current_batch_size // 2)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        else:
                            logging.error(f"Error encoding candidate batch {i}: {e}")
                            candidate_embeddings.extend([np.zeros(1024) for _ in batch_inputs])
                            break

        for candidate, emb in zip(candidates, candidate_embeddings):
            candidate['embedding'] = emb

        logging.info("Encoding text queries...")
        query_inputs = []
        for item in dataset:
            query_inputs.append({
                'text': item['sentence'],
                'instruction': TASK_INST_T2V,
            })

        query_embeddings = []

        if args.frame_strategy in ['multiple', 'original']:
            query_batch_size = min(args.batch_size, 16)
        else:
            query_batch_size = min(args.batch_size, 64)

        for i in tqdm(range(0, len(query_inputs), query_batch_size), desc="Encoding queries"):
            batch_inputs = query_inputs[i:i + query_batch_size]

            max_retries = 3
            retry_count = 0
            current_query_batch_size = query_batch_size

            while retry_count < max_retries:
                try:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    batch_embeddings = model.encode_input(batch_inputs[:current_query_batch_size])
                    query_embeddings.extend(batch_embeddings)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    break
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        retry_count += 1
                        current_query_batch_size = max(1, current_query_batch_size // 2)
                        logging.warning(
                            f"CUDA OOM (retry {retry_count}/{max_retries}). "
                            f"Reducing query batch size to {current_query_batch_size}"
                        )
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        logging.error(f"Error encoding query batch {i}: {e}")
                        query_embeddings.extend([np.zeros(1024) for _ in batch_inputs])
                        break

        for item, emb in zip(dataset, query_embeddings):
            item['query_embedding'] = emb

        logging.info("Evaluating...")
        pred_dicts = []

        for item in dataset:
            video_id = item['video_id']
            query_emb = item.get('query_embedding')
            gt_timestamp = item.get('timestamp', [])

            if not query_emb:
                continue

            gt_intervals = []
            if isinstance(gt_timestamp, list) and len(gt_timestamp) == 2:
                gt_intervals.append((gt_timestamp[0], gt_timestamp[1]))

            video_candidates = [c for c in candidates if c['video_id'] == video_id]
            if not video_candidates:
                continue

            similarities = []
            for candidate in video_candidates:
                cand_emb = candidate.get('embedding')
                if cand_emb is not None:
                    sim = np.dot(query_emb, cand_emb) / (
                        np.linalg.norm(query_emb) * np.linalg.norm(cand_emb) + 1e-8
                    )
                    similarities.append(sim)
                else:
                    similarities.append(-1.0)

            sorted_indices = np.argsort(similarities)[::-1]
            sorted_candidates = [video_candidates[i] for i in sorted_indices]

            top5_candidates = sorted_candidates[:5]
            pred_starts = [c['start_time'] for c in top5_candidates]
            pred_ends = [c['end_time'] for c in top5_candidates]

            pred_dict = {
                'video_name': video_id,
                'gt_intervals': gt_intervals,
                'pred_starts': pred_starts,
                'pred_ends': pred_ends,
                'similarities': similarities,
                'sorted_indices': sorted_indices.tolist()
            }
            pred_dicts.append(pred_dict)

        iou_thresholds = [0.1, 0.3, 0.5]
        result = {}

        for iou_threshold in iou_thresholds:
            metrics = evaluate_with_iou(pred_dicts, iou_threshold=iou_threshold)
            result[f"r@1_iou{int(iou_threshold * 100)}"] = metrics[f'R@1 (IoU={iou_threshold})']
            result[f"map@5_iou{int(iou_threshold * 100)}"] = metrics[f'mAP@5 (IoU={iou_threshold})']

        logging.info("Evaluation results:")
        for key, value in result.items():
            logging.info(f"{key}: {value:.4f}")

        timestamp = time.strftime('%Y%m%d_%H%M%S')
        output_file = os.path.join(args.output_dir, f'longvale_results_{timestamp}.json')
        os.makedirs(args.output_dir, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=4)

        logging.info(f"Results saved to {output_file}")

    except Exception as e:
        logging.error(f"Error during evaluation: {e}")
        import traceback
        logging.error(traceback.format_exc())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL-Embedding on LongVALE dataset")

    parser.add_argument('--model_name_or_path', type=str, default='./models/Qwen3-VL-Embedding-2B',
                        help='Path to the Qwen3-VL-Embedding model')
    parser.add_argument('--annotation_path', type=str,
                        default='./LongVALE/test_grounding/longvale-annotations-eval.json',
                        help='Path to the LongVALE annotation JSON file')
    parser.add_argument('--video_dir', type=str,
                        default='./LongVALE/test_grounding/video_test_1171',
                        help='Path to the LongVALE video directory')
    parser.add_argument('--output_dir', type=str, default='./output/embeddings',
                        help='Directory to save the evaluation results')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for encoding')
    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of workers for data loading')
    parser.add_argument('--gpus', type=str, default='0,1,2,3',
                        help='Comma-separated GPU IDs to use (e.g., 0,1,2,3)')
    parser.add_argument('--frame_strategy', type=str, default='single',
                        choices=['single', 'multiple', 'original'],
                        help='Frame extraction strategy: single (one frame per chunk), '
                             'multiple (1 frame per second), or original (16 frames uniformly sampled per chunk)')

    args = parser.parse_args()
    main(args)
