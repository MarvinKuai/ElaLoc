#!/usr/bin/env python3
"""
Evaluate Qwen3-VL-Embedding model on MomentSeeker dataset for long video moment retrieval
using a two-stage approach with merge + sliding window + trim.

Pipeline:
1. Stage 1: 10s chunks, 1 frame per chunk, select top-10
2. Stage 2a: Encode original top-10 with 16 frames
3. Stage 2b: Merge consecutive chunks, encode merged, combine original + merged
4. Stage 2c: Sliding window on combined candidates, re-rank
5. Stage 2d: Trim (Kadane) on top-N predictions (configurable via --num_trim)
6. Evaluate with IoU

Variant: Trim operation applies to top-N predictions instead of only top-1.

Metrics: R@1 (IoU=0.3) and mAP@5
"""

import os
import sys
import argparse
import json
import numpy as np
import torch
import cv2
import logging
import time
import psutil
from tqdm.auto import tqdm

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'evaluation_two_stage_merge_slide_trim_topNtrim.log')
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

TASK_INST_QRY_TEXT = "Find the clip that corresponds to the given text."
TASK_INST_QRY_IMG = "Select the video clip that aligns with the given text and image."
TASK_INST_QRY_VIDEO = "Find the clip that corresponds to the given sentence and video segment."

_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)
sys.path.insert(0, os.path.join(_project_root, 'src'))
sys.path.insert(0, os.path.join(_project_root, 'lib'))

from src.evaluation.mmeb_v2.utils.eval_utils.metrics import RankingMetrics


def monitor_resources():
    process = psutil.Process()
    memory = process.memory_info().rss / 1024 / 1024 / 1024
    cpu = process.cpu_percent()
    logging.info(f"Resource usage - Memory: {memory:.2f}GB, CPU: {cpu:.2f}%")


class Qwen3VLVideoEmbedder:
    def __init__(self, model_name_or_path, device='cuda'):
        from src.models.qwen3_vl_embedding import Qwen3VLEmbedder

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
                            from PIL import Image
                            frame = Image.fromarray(frame)
                        processed_frames.append(frame)
                    processed_inputs.append({'text': '', 'video': processed_frames})
                elif 'video' in input_data and input_data['video']:
                    video_frames = input_data['video']
                    processed_frames = []
                    for frame in video_frames:
                        if isinstance(frame, np.ndarray):
                            from PIL import Image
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

        self.current_embedder = 0

    def encode_input(self, inputs):
        if isinstance(inputs, list) and len(inputs) > 0:
            processed_inputs = []

            for input_data in inputs:
                if isinstance(input_data, dict):
                    if 'frames' in input_data and input_data['frames']:
                        frames = input_data['frames']
                        if frames:
                            processed_frames = []
                            for frame in frames:
                                if isinstance(frame, np.ndarray):
                                    from PIL import Image
                                    frame = Image.fromarray(frame)
                                processed_frames.append(frame)
                            processed_inputs.append({'text': '', 'video': processed_frames})
                        else:
                            processed_inputs.append({'text': ''})
                    elif 'video' in input_data and input_data['video']:
                        video_frames = input_data['video']
                        if video_frames:
                            processed_frames = []
                            for frame in video_frames:
                                if isinstance(frame, np.ndarray):
                                    from PIL import Image
                                    frame = Image.fromarray(frame)
                                processed_frames.append(frame)
                            input_dict = {
                                'text': input_data.get('text', ''),
                                'video': processed_frames
                            }
                            if 'instruction' in input_data:
                                input_dict['instruction'] = input_data['instruction']
                            processed_inputs.append(input_dict)
                        else:
                            input_dict = {'text': input_data.get('text', '')}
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

                from concurrent.futures import ThreadPoolExecutor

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
        else:
            return [np.zeros(1024) for _ in inputs]


def extract_video_frames(video_path, start_time=0, end_time=10, fps=1, num_frames=None):
    frames = []

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logging.error(f"Cannot open video: {video_path}")
            return frames

        fps_video = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps_video if fps_video > 0 else 0

        if start_time >= duration:
            start_time = max(0, duration - 1.0)
            logging.warning(f"Adjusted start time to {start_time} to extract last frame: {video_path}")

        if end_time > duration:
            end_time = duration
            logging.warning(f"Adjusted end time to video duration {duration}: {video_path}")

        start_frame = int(start_time * fps_video)
        end_frame = int(end_time * fps_video)

        if num_frames is not None:
            num_frames_to_extract = min(num_frames, end_frame - start_frame)
            if num_frames_to_extract <= 0:
                num_frames_to_extract = 1

            step = max(1, (end_frame - start_frame) // num_frames_to_extract)
            frame_indices = list(range(start_frame, end_frame, step))

            if len(frame_indices) > num_frames_to_extract:
                frame_indices = frame_indices[:num_frames_to_extract]
            elif len(frame_indices) < num_frames_to_extract and frame_indices:
                frame_indices.append(end_frame - 1)
        else:
            step = max(1, int(fps_video / fps))
            frame_indices = list(range(start_frame, end_frame, step))

        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)

        cap.release()

    except Exception as e:
        logging.error(f"Error extracting frames from {video_path}: {e}")

    if not frames:
        logging.warning(f"No frames extracted from {video_path}")

    return frames


def load_momentseeker_dataset(data_dir):
    dataset = []

    if not os.path.exists(data_dir):
        logging.error(f"Dataset directory does not exist: {data_dir}")
        return dataset

    for filename in os.listdir(data_dir):
        if filename.endswith('.json'):
            filepath = os.path.join(data_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        dataset.extend(data)
                    else:
                        dataset.append(data)
            except Exception as e:
                logging.error(f"Error loading {filepath}: {e}")

    logging.info(f"Loaded {len(dataset)} items from dataset")
    return dataset


def generate_candidates(dataset, video_dir):
    candidates = []
    processed_videos = set()

    for item in tqdm(dataset, desc="Generating candidate dataset"):
        src_video_path = item.get('src_video_path')

        if src_video_path is None:
            logging.warning(f"Skipping item with None src_video_path")
            continue

        video_name = os.path.basename(src_video_path).replace('.mp4', '')

        if video_name in processed_videos:
            continue

        video_path = os.path.join(video_dir, f"{video_name}.mp4")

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

            candidate = {
                'video_name': video_name,
                'start_time': start_time,
                'end_time': end_time
            }

            candidates.append(candidate)

        processed_videos.add(video_name)
        logging.info(f"Generated {num_chunks} candidates for video {video_name}")

    logging.info(f"Generated total {len(candidates)} candidates")
    return candidates


def kadane_max_subarray(arr):
    if len(arr) == 0:
        return 0, 0

    arr = np.array(arr, dtype=np.float64)

    max_sum = arr[0]
    current_sum = arr[0]
    start = 0
    end = 0
    temp_start = 0

    for i in range(1, len(arr)):
        if current_sum + arr[i] > arr[i]:
            current_sum = current_sum + arr[i]
        else:
            current_sum = arr[i]
            temp_start = i

        if current_sum > max_sum:
            max_sum = current_sum
            start = temp_start
            end = i

    return start, end


def merge_consecutive_chunks(top_k_candidates, max_merge_gap=1.0):
    if not top_k_candidates:
        return []

    sorted_candidates = sorted(top_k_candidates, key=lambda x: (x['start_time'], x['end_time']))

    merged_groups = []
    current_group = [sorted_candidates[0]]

    for i in range(1, len(sorted_candidates)):
        prev_candidate = current_group[-1]
        curr_candidate = sorted_candidates[i]

        gap = curr_candidate['start_time'] - prev_candidate['end_time']

        if gap <= max_merge_gap:
            current_group.append(curr_candidate)
        else:
            merged_groups.append(current_group)
            current_group = [curr_candidate]

    merged_groups.append(current_group)

    merged_chunks = []
    for group in merged_groups:
        if len(group) == 1:
            merged_chunks.append({
                'start_time': group[0]['start_time'],
                'end_time': group[0]['end_time'],
                'is_merged': False,
                'num_chunks': 1,
                'original_indices': [top_k_candidates.index(group[0])]
            })
        else:
            merged_start = min(c['start_time'] for c in group)
            merged_end = max(c['end_time'] for c in group)
            original_indices = [top_k_candidates.index(c) for c in group]

            merged_chunks.append({
                'start_time': merged_start,
                'end_time': merged_end,
                'is_merged': True,
                'num_chunks': len(group),
                'original_indices': original_indices
            })

    return merged_chunks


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
        monitor_resources()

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

        logging.info("Loading MomentSeeker dataset...")
        dataset = load_momentseeker_dataset(args.dataset_dir)

        if not dataset:
            logging.error("No data loaded, exiting")
            return

        logging.info("Processing dataset items...")
        processed_items = []
        skipped_none_video = 0
        skipped_video_not_found = 0

        from concurrent.futures import ThreadPoolExecutor

        def process_item(item):
            src_video_path = item.get('src_video_path')

            if src_video_path is None:
                return None, 'none_video'

            video_name = os.path.basename(src_video_path).replace('.mp4', '')
            video_path = os.path.join(args.video_dir, f"{video_name}.mp4")

            if not os.path.exists(video_path):
                return None, 'video_not_found'

            query_images = []
            query_videos = []

            if 'qry_img_path' in item and item['qry_img_path']:
                qry_img_path = item['qry_img_path']
                if isinstance(qry_img_path, str):
                    img_path = os.path.join(args.dataset_dir, qry_img_path)
                    if os.path.exists(img_path):
                        img = cv2.imread(img_path)
                        if img is not None:
                            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            query_images.append(img)

            if 'qry_video_path' in item and item['qry_video_path']:
                qry_video_path = item['qry_video_path']
                if isinstance(qry_video_path, str):
                    video_path_qry = os.path.join(args.dataset_dir, qry_video_path)
                    if os.path.exists(video_path_qry):
                        cap = cv2.VideoCapture(video_path_qry)
                        if cap.isOpened():
                            fps = cap.get(cv2.CAP_PROP_FPS)
                            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            duration = total_frames / fps if fps > 0 else 0
                            cap.release()

                            video_frames = extract_video_frames(
                                video_path_qry,
                                start_time=0,
                                end_time=duration,
                                num_frames=16
                            )
                            if video_frames:
                                query_videos.append(video_frames)

            has_image = len(query_images) > 0
            has_video = len(query_videos) > 0

            query_input = {
                'text': item.get('qry_text', ''),
            }

            if has_video:
                query_input['instruction'] = TASK_INST_QRY_VIDEO
            elif has_image:
                query_input['instruction'] = TASK_INST_QRY_IMG
            else:
                query_input['instruction'] = TASK_INST_QRY_TEXT

            if query_images:
                if 'qry_img_path' in item and item['qry_img_path']:
                    qry_img_path = item['qry_img_path']
                    img_path = os.path.join(args.dataset_dir, qry_img_path)
                    if os.path.exists(img_path):
                        query_input['image'] = img_path
                else:
                    query_input['image'] = query_images

            if query_videos:
                if len(query_videos) > 0:
                    query_input['video'] = query_videos[0]

            gt_intervals = []

            if 'answering_time_interval' in item:
                time_interval = item['answering_time_interval']
                if isinstance(time_interval, list):
                    if len(time_interval) == 2 and all(isinstance(x, (int, float)) for x in time_interval):
                        gt_intervals.append((time_interval[0], time_interval[1]))
                    elif all(isinstance(interval, list) and len(interval) == 2 for interval in time_interval):
                        for interval in time_interval:
                            gt_intervals.append((interval[0], interval[1]))

            item['video_name'] = video_name
            item['query_input'] = query_input
            item['gt_intervals'] = gt_intervals

            return item, None

        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            results = list(tqdm(executor.map(process_item, dataset), desc="Processing dataset items", total=len(dataset)))

        for result, status in results:
            if status == 'none_video':
                skipped_none_video += 1
            elif status == 'video_not_found':
                skipped_video_not_found += 1
            elif result:
                processed_items.append(result)

        logging.info("Encoding queries...")
        query_inputs = [item['query_input'] for item in processed_items]
        query_embeddings = []

        query_batch_size = min(args.batch_size, 16)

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
                        logging.warning(f"CUDA out of memory (retry {retry_count}/{max_retries}). Reducing query batch size")
                        current_query_batch_size = max(1, current_query_batch_size // 2)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    else:
                        logging.error(f"Error encoding query batch {i}: {e}")
                        query_embeddings.extend([np.zeros(1024) for _ in batch_inputs])
                        break

        for item, emb in zip(processed_items, query_embeddings):
            item['query_embedding'] = emb

        candidates = generate_candidates(dataset, args.video_dir)

        # ============================================================
        # Stage 1: Lightweight encoding with 1 frame per chunk
        # ============================================================
        logging.info("Stage 1: Lightweight encoding with 1 frame per chunk...")
        candidate_embeddings_stage1 = []

        current_batch_size = min(args.batch_size, 32)

        for i in tqdm(range(0, len(candidates), current_batch_size), desc="Encoding candidates (Stage 1)"):
            batch_candidates = candidates[i:i + current_batch_size]

            def process_candidate_stage1(candidate):
                video_path = os.path.join(args.video_dir, f"{candidate['video_name']}.mp4")
                middle_time = (candidate['start_time'] + candidate['end_time']) / 2
                frames = extract_video_frames(
                    video_path,
                    start_time=middle_time - 0.5,
                    end_time=middle_time + 0.5,
                    fps=1
                )
                if frames:
                    return {'frames': frames}
                else:
                    return {'frames': []}

            with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                batch_inputs = list(executor.map(process_candidate_stage1, batch_candidates))

            if batch_inputs:
                max_retries = 3
                retry_count = 0

                while retry_count < max_retries:
                    try:
                        batch_embeddings = model.encode_input(batch_inputs)
                        candidate_embeddings_stage1.extend(batch_embeddings)

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()

                        break
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            retry_count += 1
                            logging.warning(f"CUDA out of memory (retry {retry_count}/{max_retries}). Reducing batch size")
                            current_batch_size = max(1, current_batch_size // 2)
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                        else:
                            logging.error(f"Error encoding batch {i}: {e}")
                            candidate_embeddings_stage1.extend([np.zeros(1024) for _ in batch_inputs])
                            break

        for candidate, emb in zip(candidates, candidate_embeddings_stage1):
            candidate['embedding_stage1'] = emb

        # ============================================================
        # Stage 2: Dense processing with merge + sliding + trim
        # ============================================================
        logging.info(f"Stage 2: Dense processing on top-{args.top_k} candidates (merge + sliding + trim)...")
        pred_dicts = []

        chunk_duration = 10.0
        step_size = args.slide_step
        num_left_shifts = args.num_left_shifts
        num_right_shifts = args.num_right_shifts

        for item in tqdm(processed_items, desc="Processing items for Stage 2"):
            try:
                video_name = item.get('video_name')
                query_emb = item.get('query_embedding')
                gt_intervals = item.get('gt_intervals', [])

                if not query_emb:
                    continue

                video_candidates = [c for c in candidates if c['video_name'] == video_name]

                if not video_candidates:
                    continue

                similarities_stage1 = []
                for candidate in video_candidates:
                    cand_emb = candidate.get('embedding_stage1')
                    if cand_emb is not None:
                        sim = np.dot(query_emb, cand_emb) / (
                            np.linalg.norm(query_emb) * np.linalg.norm(cand_emb) + 1e-8
                        )
                        similarities_stage1.append(sim)
                    else:
                        similarities_stage1.append(-1.0)

                mu_global = float(np.mean(similarities_stage1))

                sorted_indices = np.argsort(similarities_stage1)[::-1]
                sorted_candidates = [video_candidates[i] for i in sorted_indices]

                top_k_candidates = sorted_candidates[:args.top_k]

                # ----------------------------------------------------------
                # Step 2a: Encode original top-k with 16 frames
                # ----------------------------------------------------------
                def process_candidate_stage2(candidate):
                    video_path = os.path.join(args.video_dir, f"{candidate['video_name']}.mp4")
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
                    top_k_inputs = list(executor.map(process_candidate_stage2, top_k_candidates))

                top_k_embeddings = None
                if top_k_inputs:
                    max_retries = 3
                    retry_count = 0
                    current_batch_size = min(args.batch_size, 4)

                    while retry_count < max_retries:
                        try:
                            # Encode in mini-batches to avoid OOM
                            all_embeddings = []
                            for b_start in range(0, len(top_k_inputs), current_batch_size):
                                batch = top_k_inputs[b_start:b_start + current_batch_size]
                                batch_emb = model.encode_input(batch)
                                all_embeddings.extend(batch_emb)
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            top_k_embeddings = all_embeddings
                            break
                        except RuntimeError as e:
                            if "out of memory" in str(e):
                                retry_count += 1
                                logging.warning(f"CUDA out of memory (retry {retry_count}/{max_retries})")
                                current_batch_size = max(1, current_batch_size // 2)
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            else:
                                logging.error(f"Error encoding top-k candidates: {e}")
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                                break

                if top_k_embeddings is None:
                    top_k_embeddings = [None for _ in top_k_candidates]

                original_similarities = []
                for emb in top_k_embeddings:
                    if emb is not None:
                        sim = np.dot(query_emb, emb) / (
                            np.linalg.norm(query_emb) * np.linalg.norm(emb) + 1e-8
                        )
                        original_similarities.append(sim)
                    else:
                        original_similarities.append(-1.0)

                # ----------------------------------------------------------
                # Step 2b: Merge consecutive chunks
                # ----------------------------------------------------------
                merged_chunks = merge_consecutive_chunks(top_k_candidates, max_merge_gap=1.0)

                merged_inputs = []
                for mc in merged_chunks:
                    if mc['is_merged']:
                        video_path = os.path.join(args.video_dir, f"{top_k_candidates[0]['video_name']}.mp4")
                        num_frames_merged = min(16, 4 * mc['num_chunks'])
                        frames = extract_video_frames(
                            video_path,
                            start_time=mc['start_time'],
                            end_time=mc['end_time'],
                            num_frames=num_frames_merged
                        )
                        merged_inputs.append({'frames': frames} if frames else {'frames': []})
                    else:
                        merged_inputs.append(None)

                merged_embeddings = [None] * len(merged_chunks)

                merged_inputs_list = [(i, inp) for i, inp in enumerate(merged_inputs) if inp is not None]

                if merged_inputs_list:
                    max_retries = 3
                    retry_count = 0
                    current_batch_size = min(args.batch_size, 4)

                    while retry_count < max_retries:
                        try:
                            inputs_to_encode = [inp for _, inp in merged_inputs_list]
                            # Encode in mini-batches to avoid OOM
                            batch_embeddings = []
                            for mb_start in range(0, len(inputs_to_encode), current_batch_size):
                                mb_batch = inputs_to_encode[mb_start:mb_start + current_batch_size]
                                mb_emb = model.encode_input(mb_batch)
                                batch_embeddings.extend(mb_emb)
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                            for idx, emb in zip([i for i, _ in merged_inputs_list], batch_embeddings):
                                merged_embeddings[idx] = emb
                            break
                        except RuntimeError as e:
                            if "out of memory" in str(e):
                                retry_count += 1
                                logging.warning(f"CUDA out of memory for merged chunks (retry {retry_count}/{max_retries})")
                                current_batch_size = max(1, current_batch_size // 2)
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            else:
                                logging.error(f"Error encoding merged chunks: {e}")
                                break

                merged_similarities = []
                for i, mc in enumerate(merged_chunks):
                    if mc['is_merged'] and merged_embeddings[i] is not None:
                        emb = merged_embeddings[i]
                        sim = np.dot(query_emb, emb) / (
                            np.linalg.norm(query_emb) * np.linalg.norm(emb) + 1e-8
                        )
                        merged_similarities.append(sim)
                    else:
                        merged_similarities.append(-1.0)

                # Combine original 10s chunks and merged chunks
                combined_candidates = []

                for i, orig_sim in enumerate(original_similarities):
                    combined_candidates.append({
                        'start_time': top_k_candidates[i]['start_time'],
                        'end_time': top_k_candidates[i]['end_time'],
                        'score': orig_sim,
                        'is_original': True,
                        'is_merged': False,
                        'original_index': i
                    })

                for i, mc in enumerate(merged_chunks):
                    if mc['is_merged']:
                        combined_candidates.append({
                            'start_time': mc['start_time'],
                            'end_time': mc['end_time'],
                            'score': merged_similarities[i],
                            'is_original': False,
                            'is_merged': True,
                            'merged_index': i,
                            'original_indices': mc['original_indices']
                        })

                # ----------------------------------------------------------
                # Step 2c: Sliding window on combined candidates
                # ----------------------------------------------------------
                video_path = os.path.join(args.video_dir, f"{video_name}.mp4")
                cap = cv2.VideoCapture(video_path)
                fps = cap.get(cv2.CAP_PROP_FPS)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                video_duration = total_frames / fps if fps > 0 else 0
                cap.release()

                all_sliding_candidates = []

                for cand in combined_candidates:
                    original_start = cand['start_time']
                    original_end = cand['end_time']
                    original_score = cand['score']
                    cand_duration = original_end - original_start

                    sliding_candidates = [{
                        'start_time': original_start,
                        'end_time': original_end,
                        'score': original_score,
                        'shift_direction': 'none',
                        'shift_amount': 0.0,
                        'source': cand
                    }]

                    for i in range(1, num_left_shifts + 1):
                        new_start = max(0, original_start - i * step_size)
                        new_end = new_start + cand_duration
                        if new_end <= video_duration:
                            sliding_candidates.append({
                                'start_time': new_start,
                                'end_time': new_end,
                                'score': -1.0,
                                'shift_direction': 'left',
                                'shift_amount': i * step_size,
                                'source': cand
                            })

                    for i in range(1, num_right_shifts + 1):
                        new_end = min(video_duration, original_end + i * step_size)
                        new_start = new_end - cand_duration
                        if new_start >= 0:
                            sliding_candidates.append({
                                'start_time': new_start,
                                'end_time': new_end,
                                'score': -1.0,
                                'shift_direction': 'right',
                                'shift_amount': i * step_size,
                                'source': cand
                            })

                    all_sliding_candidates.extend(sliding_candidates)

                # Encode all sliding candidates that need scoring
                sliding_to_encode = []
                sliding_to_encode_indices = []
                for idx, sc in enumerate(all_sliding_candidates):
                    if sc['score'] < 0:
                        sliding_to_encode.append(sc)
                        sliding_to_encode_indices.append(idx)

                if sliding_to_encode:
                    def process_sliding_candidate(sc):
                        vp = os.path.join(args.video_dir, f"{video_name}.mp4")
                        frames = extract_video_frames(
                            vp,
                            start_time=sc['start_time'],
                            end_time=sc['end_time'],
                            num_frames=16
                        )
                        return {'frames': frames} if frames else {'frames': []}

                    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                        sliding_inputs = list(executor.map(process_sliding_candidate, sliding_to_encode))

                    max_retries = 3
                    retry_count = 0
                    current_batch_size = min(args.batch_size, 4)

                    while retry_count < max_retries:
                        try:
                            # Encode in mini-batches to avoid OOM
                            sliding_embeddings = []
                            for sb_start in range(0, len(sliding_inputs), current_batch_size):
                                sb_batch = sliding_inputs[sb_start:sb_start + current_batch_size]
                                sb_emb = model.encode_input(sb_batch)
                                sliding_embeddings.extend(sb_emb)
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                            for j, emb in enumerate(sliding_embeddings):
                                if emb is not None:
                                    sim = np.dot(query_emb, emb) / (
                                        np.linalg.norm(query_emb) * np.linalg.norm(emb) + 1e-8
                                    )
                                    all_sliding_candidates[sliding_to_encode_indices[j]]['score'] = sim

                            break
                        except RuntimeError as e:
                            if "out of memory" in str(e):
                                retry_count += 1
                                logging.warning(f"CUDA out of memory (retry {retry_count}/{max_retries}). Reducing batch size")
                                current_batch_size = max(1, current_batch_size // 2)
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()
                            else:
                                logging.error(f"Error encoding sliding candidates: {e}")
                                break

                # Find best sliding candidate per original combined candidate
                best_per_source = {}
                for sc in all_sliding_candidates:
                    source_key = id(sc['source'])
                    if source_key not in best_per_source or sc['score'] > best_per_source[source_key]['score']:
                        best_per_source[source_key] = sc

                best_sliding_candidates = list(best_per_source.values())
                best_sliding_candidates.sort(key=lambda x: x['score'], reverse=True)

                # Select top-5 with NMS-like deduplication
                top5_predictions = []
                used_time_ranges = []

                for cand in best_sliding_candidates:
                    if len(top5_predictions) >= 5:
                        break

                    overlaps = False
                    for used_start, used_end in used_time_ranges:
                        intersection = max(0, min(cand['end_time'], used_end) - max(cand['start_time'], used_start))
                        union = max(cand['end_time'], used_end) - min(cand['start_time'], used_start)
                        iou = intersection / union if union > 0 else 0

                        if iou > 0.5:
                            overlaps = True
                            break

                    if not overlaps:
                        top5_predictions.append(cand)
                        used_time_ranges.append((cand['start_time'], cand['end_time']))

                pred_starts = [p['start_time'] for p in top5_predictions]
                pred_ends = [p['end_time'] for p in top5_predictions]

                # ----------------------------------------------------------
                # Step 2d: Trim (Kadane) on top-N predictions
                # ----------------------------------------------------------
                num_trim = min(args.num_trim, len(top5_predictions))

                for trim_idx in range(num_trim):
                    cand = top5_predictions[trim_idx]
                    cand_start = cand['start_time']
                    cand_end = cand['end_time']

                    video_path_cand = os.path.join(args.video_dir, f"{video_name}.mp4")
                    cand_frames = extract_video_frames(
                        video_path_cand,
                        start_time=cand_start,
                        end_time=cand_end,
                        num_frames=16
                    )

                    if cand_frames and len(cand_frames) > 0:
                        per_frame_inputs = [{'frames': [frame]} for frame in cand_frames]

                        try:
                            # Encode per-frame in mini-batches to avoid OOM
                            per_frame_embeddings = []
                            frame_batch_size = 4
                            for fb_start in range(0, len(per_frame_inputs), frame_batch_size):
                                fb_batch = per_frame_inputs[fb_start:fb_start + frame_batch_size]
                                fb_emb = model.encode_input(fb_batch)
                                per_frame_embeddings.extend(fb_emb)
                                if torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                            per_frame_scores = []
                            for frame_emb in per_frame_embeddings:
                                if frame_emb is not None:
                                    sim = np.dot(query_emb, frame_emb) / (
                                        np.linalg.norm(query_emb) * np.linalg.norm(frame_emb) + 1e-8
                                    )
                                    per_frame_scores.append(sim)
                                else:
                                    per_frame_scores.append(-1.0)

                            per_frame_scores = np.array(per_frame_scores)

                            all_above_mean = bool(np.all(per_frame_scores > mu_global))

                            if all_above_mean:
                                refined_start = cand_start
                                refined_end = cand_end
                            else:
                                diff_scores = per_frame_scores - mu_global
                                has_positive = bool(np.any(diff_scores > 0))
                                has_negative = bool(np.any(diff_scores < 0))

                                if has_positive and has_negative:
                                    kadane_start, kadane_end = kadane_max_subarray(diff_scores)

                                    num_frames = len(per_frame_scores)
                                    chunk_dur = cand_end - cand_start
                                    refined_start = cand_start + kadane_start * chunk_dur / num_frames
                                    refined_end = cand_start + (kadane_end + 1) * chunk_dur / num_frames
                                else:
                                    refined_start = cand_start
                                    refined_end = cand_end

                            pred_starts[trim_idx] = refined_start
                            pred_ends[trim_idx] = refined_end

                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()

                        except Exception as e:
                            logging.warning(f"Error during per-frame scoring for top-{trim_idx + 1} refinement: {e}")

                # Pad to 5 predictions if needed
                while len(pred_starts) < 5:
                    pred_starts.append(pred_starts[-1] if pred_starts else 0.0)
                    pred_ends.append(pred_ends[-1] if pred_ends else 0.0)

                pred_dict = {
                    'video_name': video_name,
                    'gt_intervals': gt_intervals,
                    'pred_starts': pred_starts,
                    'pred_ends': pred_ends,
                    'similarities_stage1': similarities_stage1,
                    'original_similarities': original_similarities,
                    'merged_similarities': merged_similarities,
                    'sorted_indices': sorted_indices.tolist(),
                    'top5_predictions': top5_predictions,
                    'mu_global': mu_global
                }
                pred_dicts.append(pred_dict)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except Exception as e:
                logging.warning(f"Skipping video {item.get('video_name', 'unknown')} due to error: {e}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

        logging.info(f"Processing statistics:")
        logging.info(f"- Total dataset items: {len(dataset)}")
        logging.info(f"- Skipped items with None video_name: {skipped_none_video}")
        logging.info(f"- Skipped items with video not found: {skipped_video_not_found}")
        logging.info(f"- Successfully processed items: {len(processed_items)}")
        logging.info(f"- Generated candidates: {len(candidates)}")
        logging.info(f"- Top-k candidates per video: {args.top_k}")

        logging.info("Evaluating...")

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
        output_file = os.path.join(args.output_dir, f'momentseeker_results_two_stage_merge_slide_trim_top{args.num_trim}trim_{timestamp}.json')

        os.makedirs(args.output_dir, exist_ok=True)

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=4)

        logging.info(f"Results saved to {output_file}")

    except Exception as e:
        logging.error(f"Error during evaluation: {e}")
        logging.error(f"Traceback: {sys.exc_info()[2]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL-Embedding on MomentSeeker dataset (merge + sliding + trim)")

    parser.add_argument('--model_name_or_path', type=str,
                        default=os.path.join(_project_root, 'models', 'Qwen3-VL-Embedding-2B'),
                        help='Path to the Qwen3-VL-Embedding model')

    parser.add_argument('--dataset_dir', type=str,
                        default=os.path.join(_project_root, 'MomentSeeker', 'test_grounding'),
                        help='Path to the MomentSeeker dataset')

    parser.add_argument('--video_dir', type=str,
                        default=os.path.join(_project_root, 'MomentSeeker', 'test_grounding', 'videos'),
                        help='Path to the video files')

    parser.add_argument('--output_dir', type=str,
                        default=os.path.join(_project_root, 'output', 'embeddings'),
                        help='Directory to save the evaluation results')

    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for encoding')

    parser.add_argument('--num_workers', type=int, default=8,
                        help='Number of workers for data loading')

    parser.add_argument('--gpus', type=str, default='0,1,2,3',
                        help='Comma-separated GPU IDs to use (e.g., 0,1,2,3)')

    parser.add_argument('--top_k', type=int, default=10,
                        help='Number of top candidates to select for dense processing in stage 2')

    parser.add_argument('--slide_step', type=float, default=1.0,
                        help='Step size for sliding window (seconds)')

    parser.add_argument('--num_left_shifts', type=int, default=3,
                        help='Number of left shifts for sliding window')

    parser.add_argument('--num_right_shifts', type=int, default=3,
                        help='Number of right shifts for sliding window')

    parser.add_argument('--num_trim', type=int, default=5,
                        help='Number of top predictions to apply Kadane trim (1-5)')

    args = parser.parse_args()

    main(args)
