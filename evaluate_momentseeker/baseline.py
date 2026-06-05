#!/usr/bin/env python3
"""
Evaluate Qwen3-VL-Embedding model on MomentSeeker dataset for long video moment retrieval using a two-stage approach.

This script evaluates the Qwen3-VL-Embedding model on the MomentSeeker dataset
using a two-stage approach:
1. First stage: Use lightweight 1-frame per chunk to select top-k candidates
2. Second stage: Perform dense processing on selected top-k candidates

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

# Disable tokenizers parallelism to avoid fork warnings
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# PyTorch CUDA memory optimization to avoid fragmentation
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='evaluation_two_stage.log'
)
console = logging.StreamHandler()
console.setLevel(logging.INFO)
logging.getLogger('').addHandler(console)

# Task instructions from original code
TASK_INST_QRY_TEXT = "Find the clip that corresponds to the given text."
TASK_INST_QRY_IMG = "Select the video clip that aligns with the given text and image."
TASK_INST_QRY_VIDEO = "Find the clip that corresponds to the given sentence and video segment."

# Add src and lib to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'lib'))

# Import only the necessary modules
from src.evaluation.mmeb_v2.utils.eval_utils.metrics import RankingMetrics

# Resource monitoring function
def monitor_resources():
    process = psutil.Process()
    memory = process.memory_info().rss / 1024 / 1024 / 1024  # GB
    cpu = process.cpu_percent()
    logging.info(f"Resource usage - Memory: {memory:.2f}GB, CPU: {cpu:.2f}%")

class Qwen3VLVideoEmbedder:
    def __init__(self, model_name_or_path, device='cuda'):
        """Initialize the Qwen3-VL-Embedding model."""
        from src.models.qwen3_vl_embedding import Qwen3VLEmbedder
        
        self.device = device
        self.model = Qwen3VLEmbedder(
            model_name_or_path=model_name_or_path,
            device=device
        )
        
    def process(self, inputs):
        """Process inputs and return embeddings."""
        return self.model.process(inputs)
    
    def encode_input(self, inputs):
        """Encode input and return embeddings."""
        # Convert inputs to format expected by Qwen3VLEmbedder
        processed_inputs = []
        
        for input_data in inputs:
            if isinstance(input_data, dict):
                # Handle frames input (candidates)
                if 'frames' in input_data and input_data['frames']:
                    frames = input_data['frames']
                    # Convert numpy arrays to PIL Images if needed
                    processed_frames = []
                    for frame in frames:
                        if isinstance(frame, np.ndarray):
                            from PIL import Image
                            frame = Image.fromarray(frame)
                        processed_frames.append(frame)
                    # Use frames as video input - THIS IS CORRECT! Model supports frame sequences
                    processed_inputs.append({'text': '', 'video': processed_frames})
                # Handle query video input (tv2v)
                elif 'video' in input_data and input_data['video']:
                    video_frames = input_data['video']
                    # Convert numpy arrays to PIL Images if needed
                    processed_frames = []
                    for frame in video_frames:
                        if isinstance(frame, np.ndarray):
                            from PIL import Image
                            frame = Image.fromarray(frame)
                        processed_frames.append(frame)
                    # Create input with text, video, and instruction
                    input_dict = {
                        'text': input_data.get('text', ''), 
                        'video': processed_frames
                    }
                    if 'instruction' in input_data:
                        input_dict['instruction'] = input_data['instruction']
                    processed_inputs.append(input_dict)
                # Handle images input (ti2v or t2v with image)
                elif 'image' in input_data and input_data['image']:
                    # Can be path or image data
                    image_val = input_data['image']
                    input_dict = {
                        'text': input_data.get('text', ''),
                        'image': image_val
                    }
                    if 'instruction' in input_data:
                        input_dict['instruction'] = input_data['instruction']
                    processed_inputs.append(input_dict)
                # Handle text input (t2v)
                else:
                    input_dict = {'text': input_data.get('text', '')}
                    if 'instruction' in input_data:
                        input_dict['instruction'] = input_data['instruction']
                    processed_inputs.append(input_dict)
            else:
                processed_inputs.append({'text': str(input_data)})
        
        # Process the inputs
        try:
            embeddings = self.model.process(processed_inputs)
            if embeddings is not None:
                # Convert to numpy arrays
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
            # Return zero embeddings as fallback
            return [np.zeros(1024) for _ in inputs]

class MultiGPUQwen3VLVideoEmbedder:
    def __init__(self, model_name_or_path, gpus=None):
        """Initialize multiple Qwen3-VL-Embedding models on different GPUs."""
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

        # Fallback to CPU if no GPUs available
        if not self.embedders:
            logging.info("Falling back to CPU")
            self.embedders = [Qwen3VLVideoEmbedder(model_name_or_path, device='cpu')]
            self.gpus = ['cpu']
        
        self.current_embedder = 0
        
    def encode_input(self, inputs):
        """Encode input using multiple GPUs in parallel."""
        if isinstance(inputs, list) and len(inputs) > 0:
            # Convert inputs to format expected by Qwen3VLEmbedder
            processed_inputs = []
            
            for input_data in inputs:
                if isinstance(input_data, dict):
                    # Handle frames input (candidates)
                    if 'frames' in input_data and input_data['frames']:
                        frames = input_data['frames']
                        if frames:
                            # Convert numpy arrays to PIL Images if needed
                            processed_frames = []
                            for frame in frames:
                                if isinstance(frame, np.ndarray):
                                    from PIL import Image
                                    frame = Image.fromarray(frame)
                                processed_frames.append(frame)
                            # Use all frames as video input - THIS IS CORRECT!
                            processed_inputs.append({'text': '', 'video': processed_frames})
                        else:
                            processed_inputs.append({'text': ''})
                    # Handle query video input (tv2v)
                    elif 'video' in input_data and input_data['video']:
                        video_frames = input_data['video']
                        if video_frames:
                            # Convert numpy arrays to PIL Images if needed
                            processed_frames = []
                            for frame in video_frames:
                                if isinstance(frame, np.ndarray):
                                    from PIL import Image
                                    frame = Image.fromarray(frame)
                                processed_frames.append(frame)
                            # Create input with text, video, and instruction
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
                    # Handle images input (ti2v)
                    elif 'image' in input_data and input_data['image']:
                        image_val = input_data['image']
                        input_dict = {
                            'text': input_data.get('text', ''),
                            'image': image_val
                        }
                        if 'instruction' in input_data:
                            input_dict['instruction'] = input_data['instruction']
                        processed_inputs.append(input_dict)
                    # Handle text input (t2v)
                    else:
                        input_dict = {'text': input_data.get('text', '')}
                        if 'instruction' in input_data:
                            input_dict['instruction'] = input_data['instruction']
                        processed_inputs.append(input_dict)
                else:
                    processed_inputs.append({'text': str(input_data)})
            
            # Split inputs among available embedders
            if len(self.embedders) > 1:
                # Calculate split size
                split_size = (len(processed_inputs) + len(self.embedders) - 1) // len(self.embedders)
                
                # Split inputs
                input_chunks = []
                for i in range(0, len(processed_inputs), split_size):
                    input_chunks.append(processed_inputs[i:i+split_size])
                
                # Process in parallel
                from concurrent.futures import ThreadPoolExecutor
                
                def process_chunk(chunk):
                    # Get embedder for this chunk (round-robin)
                    embedder_idx = input_chunks.index(chunk) % len(self.embedders)
                    embedder = self.embedders[embedder_idx]
                    return embedder.process(chunk)
                
                # Process all chunks in parallel
                with ThreadPoolExecutor(max_workers=len(self.embedders)) as executor:
                    chunk_results = list(executor.map(process_chunk, input_chunks))
                
                # Combine results
                embeddings = []
                for result in chunk_results:
                    if result is not None:
                        if isinstance(result, torch.Tensor):
                            # Convert BFloat16 to float32 first
                            if result.dtype == torch.bfloat16:
                                result = result.to(torch.float32)
                            # Convert tensor to numpy array and then to list
                            embeddings.extend(result.cpu().detach().numpy().tolist())
                        elif isinstance(result, np.ndarray):
                            embeddings.extend(result.tolist())
                        elif isinstance(result, list):
                            embeddings.extend(result)
            else:
                # Use single embedder
                embedder = self.embedders[0]
                embeddings = embedder.process(processed_inputs)
                
                if embeddings is not None:
                    if isinstance(embeddings, torch.Tensor):
                        # Convert BFloat16 to float32 first
                        if embeddings.dtype == torch.bfloat16:
                            embeddings = embeddings.to(torch.float32)
                        # Convert tensor to numpy array and then to list
                        embeddings = embeddings.cpu().detach().numpy().tolist()
                    elif isinstance(embeddings, np.ndarray):
                        embeddings = embeddings.tolist()
                    elif isinstance(embeddings, list):
                        pass
            
            if embeddings:
                return embeddings
            else:
                # Return zero embeddings as fallback
                return [np.zeros(1024) for _ in inputs]
        else:
            # Return zero embeddings for empty input
            return [np.zeros(1024) for _ in inputs]

def extract_video_frames(video_path, start_time=0, end_time=10, fps=1, num_frames=None):
    """Extract frames from video using OpenCV.
    
    Args:
        video_path: Path to video file
        start_time: Start time in seconds
        end_time: End time in seconds
        fps: Frames per second (used if num_frames is None)
        num_frames: Number of frames to extract uniformly (if specified, overrides fps)
    """
    frames = []
    
    try:
        # Get video duration
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logging.error(f"Cannot open video: {video_path}")
            return frames
        
        # Get video properties
        fps_video = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps_video if fps_video > 0 else 0
        
        # Adjust start and end times
        if start_time >= duration:
            start_time = max(0, duration - 1.0)
            logging.warning(f"Adjusted start time to {start_time} to extract last frame: {video_path}")
        
        if end_time > duration:
            end_time = duration
            logging.warning(f"Adjusted end time to video duration {duration}: {video_path}")
        
        # Calculate frame indices
        start_frame = int(start_time * fps_video)
        end_frame = int(end_time * fps_video)
        
        if num_frames is not None:
            # Uniformly sample num_frames frames
            num_frames_to_extract = min(num_frames, end_frame - start_frame)
            if num_frames_to_extract <= 0:
                num_frames_to_extract = 1
            
            step = max(1, (end_frame - start_frame) // num_frames_to_extract)
            frame_indices = list(range(start_frame, end_frame, step))
            
            # Ensure we get exactly num_frames if possible
            if len(frame_indices) > num_frames_to_extract:
                frame_indices = frame_indices[:num_frames_to_extract]
            elif len(frame_indices) < num_frames_to_extract and frame_indices:
                # Add the last frame if needed
                frame_indices.append(end_frame - 1)
        else:
            # Use fps-based sampling
            step = max(1, int(fps_video / fps))
            frame_indices = list(range(start_frame, end_frame, step))
        
        # Extract frames
        for frame_idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                # Convert to RGB
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(frame)
        
        cap.release()
        
    except Exception as e:
        logging.error(f"Error extracting frames from {video_path}: {e}")
    
    if not frames:
        logging.warning(f"No frames extracted from {video_path}")
    
    return frames

def load_momentseeker_dataset(data_dir):
    """Load MomentSeeker dataset."""
    dataset = []
    
    # Check if data_dir exists
    if not os.path.exists(data_dir):
        logging.error(f"Dataset directory does not exist: {data_dir}")
        return dataset
    
    # Load all JSON files in the directory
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
    """Generate candidates for each video."""
    candidates = []
    processed_videos = set()
    
    for item in tqdm(dataset, desc="Generating candidate dataset"):
        src_video_path = item.get('src_video_path')
        
        if src_video_path is None:
            logging.warning(f"Skipping item with None src_video_path")
            continue
            
        # Extract video name from path
        video_name = os.path.basename(src_video_path).replace('.mp4', '')
        
        # Skip if this video has already been processed
        if video_name in processed_videos:
            continue
        
        video_path = os.path.join(video_dir, f"{video_name}.mp4")
        
        if not os.path.exists(video_path):
            logging.warning(f"Video not found: {video_path}")
            continue
        
        # Get video duration
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logging.warning(f"Cannot open video: {video_path}")
            continue
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        cap.release()
        
        # Generate chunks (10 seconds each)
        chunk_duration = 10.0
        num_chunks = int(duration / chunk_duration) + 1
        
        for i in range(num_chunks):
            start_time = i * chunk_duration
            end_time = min((i + 1) * chunk_duration, duration)
            
            # Create candidate
            candidate = {
                'video_name': video_name,
                'start_time': start_time,
                'end_time': end_time
            }
            
            candidates.append(candidate)
        
        # Mark this video as processed
        processed_videos.add(video_name)
        logging.info(f"Generated {num_chunks} candidates for video {video_name}")
    
    logging.info(f"Generated total {len(candidates)} candidates")
    return candidates

def evaluate_with_iou(pred_dicts, iou_threshold=0.3):
    """Evaluate predictions with specified IoU threshold."""
    if not pred_dicts:
        return {
            f'R@1 (IoU={iou_threshold})': 0.0,
            f'mAP@5 (IoU={iou_threshold})': 0.0
        }
    
    # Calculate R@1
    r1_count = 0
    map_scores = []
    
    for pred in pred_dicts:
        # Get ground truth intervals
        gt_intervals = pred.get('gt_intervals', [])
        
        if not gt_intervals:
            continue
        
        # Get predictions (sorted by similarity)
        pred_starts = pred.get('pred_starts', [])
        pred_ends = pred.get('pred_ends', [])
        
        if not pred_starts:
            continue
        
        # Check R@1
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
        
        # Calculate AP@5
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
        
        # AP is the average of precisions at each relevant position
        if relevant_count > 0:
            ap_score /= relevant_count
        
        map_scores.append(ap_score)
    
    # Calculate final metrics
    r1 = r1_count / len(pred_dicts) if pred_dicts else 0.0
    map5 = sum(map_scores) / len(map_scores) if map_scores else 0.0
    
    return {
        f'R@1 (IoU={iou_threshold})': r1,
        f'mAP@5 (IoU={iou_threshold})': map5
    }

def main(args):
    """Main evaluation function."""
    try:
        # Monitor resources
        monitor_resources()
        
        # Parse GPU IDs
        gpu_ids = [int(gpu_id.strip()) for gpu_id in args.gpus.split(',')]
        logging.info(f"Specified GPU IDs: {gpu_ids}")
        
        # Clear GPU cache before loading model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logging.info("Cleared GPU cache before loading model")
        
        # Load model
        logging.info(f"Loading model from {args.model_name_or_path}...")
        
        # Check if specified GPUs are available
        if torch.cuda.is_available():
            available_gpus = list(range(torch.cuda.device_count()))
            logging.info(f"Available GPUs: {available_gpus}")
            
            # Filter to only use available GPUs
            gpus = [gpu_id for gpu_id in gpu_ids if gpu_id in available_gpus]
            
            if not gpus:
                logging.warning("None of the specified GPUs are available. Using CPU.")
                model = Qwen3VLVideoEmbedder(args.model_name_or_path, device='cpu')
            else:
                # Use all specified GPUs
                logging.info(f"Using multiple GPUs: {gpus}")
                model = MultiGPUQwen3VLVideoEmbedder(args.model_name_or_path, gpus=gpus)
        else:
            logging.info("CUDA not available. Using CPU")
            model = Qwen3VLVideoEmbedder(args.model_name_or_path, device='cpu')
        
        # Load dataset
        logging.info("Loading MomentSeeker dataset...")
        dataset = load_momentseeker_dataset(args.dataset_dir)
        
        if not dataset:
            logging.error("No data loaded, exiting")
            return
        
        # Process dataset items
        logging.info("Processing dataset items...")
        processed_items = []
        skipped_none_video = 0
        skipped_video_not_found = 0
        
        # Process items in parallel
        from concurrent.futures import ThreadPoolExecutor
        
        def process_item(item):
            src_video_path = item.get('src_video_path')
            
            if src_video_path is None:
                return None, 'none_video'
                
            # Extract video name from path
            video_name = os.path.basename(src_video_path).replace('.mp4', '')
            video_path = os.path.join(args.video_dir, f"{video_name}.mp4")
            
            if not os.path.exists(video_path):
                return None, 'video_not_found'
            
            # Extract query frames if needed
            query_images = []
            query_videos = []
            
            # Handle query image (qry_img_path)
            if 'qry_img_path' in item and item['qry_img_path']:
                qry_img_path = item['qry_img_path']
                # Handle image path
                if isinstance(qry_img_path, str):
                    img_path = os.path.join(args.dataset_dir, qry_img_path)
                    if os.path.exists(img_path):
                        # Load image
                        img = cv2.imread(img_path)
                        if img is not None:
                            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                            query_images.append(img)
            
            # Handle query video (qry_video_path)
            if 'qry_video_path' in item and item['qry_video_path']:
                qry_video_path = item['qry_video_path']
                # Handle video path
                if isinstance(qry_video_path, str):
                    video_path = os.path.join(args.dataset_dir, qry_video_path)
                    if os.path.exists(video_path):
                        # Get video duration
                        cap = cv2.VideoCapture(video_path)
                        if cap.isOpened():
                            fps = cap.get(cv2.CAP_PROP_FPS)
                            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                            duration = total_frames / fps if fps > 0 else 0
                            cap.release()
                            
                            # For query video, use multiple frames for better representation
                            video_frames = extract_video_frames(
                                video_path,
                                start_time=0,
                                end_time=duration,
                                num_frames=16
                            )
                            # Add video frames as video input, not images
                            if video_frames:
                                query_videos.append(video_frames)
            
            # Prepare query input
            has_image = len(query_images) > 0
            has_video = len(query_videos) > 0
            
            query_input = {
                'text': item.get('qry_text', ''),
            }
            
            # Determine task instruction
            if has_video:
                query_input['instruction'] = TASK_INST_QRY_VIDEO
            elif has_image:
                query_input['instruction'] = TASK_INST_QRY_IMG
            else:
                query_input['instruction'] = TASK_INST_QRY_TEXT
            
            # Add images if available
            if query_images:
                # For ti2v, use image path instead of image data
                if 'qry_img_path' in item and item['qry_img_path']:
                    qry_img_path = item['qry_img_path']
                    img_path = os.path.join(args.dataset_dir, qry_img_path)
                    if os.path.exists(img_path):
                        query_input['image'] = img_path
                else:
                    # Fallback: use the loaded image data
                    query_input['image'] = query_images
            
            # Add videos if available
            if query_videos:
                # For tv2v, use the query video frames
                if len(query_videos) > 0:
                    query_input['video'] = query_videos[0]
            
            # Get ground truth time intervals
            gt_intervals = []
            
            if 'answering_time_interval' in item:
                time_interval = item['answering_time_interval']
                if isinstance(time_interval, list):
                    if len(time_interval) == 2 and all(isinstance(x, (int, float)) for x in time_interval):
                        # Single time interval
                        gt_intervals.append((time_interval[0], time_interval[1]))
                    elif all(isinstance(interval, list) and len(interval) == 2 for interval in time_interval):
                        # Multiple time intervals
                        for interval in time_interval:
                            gt_intervals.append((interval[0], interval[1]))
            
            # Add processed data to item
            item['video_name'] = video_name
            item['query_input'] = query_input
            item['gt_intervals'] = gt_intervals  # Store ground truth intervals
            
            return item, None
        
        # Use ThreadPoolExecutor to process items in parallel
        with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
            results = list(tqdm(executor.map(process_item, dataset), desc="Processing dataset items", total=len(dataset)))
        
        # Process results
        for result, status in results:
            if status == 'none_video':
                skipped_none_video += 1
                logging.debug(f"Skipping item with None src_video_path")
            elif status == 'video_not_found':
                skipped_video_not_found += 1
                logging.debug(f"Video not found")
            elif result:
                processed_items.append(result)
        
        # Encode queries in batches
        logging.info("Encoding queries...")
        query_inputs = [item['query_input'] for item in processed_items]
        query_embeddings = []
        
        # Use appropriate batch size for query encoding
        query_batch_size = min(args.batch_size, 16)
        
        # Process queries in batches
        for i in tqdm(range(0, len(query_inputs), query_batch_size), desc="Encoding queries"):
            batch_inputs = query_inputs[i:i+query_batch_size]
            
            max_retries = 3
            retry_count = 0
            current_query_batch_size = query_batch_size
            
            while retry_count < max_retries:
                try:
                    # Clear GPU cache before processing
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        logging.debug("Cleared GPU cache before query batch")
                    
                    # Process batch
                    batch_embeddings = model.encode_input(batch_inputs[:current_query_batch_size])
                    query_embeddings.extend(batch_embeddings)
                    
                    # Clear GPU cache after each batch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        logging.debug(f"Cleared GPU cache after query batch {i}")
                    
                    # If successful, break retry loop
                    break
                except RuntimeError as e:
                    if "out of memory" in str(e):
                        retry_count += 1
                        logging.warning(f"CUDA out of memory (retry {retry_count}/{max_retries}). Reducing query batch size from {current_query_batch_size} to {max(1, current_query_batch_size // 2)}")
                        
                        # Reduce batch size
                        current_query_batch_size = max(1, current_query_batch_size // 2)
                        
                        # Clear GPU cache
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            logging.info("Cleared GPU cache after OOM error")
                    else:
                        # Other errors
                        logging.error(f"Error encoding query batch {i}: {e}")
                        # Add zero embeddings as fallback
                        query_embeddings.extend([np.zeros(1024) for _ in batch_inputs])
                        break
        
        # Assign embeddings back to items
        for item, emb in zip(processed_items, query_embeddings):
            item['query_embedding'] = emb
        
        # Generate candidates
        candidates = generate_candidates(dataset, args.video_dir)
        
        # Stage 1: Lightweight encoding with 1 frame per chunk
        logging.info("Stage 1: Lightweight encoding with 1 frame per chunk...")
        candidate_embeddings_stage1 = []
        
        # Use larger batch size for lightweight encoding
        current_batch_size = min(args.batch_size, 32)
        
        # Process candidates in batches
        for i in tqdm(range(0, len(candidates), current_batch_size), desc="Encoding candidates (Stage 1)"):
            batch_candidates = candidates[i:i+current_batch_size]
            
            # Parallel process video frame extraction
            def process_candidate_stage1(candidate):
                video_path = os.path.join(args.video_dir, f"{candidate['video_name']}.mp4")
                
                # Extract 1 frame per chunk (middle frame) for lightweight processing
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
                    # Add empty input for candidates with no frames
                    return {'frames': []}
            
            # Use ThreadPoolExecutor to process frames in parallel
            with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                batch_inputs = list(executor.map(process_candidate_stage1, batch_candidates))
            
            # Encode batch
            if batch_inputs:
                max_retries = 3
                retry_count = 0
                
                while retry_count < max_retries:
                    try:
                        # Process batch
                        batch_embeddings = model.encode_input(batch_inputs)
                        candidate_embeddings_stage1.extend(batch_embeddings)
                        
                        # Clear GPU cache after each batch
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            logging.debug(f"Cleared GPU cache after batch {i}")
                        
                        # If successful, break retry loop
                        break
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            retry_count += 1
                            logging.warning(f"CUDA out of memory (retry {retry_count}/{max_retries}). Reducing batch size from {current_batch_size} to {max(1, current_batch_size // 2)}")
                            
                            # Reduce batch size
                            current_batch_size = max(1, current_batch_size // 2)
                            
                            # Clear GPU cache
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                                logging.info("Cleared GPU cache after OOM error")
                        else:
                            # Other errors
                            logging.error(f"Error encoding batch {i}: {e}")
                            # Add zero embeddings as fallback
                            candidate_embeddings_stage1.extend([np.zeros(1024) for _ in batch_inputs])
                            break
        
        # Store stage 1 embeddings with candidates
        for candidate, emb in zip(candidates, candidate_embeddings_stage1):
            candidate['embedding_stage1'] = emb
        
        # Stage 2: Dense processing on top-k candidates
        logging.info(f"Stage 2: Dense processing on top-{args.top_k} candidates...")
        pred_dicts = []
        
        for item in tqdm(processed_items, desc="Processing items for Stage 2"):
            video_name = item.get('video_name')
            query_emb = item.get('query_embedding')
            gt_intervals = item.get('gt_intervals', [])
            
            if not query_emb:
                continue
            
            # Get candidates for this video
            video_candidates = [c for c in candidates if c['video_name'] == video_name]
            
            if not video_candidates:
                continue
            
            # Calculate similarities using stage 1 embeddings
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
            
            # Sort candidates by stage 1 similarity
            sorted_indices = np.argsort(similarities_stage1)[::-1]
            sorted_candidates = [video_candidates[i] for i in sorted_indices]
            
            # Select top-k candidates for dense processing
            top_k_candidates = sorted_candidates[:args.top_k]
            
            # Extract frames for top-k candidates with dense strategy
            def process_candidate_stage2(candidate):
                video_path = os.path.join(args.video_dir, f"{candidate['video_name']}.mp4")
                
                # Extract frames with dense strategy (16 frames uniformly sampled)
                frames = extract_video_frames(
                    video_path,
                    start_time=candidate['start_time'],
                    end_time=candidate['end_time'],
                    num_frames=16
                )
                
                if frames:
                    return {'frames': frames}
                else:
                    # Add empty input for candidates with no frames
                    return {'frames': []}
            
            # Use ThreadPoolExecutor to process frames in parallel
            with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
                top_k_inputs = list(executor.map(process_candidate_stage2, top_k_candidates))
            
            # Encode top-k candidates with dense strategy
            if top_k_inputs:
                max_retries = 3
                retry_count = 0
                current_batch_size = min(args.batch_size, 8)  # Smaller batch size for dense processing
                
                while retry_count < max_retries:
                    try:
                        # Process batch
                        top_k_embeddings = model.encode_input(top_k_inputs)
                        
                        # Clear GPU cache after processing
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        
                        # Calculate similarities using stage 2 embeddings
                        similarities_stage2 = []
                        for emb in top_k_embeddings:
                            if emb is not None:
                                sim = np.dot(query_emb, emb) / (
                                    np.linalg.norm(query_emb) * np.linalg.norm(emb) + 1e-8
                                )
                                similarities_stage2.append(sim)
                            else:
                                similarities_stage2.append(-1.0)
                        
                        # Sort top-k candidates by stage 2 similarity
                        sorted_top_k_indices = np.argsort(similarities_stage2)[::-1]
                        sorted_top_k_candidates = [top_k_candidates[i] for i in sorted_top_k_indices]
                        
                        # Get top 5 predictions
                        top5_candidates = sorted_top_k_candidates[:5]
                        pred_starts = [c['start_time'] for c in top5_candidates]
                        pred_ends = [c['end_time'] for c in top5_candidates]
                        
                        # Create prediction dict for evaluate_with_iou function
                        pred_dict = {
                            'video_name': video_name,
                            'gt_intervals': gt_intervals,
                            'pred_starts': pred_starts,
                            'pred_ends': pred_ends,
                            'similarities_stage1': similarities_stage1,
                            'similarities_stage2': similarities_stage2,
                            'sorted_indices': sorted_indices.tolist(),
                            'sorted_top_k_indices': sorted_top_k_indices.tolist()
                        }
                        pred_dicts.append(pred_dict)
                        
                        # If successful, break retry loop
                        break
                    except RuntimeError as e:
                        if "out of memory" in str(e):
                            retry_count += 1
                            logging.warning(f"CUDA out of memory (retry {retry_count}/{max_retries}). Reducing batch size for dense processing")
                            
                            # Clear GPU cache
                            if torch.cuda.is_available():
                                torch.cuda.empty_cache()
                                logging.info("Cleared GPU cache after OOM error")
                        else:
                            # Other errors
                            logging.error(f"Error processing top-k candidates: {e}")
                            # Fallback to stage 1 results
                            top5_candidates = top_k_candidates[:5]
                            pred_starts = [c['start_time'] for c in top5_candidates]
                            pred_ends = [c['end_time'] for c in top5_candidates]
                            
                            pred_dict = {
                                'video_name': video_name,
                                'gt_intervals': gt_intervals,
                                'pred_starts': pred_starts,
                                'pred_ends': pred_ends,
                                'similarities_stage1': similarities_stage1,
                                'sorted_indices': sorted_indices.tolist()
                            }
                            pred_dicts.append(pred_dict)
                            break
            else:
                # Fallback to stage 1 results if no frames extracted
                top5_candidates = top_k_candidates[:5]
                pred_starts = [c['start_time'] for c in top5_candidates]
                pred_ends = [c['end_time'] for c in top5_candidates]
                
                pred_dict = {
                    'video_name': video_name,
                    'gt_intervals': gt_intervals,
                    'pred_starts': pred_starts,
                    'pred_ends': pred_ends,
                    'similarities_stage1': similarities_stage1,
                    'sorted_indices': sorted_indices.tolist()
                }
                pred_dicts.append(pred_dict)
        
        # Log processing statistics
        logging.info(f"Processing statistics:")
        logging.info(f"- Total dataset items: {len(dataset)}")
        logging.info(f"- Skipped items with None video_name: {skipped_none_video}")
        logging.info(f"- Skipped items with video not found: {skipped_video_not_found}")
        logging.info(f"- Successfully processed items: {len(processed_items)}")
        logging.info(f"- Generated candidates: {len(candidates)}")
        logging.info(f"- Top-k candidates per video: {args.top_k}")
        
        # Evaluate - 计算多个IoU阈值下的指标
        logging.info("Evaluating...")
        
        # Calculate metrics for different IoU thresholds
        iou_thresholds = [0.1, 0.3, 0.5]
        result = {}
        
        for iou_threshold in iou_thresholds:
            metrics = evaluate_with_iou(pred_dicts, iou_threshold=iou_threshold)
            result[f"r@1_iou{int(iou_threshold*100)}"] = metrics[f'R@1 (IoU={iou_threshold})']
            result[f"map@5_iou{int(iou_threshold*100)}"] = metrics[f'mAP@5 (IoU={iou_threshold})']
        
        # Print results
        logging.info("Evaluation results:")
        for key, value in result.items():
            logging.info(f"{key}: {value:.4f}")
        
        # Save results with timestamp
        timestamp = time.strftime('%Y%m%d_%H%M%S')
        output_file = os.path.join(args.output_dir, f'momentseeker_results_two_stage_{timestamp}.json')
        
        # Create output directory if it doesn't exist
        os.makedirs(args.output_dir, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=4)
        
        logging.info(f"Results saved to {output_file}")
        
    except Exception as e:
        logging.error(f"Error during evaluation: {e}")
        logging.error(f"Traceback: {sys.exc_info()[2]}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-VL-Embedding on MomentSeeker dataset using two-stage approach")
    
    parser.add_argument('--model_name_or_path', type=str, default='./models/Qwen3-VL-Embedding-2B',
                      help='Path to the Qwen3-VL-Embedding model')
    
    parser.add_argument('--dataset_dir', type=str, default='./MomentSeeker/test_grounding',
                      help='Path to the MomentSeeker dataset')
    
    parser.add_argument('--video_dir', type=str, default='./MomentSeeker/test_grounding/videos',
                      help='Path to the video files')
    
    parser.add_argument('--output_dir', type=str, default='./output/embeddings',
                      help='Directory to save the evaluation results')
    
    parser.add_argument('--batch_size', type=int, default=16,
                      help='Batch size for encoding')
    
    parser.add_argument('--num_workers', type=int, default=8,
                      help='Number of workers for data loading')
    
    parser.add_argument('--gpus', type=str, default='0,1,2,3',
                      help='Comma-separated GPU IDs to use (e.g., 0,1,2,3)')
    
    parser.add_argument('--top_k', type=int, default=10,
                      help='Number of top candidates to select for dense processing in stage 2')

    args = parser.parse_args()
    
    main(args)
