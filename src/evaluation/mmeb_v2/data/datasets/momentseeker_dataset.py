import os
import cv2
import numpy as np

from datasets import load_dataset
from ...constant import EVAL_DATASET_HF_PATH
from .base_eval_dataset import AutoEvalPairDataset, add_metainfo_hook
from ...utils.dataset_utils import load_hf_dataset, sample_dataset
from ...utils.vision_utils.vision_utils import save_frames, load_frames


TASK_INST_QRY_TEXT = "Find the clip that corresponds to the given text."
TASK_INST_QRY_IMG = "Select the video clip that aligns with the given text and image."
TASK_INST_QRY_VIDEO = "Find the clip that corresponds to the given sentence and video segment."
# TASK_INST_TGT = "Understand the content of the provided video clip."

def get_video_duration(video_path):
    """Get video duration using OpenCV."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = frame_count / fps if fps > 0 else 0.0
    cap.release()
    return duration

def generate_candidates_for_video(video_path, chunk_size=10.0):
    """Generate candidate chunks for a video."""
    duration = get_video_duration(video_path)
    candidates = []
    start_time = 0.0
    while start_time + chunk_size <= duration:
        candidates.append({
            'start_time': start_time,
            'end_time': start_time + chunk_size
        })
        start_time += chunk_size
    return candidates, duration

@add_metainfo_hook
def data_prepare_actual(batch_dict, *args, **kwargs):
    """Prepare data for the actual MomentSeeker dataset format."""
    num_video_frames = kwargs.get("num_video_frames", 16)
    video_root = kwargs.get("video_root", "")
    frame_root = kwargs.get("frame_root", "./output/frames")
    dataset_dir = kwargs.get("dataset_dir", "")
    chunk_size = kwargs.get("chunk_size", 10.0)
    
    os.makedirs(frame_root, exist_ok=True)
    
    query_inputs, cand_inputs, dataset_infos = [], [], []
    
    for qry_text, qry_img_path, qry_video_path, src_video_path, answering_time_interval in zip(
        batch_dict.get('qry_text', []),
        batch_dict.get('qry_img_path', []),
        batch_dict.get('qry_video_path', []),
        batch_dict.get('src_video_path', []),
        batch_dict.get('answering_time_interval', [])
    ):
        # Prepare query input
        query_input = {
            "text": qry_text,
        }
        
        # Determine task instruction
        has_image = qry_img_path and qry_img_path.strip()
        has_video = qry_video_path and qry_video_path.strip()
        
        if has_video:
            query_input["instruction"] = TASK_INST_QRY_VIDEO
            # Handle query video
            qry_video_full = os.path.join(dataset_dir, qry_video_path) if dataset_dir else qry_video_path
            if os.path.exists(qry_video_full):
                qry_video_name = os.path.splitext(os.path.basename(qry_video_path))[0]
                qry_frame_dir = os.path.join(frame_root, "query_videos", qry_video_name)
                if not os.path.exists(qry_frame_dir):
                    os.makedirs(qry_frame_dir, exist_ok=True)
                    save_frames(
                        video_path=qry_video_full,
                        frame_dir=qry_frame_dir,
                        max_frames_saved=num_video_frames
                    )
                qry_frame_paths = load_frames(qry_frame_dir)
                query_input["video"] = qry_frame_paths
        elif has_image:
            query_input["instruction"] = TASK_INST_QRY_IMG
            # Handle query image
            qry_img_full = os.path.join(dataset_dir, qry_img_path) if dataset_dir else qry_img_path
            if os.path.exists(qry_img_full):
                query_input["image"] = qry_img_full
        else:
            query_input["instruction"] = TASK_INST_QRY_TEXT
        
        query_inputs.append(query_input)
        
        # Process source video and generate candidates
        video_full_path = os.path.join(video_root, os.path.basename(src_video_path)) if video_root else src_video_path
        if not os.path.exists(video_full_path):
            video_full_path = os.path.join(dataset_dir, src_video_path) if dataset_dir else src_video_path
        
        video_name = os.path.splitext(os.path.basename(src_video_path))[0]
        
        # Generate candidates
        candidates, video_duration = generate_candidates_for_video(video_full_path, chunk_size=chunk_size)
        
        # Process ground truth intervals
        gt_intervals = []
        if isinstance(answering_time_interval, list):
            if len(answering_time_interval) > 0 and isinstance(answering_time_interval[0], list):
                # Multiple intervals
                for interval in answering_time_interval:
                    if len(interval) == 2:
                        gt_intervals.append((interval[0], interval[1]))
            elif len(answering_time_interval) == 2:
                # Single interval
                gt_intervals.append((answering_time_interval[0], answering_time_interval[1]))
        
        # Prepare candidate inputs and find positive candidate
        cand_list = []
        cand_clip_names = []
        pos_clip_name = None
        
        video_frame_dir = os.path.join(frame_root, "videos", video_name)
        if not os.path.exists(video_frame_dir):
            os.makedirs(video_frame_dir, exist_ok=True)
            save_frames(
                video_path=video_full_path,
                frame_dir=video_frame_dir,
                max_frames_saved=None  # Save all frames
            )
        
        all_frames = load_frames(video_frame_dir)
        
        for idx, candidate in enumerate(candidates):
            # Extract frames for this candidate
            start_time = candidate['start_time']
            end_time = candidate['end_time']
            
            # Sample frames for this candidate
            candidate_frames = []
            fps = len(all_frames) / video_duration if video_duration > 0 else 1
            start_idx = int(start_time * fps)
            end_idx = int(end_time * fps)
            start_idx = max(0, start_idx)
            end_idx = min(len(all_frames), end_idx)
            
            if end_idx > start_idx:
                # Sample frames from this interval
                step = max(1, (end_idx - start_idx) // num_video_frames)
                candidate_frames = all_frames[start_idx:end_idx:step]
                # Ensure we have at least some frames
                if not candidate_frames and start_idx < len(all_frames):
                    candidate_frames = [all_frames[start_idx]]
            
            cand_clip_name = f"{video_name}_chunk_{idx:04d}"
            cand_list.append({
                "video": candidate_frames,
            })
            cand_clip_names.append(cand_clip_name)
            
            # Check if this is the positive candidate
            if pos_clip_name is None and gt_intervals:
                for gt_start, gt_end in gt_intervals:
                    # Calculate overlap
                    overlap_start = max(start_time, gt_start)
                    overlap_end = min(end_time, gt_end)
                    if overlap_end > overlap_start:
                        pos_clip_name = cand_clip_name
                        break
        
        # If no positive found, use the one with maximum IoU
        if pos_clip_name is None and gt_intervals:
            best_iou = 0
            for idx, (candidate, cand_name) in enumerate(zip(candidates, cand_clip_names)):
                start_time = candidate['start_time']
                end_time = candidate['end_time']
                for gt_start, gt_end in gt_intervals:
                    intersection = max(0, min(end_time, gt_end) - max(start_time, gt_start))
                    union = max(end_time, gt_end) - min(start_time, gt_start)
                    iou = intersection / union if union > 0 else 0
                    if iou > best_iou:
                        best_iou = iou
                        pos_clip_name = cand_name
        
        cand_inputs.append(cand_list)
        dataset_infos.append({
            "cand_names": cand_clip_names,
            "label_name": pos_clip_name or cand_clip_names[0] if cand_clip_names else "",
        })
    
    return {
        "query_input": query_inputs,
        "cand_input": cand_inputs,
        "dataset_infos": dataset_infos,
    }


@add_metainfo_hook
def data_prepare(batch_dict, *args, **kwargs):
    num_video_frames = kwargs["num_video_frames"]
    video_root = kwargs["video_root"]
    clip_root = kwargs["clip_root"]
    frame_root = kwargs["frame_root"]

    query_inputs, cand_inputs, dataset_infos = [], [], []
    
    for query, positive_frames, negative_frames, input_frames in zip(
        batch_dict['query'],
        batch_dict["positive_frames"],
        batch_dict["negative_frames"],
        batch_dict["input_frames"]
    ):
        if input_frames.endswith(".mp4"):
            query_video_name = input_frames.split(".mp4")[0].replace("/", "_")
            query_frame_dir = os.path.join(frame_root, "video_frames", query_video_name)
            if not os.path.exists(query_frame_dir):
                query_video_path = os.path.join(video_root, input_frames)
                save_frames(
                    video_path=query_video_path,
                    frame_dir=query_frame_dir,
                    max_frames_saved=num_video_frames
                )
            qry_frame_paths = load_frames(query_frame_dir)
            query_inputs.append({
                "text": query,
                "video": qry_frame_paths,
                "instruction": TASK_INST_QRY_VIDEO,
            })
        elif input_frames.endswith(".jpg"):
            input_image_path = os.path.join(frame_root, "", f"query_{input_frames}")
            query_inputs.append({
                "text": query,
                "image": input_image_path,
                "instruction": TASK_INST_QRY_IMG,
            })
        else:
            query_inputs.append({
                "text": query,
                "instruction": TASK_INST_QRY_TEXT,
            })

        pos_clip_paths = [entry["output_path"] for entry in positive_frames]
        neg_clip_paths = [entry["output_path"] for entry in negative_frames]

        pos_clip_name = []
        cand_clip_names = []
        cand_list = []
        
        for path in pos_clip_paths:
            cand_clip_name = path.replace("/", "_").split(".mp4")[0]
            cand_clip_frame_dir = os.path.join(frame_root, "video_frames", cand_clip_name)
            if not os.path.exists(cand_clip_frame_dir):
                cand_clip_abs_path = os.path.join(clip_root, path)
                save_frames(
                    video_path=cand_clip_abs_path,
                    frame_dir=cand_clip_frame_dir,
                    max_frames_saved=num_video_frames
                )
            pos_clip_frames = load_frames(cand_clip_frame_dir)
            cand_list.append({
                "video": pos_clip_frames,
                # "instruction": TASK_INST_TGT,
            })
            cand_clip_names.append(cand_clip_frame_dir)
            pos_clip_name.append(cand_clip_frame_dir)
        
        for path in neg_clip_paths:
            cand_clip_name = path.replace("/", "_").split(".mp4")[0]
            cand_clip_frame_dir = os.path.join(frame_root, "video_frames", cand_clip_name)
            if not os.path.exists(cand_clip_frame_dir):
                cand_clip_abs_path = os.path.join(clip_root, path)
                save_frames(
                    video_path=cand_clip_abs_path,
                    frame_dir=cand_clip_frame_dir,
                    max_frames_saved=num_video_frames
                )
            neg_clip_frames = load_frames(cand_clip_frame_dir)
            cand_list.append({
                "video": neg_clip_frames,
                # "instruction": TASK_INST_TGT,
            })
            cand_clip_names.append(cand_clip_frame_dir)

        cand_inputs.append(cand_list)
        dataset_infos.append({
            "cand_names": cand_clip_names,
            "label_name": pos_clip_name,
        })

    return {
        "query_input": query_inputs,
        "cand_input": cand_inputs,
        "dataset_infos": dataset_infos,
    }


DATASET_PARSER_NAME = "momentseeker"


@AutoEvalPairDataset.register(DATASET_PARSER_NAME)
def load_momentseeker_dataset(model_args, data_args, *args, **kwargs):
    if kwargs.get("data_path", None) is not None:
        dataset = load_dataset("json", data_files=kwargs["data_path"])
        dataset = dataset["train"]
    else:
        dataset = load_hf_dataset(EVAL_DATASET_HF_PATH[kwargs['dataset_name']])
    dataset = sample_dataset(dataset, **kwargs)

    kwargs['global_dataset_name'] = kwargs['dataset_name'] if kwargs['dataset_name'] else DATASET_PARSER_NAME

    dataset = dataset.map(
        lambda x: data_prepare(x, **kwargs),
        batched=True,
        batch_size=2048,
        num_proc=1,
        drop_last_batch=False,
        load_from_cache_file=False,
        keep_in_memory=True,
    )
    dataset = dataset.select_columns(["query_input", "cand_input", "dataset_infos"])
    return dataset, None


DATASET_PARSER_NAME_ACTUAL = "momentseeker_actual"


@AutoEvalPairDataset.register(DATASET_PARSER_NAME_ACTUAL)
def load_momentseeker_actual_dataset(model_args, data_args, *args, **kwargs):
    if kwargs.get("data_path", None) is not None:
        dataset = load_dataset("json", data_files=kwargs["data_path"])
        dataset = dataset["train"]
    else:
        dataset = load_hf_dataset(EVAL_DATASET_HF_PATH[kwargs['dataset_name']])
    dataset = sample_dataset(dataset, **kwargs)

    kwargs['global_dataset_name'] = kwargs['dataset_name'] if kwargs['dataset_name'] else DATASET_PARSER_NAME_ACTUAL

    dataset = dataset.map(
        lambda x: data_prepare_actual(x, **kwargs),
        batched=True,
        batch_size=32,
        num_proc=1,
        drop_last_batch=False,
        load_from_cache_file=False,
        keep_in_memory=True,
    )
    dataset = dataset.select_columns(["query_input", "cand_input", "dataset_infos"])
    return dataset, None