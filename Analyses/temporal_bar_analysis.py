#!/usr/bin/env python3
import os
import sys
import json
import random
import argparse
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib import rcParams
from tqdm.auto import tqdm

_tnr_path = '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf'
if os.path.exists(_tnr_path):
    fm.fontManager.addfont(_tnr_path)
rcParams['font.family'] = 'Times New Roman'
rcParams['mathtext.fontset'] = 'stix'

os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['OPENCV_FFMPEG_LOGLEVEL'] = '-8'
os.environ['OPENCV_LOG_LEVEL'] = 'ERROR'
os.environ['MPLCONFIGDIR'] = '/tmp/matplotlib_cache'

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.models.qwen3_vl_embedding import Qwen3VLEmbedder

TASK_INST_QRY_TEXT = "Find the clip that corresponds to the given text."
TASK_INST_QRY_IMG = "Select the video clip that aligns with the given text and image."
TASK_INST_QRY_VIDEO = "Find the clip that corresponds to the given sentence and video segment."

DELTA_RANGE = [-10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10]


def extract_video_frames(video_path, start_time, end_time, fps=1):
    frames = []
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Warning: Cannot open video {video_path}")
            return frames

        fps_video = cap.get(cv2.CAP_PROP_FPS)
        if fps_video <= 0:
            print(f"Warning: Invalid FPS {fps_video} for {video_path}")
            cap.release()
            return frames

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps_video if fps_video > 0 else 0

        start_time = max(0, start_time)
        end_time = min(end_time, duration)

        if start_time >= end_time:
            cap.release()
            return frames

        start_frame = int(start_time * fps_video)
        end_frame = int(end_time * fps_video)
        step = max(1, int(fps_video / fps))

        read_failures = 0
        for frame_idx in range(start_frame, end_frame, step):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                from PIL import Image
                frames.append(Image.fromarray(frame))
            else:
                read_failures += 1
                if read_failures > 5:
                    print(f"Warning: Too many read failures ({read_failures}) for {video_path}")
                    break

        cap.release()
        if len(frames) == 0:
            print(f"Warning: No frames extracted from {video_path} [{start_time:.1f}s-{end_time:.1f}s]")
    except Exception as e:
        print(f"Error extracting frames from {video_path}: {e}")
    return frames


def get_video_duration(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total_frames / fps if fps > 0 else 0


def load_momentseeker_samples(data_dir, video_dir, n_samples, seed=42):
    random.seed(seed)
    all_items = []
    max_shift = max(abs(d) for d in DELTA_RANGE)

    for filename in ['t2v.json', 'ti2v.json', 'tv2v.json']:
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            continue
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, list):
            data = [data]
        for item in data:
            intervals = item.get('answering_time_interval', [])
            if not intervals:
                continue
            src_video_path = item.get('src_video_path', '')
            video_name = os.path.basename(src_video_path).replace('.mp4', '')
            video_path = os.path.join(video_dir, f"{video_name}.mp4")
            if not os.path.exists(video_path):
                continue

            video_dur = get_video_duration(video_path)
            if video_dur <= 0:
                continue

            for interval in intervals:
                if isinstance(interval, list) and len(interval) == 2:
                    start, end = interval[0], interval[1]
                    if start >= max_shift and end + max_shift <= video_dur:
                        all_items.append({
                            'video_path': video_path,
                            'gt_start': start,
                            'gt_end': end,
                            'qry_text': item.get('qry_text', ''),
                            'qry_img_path': item.get('qry_img_path', ''),
                            'qry_video_path': item.get('qry_video_path', ''),
                            'data_dir': data_dir,
                            'type': filename.replace('.json', ''),
                        })

    if len(all_items) > n_samples:
        all_items = random.sample(all_items, n_samples)
    print(f"MomentSeeker: Loaded {len(all_items)} valid samples (filtered edge cases)")
    return all_items


def load_longvale_samples(json_path, video_dir, n_samples, seed=42):
    random.seed(seed)
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    all_items = []
    max_shift = max(abs(d) for d in DELTA_RANGE)

    for video_id, item in data.items():
        timestamps = item.get('timestamps', [])
        sentences = item.get('sentences', [])
        video_path = os.path.join(video_dir, f"{video_id}.mp4")
        if not os.path.exists(video_path):
            continue

        video_dur = get_video_duration(video_path)
        if video_dur <= 0:
            continue

        for i, ts in enumerate(timestamps):
            if isinstance(ts, list) and len(ts) == 2:
                start, end = ts[0], ts[1]
                if start >= max_shift and end + max_shift <= video_dur:
                    text = sentences[i] if i < len(sentences) else ''
                    all_items.append({
                        'video_path': video_path,
                        'gt_start': start,
                        'gt_end': end,
                        'qry_text': text,
                        'type': 'longvale',
                    })

    if len(all_items) > n_samples:
        all_items = random.sample(all_items, n_samples)
    print(f"LongVALE: Loaded {len(all_items)} valid samples (filtered edge cases)")
    return all_items


def build_query_input(item):
    query_input = {'text': item['qry_text']}

    has_image = bool(item.get('qry_img_path'))
    has_video = bool(item.get('qry_video_path'))

    if has_video:
        query_input['instruction'] = TASK_INST_QRY_VIDEO
        qry_video_path = os.path.join(item['data_dir'], item['qry_video_path'])
        if os.path.exists(qry_video_path):
            dur = get_video_duration(qry_video_path)
            frames = extract_video_frames(qry_video_path, 0, dur, fps=1)
            if frames:
                query_input['video'] = frames
    elif has_image:
        query_input['instruction'] = TASK_INST_QRY_IMG
        img_path = os.path.join(item['data_dir'], item['qry_img_path'])
        if os.path.exists(img_path):
            query_input['image'] = img_path
    else:
        query_input['instruction'] = TASK_INST_QRY_TEXT

    return query_input


def compute_sensitivity(model, items, batch_size=4):
    all_relative_scores = []
    stats = {
        'total': len(items),
        'video_errors': 0,
        'query_encoding_errors': 0,
        'candidate_encoding_errors': 0,
        'insufficient_frames': 0,
        'no_valid_deltas': 0,
        'no_baseline': 0,
        'success': 0,
    }

    for item in tqdm(items, desc="Computing sensitivity"):
        video_path = item['video_path']
        gt_start = item['gt_start']
        gt_end = item['gt_end']
        video_dur = get_video_duration(video_path)

        if video_dur <= 0:
            stats['video_errors'] += 1
            continue

        query_input = build_query_input(item)

        try:
            query_emb = model.process([query_input])
            if isinstance(query_emb, torch.Tensor):
                query_emb = query_emb.float().cpu().numpy()
        except Exception as e:
            stats['query_encoding_errors'] += 1
            print(f"Error encoding query for {video_path}: {e}")
            continue

        candidate_inputs = []
        valid_deltas = []

        for dt in DELTA_RANGE:
            shifted_start = gt_start + dt
            shifted_end = gt_end + dt

            if shifted_start < 0 or shifted_end > video_dur or shifted_start >= shifted_end:
                continue

            frames = extract_video_frames(video_path, shifted_start, shifted_end, fps=1)
            if not frames:
                continue

            candidate_inputs.append({'text': '', 'video': frames})
            valid_deltas.append(dt)

        if not valid_deltas:
            stats['insufficient_frames'] += 1
            continue

        scores_for_deltas = {}
        for i in range(0, len(candidate_inputs), batch_size):
            batch_inputs = candidate_inputs[i:i + batch_size]
            batch_deltas = valid_deltas[i:i + batch_size]

            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cand_emb = model.process(batch_inputs)
                if isinstance(cand_emb, torch.Tensor):
                    cand_emb = cand_emb.float().cpu().numpy()

                for j, dt in enumerate(batch_deltas):
                    sim = float(np.dot(query_emb[0], cand_emb[j]) /
                                (np.linalg.norm(query_emb[0]) * np.linalg.norm(cand_emb[j]) + 1e-8))
                    scores_for_deltas[dt] = sim
            except Exception as e:
                stats['candidate_encoding_errors'] += 1
                print(f"Error encoding candidates for {video_path}: {e}")
                continue

        if 0 not in scores_for_deltas:
            stats['no_baseline'] += 1
            continue

        baseline = scores_for_deltas[0]
        if abs(baseline) < 1e-8:
            stats['no_baseline'] += 1
            continue

        relative = {}
        for dt, score in scores_for_deltas.items():
            relative[dt] = score / baseline

        all_relative_scores.append(relative)
        stats['success'] += 1

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\n" + "="*50)
    print("Processing Statistics:")
    print(f"  Total samples:           {stats['total']}")
    print(f"  Video errors:            {stats['video_errors']}")
    print(f"  Query encoding errors:   {stats['query_encoding_errors']}")
    print(f"  Candidate encoding errors: {stats['candidate_encoding_errors']}")
    print(f"  Insufficient frames:     {stats['insufficient_frames']}")
    print(f"  No valid deltas:         {stats['no_valid_deltas']}")
    print(f"  No baseline (Δt=0):       {stats['no_baseline']}")
    print(f"  Successful:              {stats['success']} ({stats['success']/stats['total']*100:.1f}%)")
    print("="*50 + "\n")

    return all_relative_scores


def plot_sensitivity(momentseeker_scores, longvale_scores, output_path):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 12))

    for ax, scores, title in [
        (ax1, momentseeker_scores, 'MomentSeeker'),
        (ax2, longvale_scores, 'LongVALE'),
    ]:
        per_delta_values = {dt: [] for dt in DELTA_RANGE}

        for sample in scores:
            for dt in DELTA_RANGE:
                if dt in sample:
                    per_delta_values[dt].append(sample[dt])

        means = []
        stds = []
        valid_deltas = []

        for dt in DELTA_RANGE:
            vals = per_delta_values[dt]
            if len(vals) > 0:
                means.append(np.mean(vals))
                stds.append(np.std(vals))
                valid_deltas.append(dt)

        means = np.array(means)
        stds = np.array(stds)
        valid_deltas = np.array(valid_deltas)

        medium_green = '#32CD32'
        x = np.arange(len(valid_deltas))
        
        means = np.array(means)
        stds = np.array(stds)
        
        ax.bar(x, means, color=medium_green, alpha=0.8, width=0.6, label='Mean')
        
        for i, (mean, std) in enumerate(zip(means, stds)):
            lower = mean - 0.5 * std
            upper = mean + 0.5 * std
            ax.plot([x[i], x[i]], [lower, upper], color='black', linewidth=3)
            ax.plot([x[i]-0.15, x[i]+0.15], [lower, lower], color='black', linewidth=2)
            ax.plot([x[i]-0.15, x[i]+0.15], [upper, upper], color='black', linewidth=2)

        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, linewidth=1)

        ax.set_xlabel(f'{title}: Temporal Boundary Shift $\\Delta t$ (s)', fontsize=36)
        ax.set_ylabel('Relative Similarity Score', fontsize=36)
        ax.set_xticks(x)
        ax.set_xticklabels([f'{dt}s' for dt in valid_deltas])
        ax.tick_params(axis='both', which='major', labelsize=28)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{x:.2f}'))
        ax.legend(fontsize=30, loc='lower right')

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(True)
        ax.spines['bottom'].set_visible(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Plot saved to {output_path}")


def main(args):
    print(f"Loading model from {args.model_path}...")
    model = Qwen3VLEmbedder(model_name_or_path=args.model_path, device=f'cuda:{args.gpu}')

    print("Loading MomentSeeker samples...")
    ms_items = load_momentseeker_samples(
        args.momentseeker_dir,
        os.path.join(args.momentseeker_dir, 'videos'),
        args.n_samples,
        seed=args.seed,
    )
    print(f"  Loaded {len(ms_items)} MomentSeeker samples")

    print("Loading LongVALE samples...")
    lv_items = load_longvale_samples(
        os.path.join(args.longvale_dir, 'longvale-annotations-eval.json'),
        os.path.join(args.longvale_dir, 'video_test_1171'),
        args.n_samples,
        seed=args.seed,
    )
    print(f"  Loaded {len(lv_items)} LongVALE samples")

    print("\nComputing MomentSeeker sensitivity...")
    ms_scores = compute_sensitivity(model, ms_items, batch_size=args.batch_size)
    print(f"  Got {len(ms_scores)} valid MomentSeeker results")

    print("\nComputing LongVALE sensitivity...")
    lv_scores = compute_sensitivity(model, lv_items, batch_size=args.batch_size)
    print(f"  Got {len(lv_scores)} valid LongVALE results")

    print("\nPlotting...")
    plot_sensitivity(ms_scores, lv_scores, args.output)

    results = {
        'momentseeker_scores': [{str(k): v for k, v in s.items()} for s in ms_scores],
        'longvale_scores': [{str(k): v for k, v in s.items()} for s in lv_scores],
    }
    json_path = args.output.replace('.png', '.json')
    with open(json_path, 'w') as f:
        json.dump(results, f)
    print(f"Raw scores saved to {json_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Temporal Sensitivity Analysis")
    parser.add_argument('--model_path', type=str, default='./models/Qwen3-VL-Embedding-2B')
    parser.add_argument('--momentseeker_dir', type=str, default='./MomentSeeker/test_grounding')
    parser.add_argument('--longvale_dir', type=str, default='./LongVALE/test_grounding')
    parser.add_argument('--n_samples', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=str, default='./temporal_bar.png')
    args = parser.parse_args()
    main(args)
