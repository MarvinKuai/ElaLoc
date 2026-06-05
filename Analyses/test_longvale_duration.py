#!/usr/bin/env python3
import json


def analyze_longvale_distribution(json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    buckets = {
        '<5s': 0,
        '[5s-10s)': 0,
        '[10s-20s)': 0,
        '>=20s': 0,
    }
    all_durations = []

    for video_id, item in data.items():
        timestamps = item.get('timestamps', [])
        if not timestamps:
            continue
        for ts in timestamps:
            if isinstance(ts, list) and len(ts) == 2:
                start, end = ts[0], ts[1]
                duration = end - start
                all_durations.append(duration)

                if duration < 5:
                    buckets['<5s'] += 1
                elif duration < 10:
                    buckets['[5s-10s)'] += 1
                elif duration < 20:
                    buckets['[10s-20s)'] += 1
                else:
                    buckets['>=20s'] += 1

    total_intervals = len(all_durations)

    print("=" * 60)
    print("LongVALE Duration Distribution")
    print("=" * 60)
    print(f"{'Bucket':<15} {'Count':>8} {'Percentage':>12}")
    print('-' * 36)
    for bucket, count in buckets.items():
        pct = count / total_intervals * 100 if total_intervals > 0 else 0
        print(f"{bucket:<15} {count:>8} {pct:>11.2f}%")
    print('-' * 36)
    print(f"{'Total':<15} {total_intervals:>8}")
    print()

    if all_durations:
        print(f"Min duration:    {min(all_durations):.2f}s")
        print(f"Max duration:    {max(all_durations):.2f}s")
        print(f"Mean duration:   {sum(all_durations) / len(all_durations):.2f}s")
        sorted_d = sorted(all_durations)
        mid = len(sorted_d) // 2
        median = (sorted_d[mid - 1] + sorted_d[mid]) / 2 if len(sorted_d) % 2 == 0 else sorted_d[mid]
        print(f"Median duration: {median:.2f}s")


if __name__ == '__main__':
    json_path = './LongVALE/test_grounding/longvale-annotations-eval.json'
    analyze_longvale_distribution(json_path)