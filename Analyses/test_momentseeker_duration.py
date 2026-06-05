#!/usr/bin/env python3
import json
import os
from collections import defaultdict


def analyze_duration_distribution(data_dir):
    buckets = {
        '<5s': 0,
        '[5s-10s)': 0,
        '[10s-20s)': 0,
        '>=20s': 0,
    }

    stats_by_type = {}
    all_durations = []

    for filename in sorted(os.listdir(data_dir)):
        if not filename.endswith('.json') or filename == 'croissant.json':
            continue
        filepath = os.path.join(data_dir, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        if not isinstance(data, list):
            data = [data]

        type_name = filename.replace('.json', '')
        type_durations = []

        for item in data:
            intervals = item.get('answering_time_interval', [])
            if not intervals:
                continue
            for interval in intervals:
                if isinstance(interval, list) and len(interval) == 2:
                    start, end = interval[0], interval[1]
                    duration = end - start
                    type_durations.append(duration)
                    all_durations.append(duration)

                    if duration < 5:
                        buckets['<5s'] += 1
                    elif duration < 10:
                        buckets['[5s-10s)'] += 1
                    elif duration < 20:
                        buckets['[10s-20s)'] += 1
                    else:
                        buckets['>=20s'] += 1

        if type_durations:
            stats_by_type[type_name] = {
                'count': len(type_durations),
                'durations': type_durations,
                'mean': sum(type_durations) / len(type_durations),
                'min': min(type_durations),
                'max': max(type_durations),
            }

    total_intervals = len(all_durations)

    print("=" * 60)
    print("Overall Duration Distribution")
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
        print(f"Min duration:   {min(all_durations):.2f}s")
        print(f"Max duration:   {max(all_durations):.2f}s")
        print(f"Mean duration: {sum(all_durations) / len(all_durations):.2f}s")
        sorted_d = sorted(all_durations)
        mid = len(sorted_d) // 2
        median = (sorted_d[mid - 1] + sorted_d[mid]) / 2 if len(sorted_d) % 2 == 0 else sorted_d[mid]
        print(f"Median duration: {median:.2f}s")

    print()
    print("=" * 60)
    print("Results by Type (t2v / ti2v / tv2v)")
    print("=" * 60)

    for type_name in ['t2v', 'ti2v', 'tv2v']:
        if type_name not in stats_by_type:
            continue
        stats = stats_by_type[type_name]
        durations = stats['durations']
        type_buckets = {'<5s': 0, '[5s-10s)': 0, '[10s-20s)': 0, '>=20s': 0}

        for d in durations:
            if d < 5:
                type_buckets['<5s'] += 1
            elif d < 10:
                type_buckets['[5s-10s)'] += 1
            elif d < 20:
                type_buckets['[10s-20s)'] += 1
            else:
                type_buckets['>=20s'] += 1

        print(f"\n--- {type_name.upper()} (count: {stats['count']}) ---")
        print(f"{'Bucket':<15} {'Count':>8} {'Percentage':>12}")
        print('-' * 36)
        for bucket, count in type_buckets.items():
            pct = count / len(durations) * 100 if len(durations) > 0 else 0
            print(f"{bucket:<15} {count:>8} {pct:>11.2f}%")
        print('-' * 36)
        print(f"{'Mean':<15} {stats['mean']:>8.2f}s")
        print(f"{'Min':<15} {stats['min']:>8.2f}s")
        print(f"{'Max':<15} {stats['max']:>8.2f}s")


if __name__ == '__main__':
    data_dir = './MomentSeeker/test_grounding'
    analyze_duration_distribution(data_dir)
