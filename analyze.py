"""Audit cross-split visual similarity and summarize recorded classification errors."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def difference_hash(image):
    """64-bit dHash; similar hashes are candidates, not proof of duplication."""
    image = ImageOps.exif_transpose(image).convert('L').resize((9, 8), Image.Resampling.LANCZOS)
    pixels = np.asarray(image)
    value = 0
    for bit in (pixels[:, 1:] > pixels[:, :-1]).flat:
        value = (value << 1) | int(bit)
    return value


def candidates(hashes, rows, threshold=3):
    """Find every cross-split pair within Hamming distance <= 3.

    Four 16-bit blocks guarantee at least one exact block match for such pairs.
    """
    if threshold != 3:
        raise ValueError('Only threshold 3 is supported by the four-block index')
    buckets = [defaultdict(list) for _ in range(4)]
    for i, value in enumerate(hashes):
        possible = set()
        for part in range(4):
            key = (value >> (16 * part)) & 65535
            possible.update(buckets[part][key])
            buckets[part][key].append(i)
        for j in sorted(possible):
            if rows[i]['split'] != rows[j]['split']:
                distance = (value ^ hashes[j]).bit_count()
                if distance <= threshold:
                    yield j, i, distance


def audit(data, manifest, output):
    with manifest.open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    hashes = []
    for i, row in enumerate(rows):
        path = data / row['path']
        if hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Hash differs from manifest: {row["path"]}')
        with Image.open(path) as image:
            hashes.append(difference_hash(image))
        if (i + 1) % 2000 == 0:
            print(f'Hashed {i + 1}/{len(rows)} images', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    pairs, split_counts, distances = 0, Counter(), Counter()
    images = defaultdict(set)
    different_labels = 0
    with (output / 'candidate_pairs.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['split_1', 'path_1', 'label_1', 'split_2', 'path_2', 'label_2', 'distance'])
        for a, b, distance in candidates(hashes, rows):
            x, y = rows[a], rows[b]
            writer.writerow([x['split'], x['path'], x['label'], y['split'], y['path'], y['label'], distance])
            pairs += 1
            split_counts[' vs '.join(sorted((x['split'], y['split'])))] += 1
            distances[str(distance)] += 1
            different_labels += x['label'] != y['label']
            for row in (x, y):
                images[row['split']].add(row['path'])
    report = {'method': '64-bit dHash, cross-split Hamming distance <= 3; candidates require visual review',
              'images_checked': len(rows), 'candidate_pairs': pairs, 'pairs_by_split': dict(split_counts),
              'pairs_by_distance': dict(sorted(distances.items())), 'different_label_pairs': different_labels,
              'unique_images_in_candidates_by_split': {k: len(v) for k, v in sorted(images.items())}}
    (output / 'similarity_summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, indent=2, ensure_ascii=False))


def errors(run):
    classes = json.loads((run / 'classes.json').read_text(encoding='utf-8'))
    metrics = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
    matrix = np.loadtxt(run / 'confusion_matrix.csv', delimiter=',', skiprows=1, dtype=int)
    if matrix.shape != (len(classes), len(classes)):
        raise ValueError('Confusion matrix and class list differ')
    errors = sorted((int(matrix[i, j]), classes[i], classes[j]) for i in range(len(classes))
                    for j in range(len(classes)) if i != j and matrix[i, j] > 0)
    majority = max(metrics['class_counts']['train'], key=metrics['class_counts']['train'].get)
    return {'top_errors': [{'count': n, 'actual': actual, 'predicted': pred}
                           for n, actual, pred in reversed(errors[-10:])],
            'majority_train_class': majority,
            'majority_baseline_test_accuracy': metrics['class_counts']['test'].get(majority, 0) / matrix.sum(),
            'test_errors': int(matrix.sum() - np.trace(matrix))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('results/run-2026-12-18'))
    parser.add_argument('--data', type=Path, help='Original dataset directory; required for similarity audit')
    parser.add_argument('--output', type=Path, default=Path('outputs/analysis'))
    args = parser.parse_args()
    print(json.dumps(errors(args.run), indent=2, ensure_ascii=False), flush=True)
    if args.data:
        audit(args.data, args.run / 'split_manifest.csv', args.output)


if __name__ == '__main__':
    main()
