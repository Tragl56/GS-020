"""Build conservative near-duplicate groups before splitting a dataset."""
import csv
import json
from collections import Counter, defaultdict

import numpy as np
from PIL import Image, ImageOps

from analyze import candidates, difference_hash


def rgb_thumbnail(path):
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB').resize((64, 64)), dtype=np.int16)


def group_images(root, rows):
    """Group dHash distance <= 3 and RGB mean absolute difference <= 20/255.

    Threshold is informed by a small review of the old split, not a guarantee of
    finding all duplicates. Exclude mixed-label components; keep one file from
    each single-label component. Original bytes already deduplicated by inventory.
    """
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(i, j):
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
    hashes = []
    for i, row in enumerate(rows):
        with Image.open(root / row['path']) as image:
            hashes.append(difference_hash(image))
        if (i + 1) % 2000 == 0:
            print(f'Grouping: hashed {i + 1}/{len(rows)}', flush=True)
    # Unique artificial split for every row makes candidates() compare all pairs,
    # including pairs that happened to share a split in the old experiment.
    every_row = [{'split': i} for i in range(len(rows))]
    possible, links = 0, []
    for a, b, distance in candidates(hashes, every_row):
        possible += 1
        mean_difference = float(np.abs(rgb_thumbnail(root / rows[a]['path']) - rgb_thumbnail(root / rows[b]['path'])).mean())
        if mean_difference <= 20:
            union(a, b)
            links.append({'sha256_a': rows[a]['sha256'], 'sha256_b': rows[b]['sha256'],
                          'dhash_distance': distance, 'rgb_mean_difference': mean_difference})
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    selected, memberships = [], []
    stats = Counter()
    for members in sorted(groups.values(), key=lambda group: rows[group[0]]['sha256']):
        labels = {rows[i]['label'] for i in members}
        group_id = min(rows[i]['sha256'] for i in members)
        conflict = len(labels) > 1
        chosen = min(members, key=lambda i: rows[i]['sha256']) if not conflict else None
        if len(members) > 1:
            stats['multi_image_groups'] += 1
            stats['images_in_multi_image_groups'] += len(members)
        if conflict:
            stats['conflicting_groups_excluded'] += 1
            stats['conflicting_images_excluded'] += len(members)
        else:
            selected.append(rows[chosen])
            stats['same_label_copies_removed'] += len(members) - 1
        for i in members:
            memberships.append({'group_id': group_id, 'path': rows[i]['path'], 'label': rows[i]['label'],
                                'sha256': rows[i]['sha256'],
                                'status': 'conflicting_label' if conflict else 'selected' if i == chosen else 'near_copy'})
    summary = {'method': 'dHash Hamming <= 3 and 64x64 RGB mean absolute difference <= 20/255; transitive components',
               'input_images': len(rows), 'dhash_candidate_pairs': possible, 'accepted_links': len(links),
               'total_groups': len(groups), 'selected_images': len(selected), **stats}
    return selected, memberships, links, summary


def save_groups(output, memberships, links, summary):
    with (output / 'near_duplicate_groups.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['group_id', 'path', 'label', 'sha256', 'status'])
        writer.writeheader()
        writer.writerows(memberships)
    (output / 'near_duplicate_links.json').write_text(json.dumps(links, indent=2), encoding='utf-8')
    (output / 'near_duplicate_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
