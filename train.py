"""Train a reproducible multiclass image classifier without touching the test split."""
import argparse
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('KERAS_HOME', str(Path(__file__).resolve().parent / '.cache' / 'keras'))
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import tensorflow as tf

SEED = 42
SIZE = 96
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def inventory(root):
    """Keep one copy of each exact image; reject conflicting labels and corrupt files."""
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    if len(classes) < 2:
        raise ValueError('Expected one directory per class, with at least two classes')
    groups = defaultdict(list)
    invalid = []
    for name in classes:
        for path in sorted((root / name).rglob('*')):
            if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
                continue
            try:
                raw = path.read_bytes()
                with Image.open(path) as image:
                    image.verify()
                groups[hashlib.sha256(raw).hexdigest()].append((path, name))
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                invalid.append({'path': str(path.relative_to(root)), 'error': str(exc)})
    rows, conflicts, copies = [], [], 0
    for digest, matches in sorted(groups.items()):
        labels = {label for _, label in matches}
        if len(labels) != 1:
            conflicts.append({'sha256': digest, 'labels': sorted(labels), 'count': len(matches)})
            continue
        copies += len(matches) - 1
        path, label = matches[0]
        rows.append({'path': str(path.relative_to(root)).replace('\\', '/'), 'label': label, 'sha256': digest})
    used_classes = sorted({r['label'] for r in rows})
    if len(used_classes) < 2:
        raise ValueError('At least two classes with valid images are required')
    return rows, used_classes, {'invalid': invalid, 'conflicting_hashes': conflicts, 'duplicate_copies_removed': copies}


def split_rows(rows):
    labels = [r['label'] for r in rows]
    indices = np.arange(len(rows))
    train, holdout = train_test_split(indices, test_size=.30, stratify=labels, random_state=SEED)
    val, test = train_test_split(holdout, test_size=.50, stratify=[labels[i] for i in holdout], random_state=SEED)
    parts = {'train': train, 'validation': val, 'test': test}
    assert len(set(train) & set(val)) == len(set(train) & set(test)) == len(set(val) & set(test)) == 0
    assert len(set().union(*map(set, parts.values()))) == len(rows)
    return parts


def image_batches(root, rows, indices, batch_size):
    for start in range(0, len(indices), batch_size):
        batch = []
        for idx in indices[start:start + batch_size]:
            with Image.open(root / rows[idx]['path']) as image:
                image = ImageOps.exif_transpose(image).convert('RGB').resize((SIZE, SIZE))
                batch.append(np.asarray(image, dtype=np.uint8))
        yield np.asarray(batch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True, help='Directory containing one folder per class')
    parser.add_argument('--output', type=Path, default=Path('outputs/run'))
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--group-near', action='store_true', help='Group similar images and exclude conflicting labels before splitting')
    args = parser.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    root = args.data.resolve()
    rows, classes, audit = inventory(root)
    if args.group_near:
        from group_images import group_images, save_groups
        rows, memberships, links, summary = group_images(root, rows)
        save_groups(args.output, memberships, links, summary)
        print('Near-duplicate grouping:', json.dumps(summary), flush=True)
        classes = sorted({r['label'] for r in rows})
    parts = split_rows(rows)
    class_id = {name: i for i, name in enumerate(classes)}
    print('Dataset:', len(rows), 'unique images,', len(classes), 'classes; audit:',
          len(audit['invalid']), 'invalid,', len(audit['conflicting_hashes']), 'conflicts,',
          audit['duplicate_copies_removed'], 'duplicates removed', flush=True)
    with (args.output / 'split_manifest.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['split', 'path', 'label', 'sha256'])
        writer.writeheader()
        for name, indices in parts.items():
            writer.writerows({'split': name, **rows[i]} for i in indices)
    (args.output / 'dataset_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    (args.output / 'classes.json').write_text(json.dumps(classes, indent=2, ensure_ascii=False), encoding='utf-8')

    # Fixed ImageNet features keep training tractable on CPUs and avoid tuning on the test set.
    base = tf.keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False,
                                               weights='imagenet', pooling='avg')
    base.trainable = False
    features, labels = {}, {}
    for name, indices in parts.items():
        print('Extracting', name, len(indices), 'images', flush=True)
        chunks = []
        for batch_no, batch in enumerate(image_batches(root, rows, indices, args.batch_size)):
            batch = tf.keras.applications.mobilenet_v2.preprocess_input(batch.astype(np.float32))
            chunks.append(base(batch, training=False).numpy())
            if batch_no % 50 == 0:
                print(f'{name}: {min((batch_no + 1) * args.batch_size, len(indices))}/{len(indices)}', flush=True)
        features[name] = np.concatenate(chunks)
        labels[name] = np.array([class_id[rows[i]['label']] for i in indices])

    head = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(base.output_shape[-1],)),
        tf.keras.layers.Dropout(.2),
        tf.keras.layers.Dense(len(classes), activation='softmax')])
    head.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=.001),
                 loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    callback = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    history = head.fit(features['train'], labels['train'], validation_data=(features['validation'], labels['validation']),
                       epochs=args.epochs, batch_size=args.batch_size, callbacks=[callback], verbose=2)
    # Evaluation occurs exactly once after the model has been selected on validation.
    probabilities = head.predict(features['test'], batch_size=args.batch_size, verbose=0)
    pred = probabilities.argmax(axis=1)
    truth = labels['test']
    metrics = {'test_accuracy': float(accuracy_score(truth, pred)),
               'test_balanced_accuracy': float(balanced_accuracy_score(truth, pred)),
               'test_macro_f1': float(f1_score(truth, pred, average='macro', zero_division=0)),
               'split_counts': {k: int(len(v)) for k, v in parts.items()},
               'class_counts': {name: dict(sorted(Counter(rows[i]['label'] for i in indices).items())) for name, indices in parts.items()},
               'seed': SEED, 'image_size': SIZE, 'epochs_ran': len(history.history['loss']),
               'best_validation_epoch': int(np.argmin(history.history['val_loss']) + 1),
               'tensorflow_version': tf.__version__, 'model': 'ImageNet MobileNetV2 frozen features + trained softmax head'}
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding='utf-8')
    (args.output / 'classification_report.json').write_text(json.dumps(classification_report(
        truth, pred, labels=list(range(len(classes))), target_names=classes, output_dict=True, zero_division=0),
        indent=2, ensure_ascii=False), encoding='utf-8')
    np.savetxt(args.output / 'confusion_matrix.csv', confusion_matrix(truth, pred, labels=range(len(classes))),
               fmt='%d', delimiter=',', header=','.join(classes), comments='')
    (args.output / 'history.json').write_text(json.dumps(history.history, indent=2), encoding='utf-8')
    head.save(args.output / 'classifier_head.keras')
    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
