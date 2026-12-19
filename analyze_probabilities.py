"""Re-run the saved classifier on the original test split and inspect confidence."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
os.environ.setdefault('KERAS_HOME', str(Path(__file__).resolve().parent / '.cache' / 'keras'))
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix
from train import SIZE, image_batches


def confidence_summary(probs, truth, bins=10):
    predicted = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    correct = predicted == truth
    entries = []
    for i in range(bins):
        low, high = i / bins, (i + 1) / bins
        mask = (confidence >= low) & ((confidence < high) if i < bins - 1 else (confidence <= high))
        if mask.any():
            entries.append({'lower': low, 'upper': high, 'count': int(mask.sum()),
                            'mean_confidence': float(confidence[mask].mean()),
                            'accuracy': float(correct[mask].mean())})
    one_hot = np.eye(probs.shape[1])[truth]
    return {'accuracy': float(correct.mean()), 'mean_confidence': float(confidence.mean()),
            'ece_10_bins': float(sum(x['count'] / len(truth) * abs(x['mean_confidence'] - x['accuracy']) for x in entries)),
            'multiclass_brier': float(np.square(probs - one_hot).sum(axis=1).mean()),
            'log_loss': float(-np.log(np.clip(probs[np.arange(len(truth)), truth], 1e-15, 1)).mean()),
            'bins': entries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--run', default=Path('results/run-2026-12-18'), type=Path)
    parser.add_argument('--output', default=Path('outputs/analysis'), type=Path)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    classes = json.loads((args.run / 'classes.json').read_text(encoding='utf-8'))
    with (args.run / 'split_manifest.csv').open(encoding='utf-8', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == 'test']
    for row in rows:
        if hashlib.sha256((args.data / row['path']).read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Dataset differs from manifest: {row["path"]}')
    labels = np.array([classes.index(r['label']) for r in rows])
    base = tf.keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False,
                                               weights='imagenet', pooling='avg')
    head = tf.keras.models.load_model(args.run / 'classifier_head.keras')
    probabilities = []
    for batch in image_batches(args.data, rows, np.arange(len(rows)), args.batch_size):
        batch = tf.keras.applications.mobilenet_v2.preprocess_input(batch.astype(np.float32))
        probabilities.append(head(base(batch, training=False), training=False).numpy())
        print(f'Predicted {min(len(probabilities) * args.batch_size, len(rows))}/{len(rows)}', flush=True)
    probs = np.concatenate(probabilities)
    recorded = np.loadtxt(args.run / 'confusion_matrix.csv', delimiter=',', skiprows=1, dtype=int)
    actual = confusion_matrix(labels, probs.argmax(axis=1), labels=range(len(classes)))
    if not np.array_equal(recorded, actual):
        raise ValueError('Predictions do not reproduce the recorded confusion matrix; refuse comparison')
    report = confidence_summary(probs, labels)
    report['test_count'] = len(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'confidence_summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
