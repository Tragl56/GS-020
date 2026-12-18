"""Use a saved classifier head with the same MobileNetV2 preprocessing as training."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault('KERAS_HOME', str(Path(__file__).resolve().parent / '.cache' / 'keras'))
import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf

parser = argparse.ArgumentParser()
parser.add_argument('image', type=Path)
parser.add_argument('--artifacts', type=Path, default=Path('outputs/run'))
args = parser.parse_args()
classes = json.loads((args.artifacts / 'classes.json').read_text(encoding='utf-8'))
with Image.open(args.image) as image:
    image = ImageOps.exif_transpose(image).convert('RGB').resize((96, 96))
    x = np.asarray(image, dtype=np.float32)[None, ...]
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
base = tf.keras.applications.MobileNetV2(input_shape=(96, 96, 3), include_top=False,
                                         weights='imagenet', pooling='avg')
head = tf.keras.models.load_model(args.artifacts / 'classifier_head.keras')
probs = head(base(x, training=False), training=False).numpy()[0]
for idx in np.argsort(probs)[::-1][:3]:
    print(f'{classes[int(idx)]}: {float(probs[idx]):.1%}')
print('Estimativas de categoria visual; não informam o estado de conservação.')
