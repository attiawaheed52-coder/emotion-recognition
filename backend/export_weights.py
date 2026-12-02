"""Export the trained Keras model to weights.npz so the API can run without TensorFlow.

Run once after train.py (needs TensorFlow):
    python export_weights.py
    python export_weights.py --model-dir D:/path/to/model --out-dir ./model
"""
import argparse
import shutil
from pathlib import Path

import numpy as np


def main():
    here = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, default=here / 'model')
    parser.add_argument('--out-dir', type=Path, default=None)
    args = parser.parse_args()
    out = args.out_dir or args.model_dir
    out.mkdir(parents=True, exist_ok=True)

    from tensorflow.keras.models import load_model
    model = load_model(args.model_dir / 'emotion_model.keras')
    emb = model.layers[0].get_weights()[0]       # Embedding
    w1, b1 = model.layers[2].get_weights()       # Dense(64, relu)
    w2, b2 = model.layers[4].get_weights()       # Dense(6, softmax)

    np.savez_compressed(out / 'weights.npz', emb=emb.astype('float32'), w1=w1.astype('float32'),
                        b1=b1.astype('float32'), w2=w2.astype('float32'), b2=b2.astype('float32'))
    if out != args.model_dir:
        for name in ('vocab.json', 'labels.json', 'metrics.json'):
            if (args.model_dir / name).exists():
                shutil.copy(args.model_dir / name, out / name)
    size = (out / 'weights.npz').stat().st_size / 1e6
    print(f'Saved {out / "weights.npz"} ({size:.1f} MB)')


if __name__ == '__main__':
    main()
