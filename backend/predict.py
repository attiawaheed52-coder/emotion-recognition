"""Load the trained model and predict the emotion of a sentence."""
import json
import logging
import os
from pathlib import Path

import numpy as np

from preprocess import clean_text, encode

log = logging.getLogger(__name__)
DEFAULT_MODEL_DIR = Path(os.environ.get('EMOTION_MODEL_DIR', Path(__file__).parent / 'model'))


class EmotionPredictor:
    def __init__(self, model_dir=DEFAULT_MODEL_DIR):
        from tensorflow.keras.models import load_model  # imported late so tests stay light

        model_dir = Path(model_dir)
        self.model = load_model(model_dir / 'emotion_model.keras')
        self.vocab = json.loads((model_dir / 'vocab.json').read_text())
        meta = json.loads((model_dir / 'labels.json').read_text())
        self.labels, self.max_len = meta['labels'], meta['max_len']

    def predict(self, text):
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError('The sentence has no recognizable words. Try a longer sentence.')
        probs = self.model.predict(encode([cleaned], self.vocab, self.max_len), verbose=0)[0]
        best = int(np.argmax(probs))
        return {
            'emotion': self.labels[best],
            'confidence': round(float(probs[best]), 3),
            'scores': {label: round(float(p), 3) for label, p in zip(self.labels, probs)},
        }


_predictor = None


def predict_emotion(text):
    """Convenience wrapper for scripts: loads the model on first use."""
    global _predictor
    if _predictor is None:
        _predictor = EmotionPredictor()
    return _predictor.predict(text)


if __name__ == '__main__':
    while (sentence := input('Enter a sentence (q to quit): ')).lower() != 'q':
        print(predict_emotion(sentence))
