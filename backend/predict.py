"""Load the trained model and predict the emotion of a sentence.

Two predictors share one interface:
- NumpyPredictor: uses only numpy and model/weights.npz (small, used for deployment)
- EmotionPredictor: loads the full Keras model (needs TensorFlow)
load_predictor() picks the numpy one when weights.npz exists."""
import json
import logging
import os
from pathlib import Path

import numpy as np

from preprocess import clean_text, encode

log = logging.getLogger(__name__)
DEFAULT_MODEL_DIR = Path(os.environ.get('EMOTION_MODEL_DIR', Path(__file__).parent / 'model'))
NO_WORDS = 'The sentence has no recognizable words. Try a longer sentence.'


class _Base:
    def _load_meta(self, model_dir):
        self.vocab = json.loads((model_dir / 'vocab.json').read_text())
        meta = json.loads((model_dir / 'labels.json').read_text())
        self.labels, self.max_len = meta['labels'], meta['max_len']

    def _format(self, probs):
        best = int(np.argmax(probs))
        return {
            'emotion': self.labels[best],
            'confidence': round(float(probs[best]), 3),
            'scores': {label: round(float(p), 3) for label, p in zip(self.labels, probs)},
        }


class NumpyPredictor(_Base):
    """Same network as train.py (embedding -> average -> dense -> softmax) in plain numpy."""

    def __init__(self, model_dir=DEFAULT_MODEL_DIR):
        model_dir = Path(model_dir)
        weights = np.load(model_dir / 'weights.npz')
        self.emb, self.w1, self.b1, self.w2, self.b2 = (weights[k] for k in ('emb', 'w1', 'b1', 'w2', 'b2'))
        self._load_meta(model_dir)

    def predict(self, text):
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError(NO_WORDS)
        ids = encode([cleaned], self.vocab, self.max_len)[0]
        words = ids[ids != 0]                                   # drop padding
        avg = self.emb[words].mean(axis=0)                      # average pooling
        hidden = np.maximum(avg @ self.w1 + self.b1, 0)         # dense + ReLU (dropout is off at inference)
        logits = hidden @ self.w2 + self.b2
        exp = np.exp(logits - logits.max())                     # softmax
        return self._format(exp / exp.sum())


class EmotionPredictor(_Base):
    def __init__(self, model_dir=DEFAULT_MODEL_DIR):
        from tensorflow.keras.models import load_model  # imported late so the API stays light

        model_dir = Path(model_dir)
        self.model = load_model(model_dir / 'emotion_model.keras')
        self._load_meta(model_dir)

    def predict(self, text):
        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError(NO_WORDS)
        probs = self.model.predict(encode([cleaned], self.vocab, self.max_len), verbose=0)[0]
        return self._format(probs)


def load_predictor(model_dir=DEFAULT_MODEL_DIR):
    model_dir = Path(model_dir)
    if (model_dir / 'weights.npz').exists():
        return NumpyPredictor(model_dir)
    return EmotionPredictor(model_dir)


_predictor = None


def predict_emotion(text):
    """Convenience wrapper for scripts: loads the model on first use."""
    global _predictor
    if _predictor is None:
        _predictor = load_predictor()
    return _predictor.predict(text)


if __name__ == '__main__':
    while (sentence := input('Enter a sentence (q to quit): ')).lower() != 'q':
        print(predict_emotion(sentence))
