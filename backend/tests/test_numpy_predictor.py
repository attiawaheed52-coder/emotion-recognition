import json

import numpy as np
import pytest

from predict import NumpyPredictor


@pytest.fixture
def model_dir(tmp_path):
    rng = np.random.default_rng(0)
    np.savez(tmp_path / 'weights.npz', emb=rng.normal(size=(12, 4)), w1=rng.normal(size=(4, 5)),
             b1=np.zeros(5), w2=rng.normal(size=(5, 3)), b2=np.zeros(3))
    (tmp_path / 'vocab.json').write_text(json.dumps({'happy': 2, 'sad': 3}))
    (tmp_path / 'labels.json').write_text(json.dumps({'labels': ['joy', 'love', 'fear'], 'max_len': 6}))
    return tmp_path


def test_scores_form_a_probability_distribution(model_dir):
    result = NumpyPredictor(model_dir).predict('I am happy and sad')
    assert result['emotion'] in {'joy', 'love', 'fear'}
    assert abs(sum(result['scores'].values()) - 1) < 0.01


def test_sentence_without_words_is_rejected(model_dir):
    with pytest.raises(ValueError):
        NumpyPredictor(model_dir).predict('the')
