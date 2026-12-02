"""Text cleaning and encoding, shared by training and the API."""
import re
from collections import Counter
from pathlib import Path

import numpy as np

PAD, OOV = 0, 1  # reserved word ids: padding and out-of-vocabulary
_URL = re.compile(r'http\S+')
_NON_LETTER = re.compile(r'[^a-z\s]')
_STOP_FILE = Path(__file__).parent / 'stopwords_en.txt'


def _load_stopwords():
    """English stopwords without the negations (not, no, nor), which flip emotion.

    The list is bundled in stopwords_en.txt so the deployed API needs no NLTK
    download. NLTK is only used as a fallback if the file is missing."""
    if _STOP_FILE.exists():
        return set(_STOP_FILE.read_text().split())
    import nltk
    from nltk.corpus import stopwords
    try:
        words = set(stopwords.words('english'))
    except LookupError:
        nltk.download('stopwords', quiet=True)
        words = set(stopwords.words('english'))
    return words - {'not', 'no', 'nor'}


STOP = _load_stopwords()


def clean_text(text):
    """Lowercase, drop links and non-letters, remove stopwords."""
    text = _URL.sub(' ', text.lower())
    text = _NON_LETTER.sub(' ', text)
    return ' '.join(w for w in text.split() if w not in STOP)


def build_vocab(texts, max_words):
    """Map the most frequent words to ids 2..max_words+1 (0=pad, 1=OOV)."""
    counts = Counter(w for t in texts for w in t.split())
    return {w: i + 2 for i, (w, _) in enumerate(counts.most_common(max_words))}


def encode(texts, vocab, max_len):
    """Turn cleaned sentences into a fixed-size integer matrix (post-padded)."""
    out = np.zeros((len(texts), max_len), dtype='int32')
    for row, text in enumerate(texts):
        ids = [vocab.get(w, OOV) for w in text.split()][:max_len]
        out[row, :len(ids)] = ids
    return out
