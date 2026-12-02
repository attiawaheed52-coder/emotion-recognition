from preprocess import build_vocab, clean_text, encode


def test_clean_text_lowercases_and_strips_noise():
    assert clean_text('I LOVE this!!! http://x.com 123') == 'love'


def test_clean_text_keeps_negations():
    assert 'not' in clean_text('I am not happy').split()


def test_encode_pads_and_marks_unknown_words():
    vocab = build_vocab(['happy day', 'happy'], max_words=10)
    row = encode(['happy unknown'], vocab, max_len=4)[0]
    assert row[0] == vocab['happy'] and row[1] == 1 and list(row[2:]) == [0, 0]


def test_encode_truncates_long_sentences():
    assert encode(['a b c d e f'], {'a': 2}, max_len=3).shape == (1, 3)


def test_stopwords_file_keeps_negations():
    from preprocess import STOP
    assert 'the' in STOP and not ({'not', 'no', 'nor'} & STOP)
