"""Train the emotion ANN and save the model, vocabulary and labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from preprocess import build_vocab, clean_text, encode

MAX_WORDS = 10000  # vocabulary size
MAX_LEN = 50       # words kept per sentence


def load(path):
    """Read a 'text;emotion' file and clean the text."""
    df = pd.read_csv(path, sep=';', names=['text', 'emotion'])
    df['text'] = df['text'].astype(str).apply(clean_text)
    return df


def build_model(num_classes):
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import Dense, Dropout, Embedding, GlobalAveragePooling1D

    model = Sequential([
        # mask_zero makes the average ignore padding
        Embedding(MAX_WORDS + 2, 64, mask_zero=True),
        GlobalAveragePooling1D(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax'),
    ])
    model.compile(loss='sparse_categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    model.build(input_shape=(None, MAX_LEN))
    return model


def main():
    here = Path(__file__).parent
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', type=Path, default=here / 'data')
    parser.add_argument('--model-dir', type=Path, default=here / 'model')
    parser.add_argument('--epochs', type=int, default=30)
    args = parser.parse_args()

    from tensorflow.keras.callbacks import EarlyStopping

    train, val, test = (load(args.data_dir / f'{n}.txt') for n in ('train', 'val', 'test'))
    print(train['emotion'].value_counts(), '\n')

    vocab = build_vocab(train['text'], MAX_WORDS)  # learn from TRAIN only
    X_train, X_val, X_test = (encode(d['text'], vocab, MAX_LEN) for d in (train, val, test))

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train['emotion'])
    y_val, y_test = encoder.transform(val['emotion']), encoder.transform(test['emotion'])

    model = build_model(len(encoder.classes_))
    model.summary()
    model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=args.epochs, batch_size=32,
              callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)])

    _, acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    names = list(encoder.classes_)
    print(f'\nTest accuracy: {acc * 100:.2f}%\n')
    print(classification_report(y_test, y_pred, target_names=names))
    print(confusion_matrix(y_test, y_pred))

    args.model_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.model_dir / 'emotion_model.keras')
    (args.model_dir / 'vocab.json').write_text(json.dumps(vocab))
    (args.model_dir / 'labels.json').write_text(json.dumps({'labels': names, 'max_len': MAX_LEN}))
    (args.model_dir / 'metrics.json').write_text(json.dumps({
        'test_accuracy': round(float(acc), 4),
        'report': classification_report(y_test, y_pred, target_names=names, output_dict=True)}, indent=2))
    print(f'Saved model files to {args.model_dir}')


if __name__ == '__main__':
    main()
