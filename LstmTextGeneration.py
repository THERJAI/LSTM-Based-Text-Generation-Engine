"""
LSTM Text Generator
===================

Single-file Python script that:
 - downloads a public-domain text (Shakespeare) if not present
 - preprocesses text (lowercase, optional punctuation removal)
 - tokenizes (character-level or word-level selectable)
 - constructs input/output sequences
 - builds a Keras LSTM model with Embedding + LSTM + Dense
 - trains with ModelCheckpoint and EarlyStopping
 - saves the tokenizer and model
 - provides functions to generate text with temperature sampling

How to run:
 1. Install dependencies: pip install tensorflow numpy keras tqdm
 2. python lstm_text_generator.py --mode train --seq_len 40 --epochs 30
 3. python lstm_text_generator.py --mode gen --seed "to be, or not to be" --length 400

Notes:
 - This script uses word-level tokenization by default; switch to char-level by passing --tokenizer char
 - Adjust batch_size, seq_len, embedding_dim, lstm_units to experiment

"""

import os
import argparse
import random
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm

# TensorFlow / Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from tensorflow.keras.utils import to_categorical


SHAKESPEARE_URL = (
    "https://www.gutenberg.org/cache/epub/100/pg100.txt"
)


def download_shakespeare(dest='data/shakespeare.txt'):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"Dataset already exists at {dest}")
        return dest
    try:
        import requests
        print(f"Downloading Shakespeare from Project Gutenberg to {dest}...")
        r = requests.get(SHAKESPEARE_URL, timeout=30)
        r.raise_for_status()
        text = r.text
        # Gutenberg files have header/footer; attempt to strip
        start = text.find("*** START OF THIS PROJECT GUTENBERG EBOOK")
        if start != -1:
            # find next \n after start and take subsequent text
            text = text[start:]
        dest.write_text(text, encoding='utf-8')
        print("Download complete.")
        return dest
    except Exception as e:
        print("Automatic download failed.", e)
        raise RuntimeError("Please manually download the dataset and place it at data/shakespeare.txt")


from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


def load_and_preprocess(path, lowercase=True, remove_punct=True):
    text = Path(path).read_text(encoding='utf-8')
    if lowercase:
        text = text.lower()
    if remove_punct:
        # keep basic punctuation for readability or remove all punctuation if desired
        import re
        # remove characters that are not letters, numbers, whitespace, or basic punctuation
        text = re.sub(r"[^a-z0-9\n\r\t .,;:'\"!?()\-]", " ", text)
    # collapse multiple whitespace
    text = " ".join(text.split())
    return text



def create_sequences_word_level(text, seq_len=20, step=1, vocab_size=None):
    # Tokenize by words
    tokenizer = Tokenizer(filters='')  
    tokenizer.fit_on_texts([text])
    sequences = []
    words = text.split()
    for i in range(0, len(words) - seq_len, step):
        seq = words[i: i + seq_len + 1]
        sequences.append(' '.join(seq))
    print(f"Created {len(sequences)} sequences (word-level)")
    # convert to sequences of ids
    seqs = tokenizer.texts_to_sequences(sequences)
    seqs = np.array(seqs)
    X = seqs[:, :-1]
    y = seqs[:, -1]
    vocab_size = vocab_size or (len(tokenizer.word_index) + 1)
    y = to_categorical(y, num_classes=vocab_size)
    return tokenizer, X, y, vocab_size


def create_sequences_char_level(text, seq_len=40, step=1):
    # character-based sequences
    chars = sorted(list(set(text)))
    char_to_idx = {c: i for i, c in enumerate(chars)}
    idx_to_char = {i: c for c, i in char_to_idx.items()}
    sequences = []
    next_chars = []
    for i in range(0, len(text) - seq_len, step):
        sequences.append([char_to_idx[c] for c in text[i: i + seq_len]])
        next_chars.append(char_to_idx[text[i + seq_len]])
    X = np.zeros((len(sequences), seq_len), dtype=np.int32)
    y = np.zeros((len(sequences),), dtype=np.int32)
    for i, seq in enumerate(sequences):
        X[i, :] = seq
        y[i] = next_chars[i]
    y_cat = to_categorical(y, num_classes=len(chars))
    print(f"Created {len(sequences)} sequences (char-level). Vocab size: {len(chars)}")
    return (char_to_idx, idx_to_char), X, y_cat, len(chars)



def build_word_model(vocab_size, seq_len, embedding_dim=128, lstm_units=256, dropout=0.2):
    model = Sequential()
    model.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=seq_len))
    model.add(LSTM(lstm_units, return_sequences=False))
    model.add(Dropout(dropout))
    model.add(Dense(vocab_size, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model


def build_char_model(vocab_size, seq_len, embedding_dim=64, lstm_units=256, dropout=0.2):
    model = Sequential()
    model.add(Embedding(input_dim=vocab_size, output_dim=embedding_dim, input_length=seq_len))
    model.add(LSTM(lstm_units))
    model.add(Dropout(dropout))
    model.add(Dense(vocab_size, activation='softmax'))
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    return model



def sample_with_temperature(preds, temperature=1.0):
    preds = np.asarray(preds).astype('float64')
    if temperature <= 0:
        # argmax
        return np.argmax(preds)
    preds = np.log(preds + 1e-9) / temperature
    exp_preds = np.exp(preds)
    preds = exp_preds / np.sum(exp_preds)
    probas = np.random.multinomial(1, preds, 1)
    return np.argmax(probas)


def generate_word_text(model, tokenizer, seed_text, seq_len, gen_len=100, temperature=1.0):
    inv_index = {v: k for k, v in tokenizer.word_index.items()}
    # Keras Tokenizer indexes start at 1
    tokens = seed_text.lower().split()
    generated = tokens.copy()
    for _ in range(gen_len):
        # prepare input
        input_seq = [tokenizer.word_index.get(w, 0) for w in generated[-seq_len:]]
        if len(input_seq) < seq_len:
            input_seq = [0] * (seq_len - len(input_seq)) + input_seq
        x = np.array([input_seq])
        preds = model.predict(x, verbose=0)[0]
        idx = sample_with_temperature(preds, temperature)
        if idx == 0:
            next_word = ''
        else:
            next_word = inv_index.get(idx, '')
        generated.append(next_word)
    return ' '.join(generated)


def generate_char_text(model, idx_to_char, char_to_idx, seed_text, seq_len, gen_len=400, temperature=1.0):
    generated = seed_text
    for _ in range(gen_len):
        sampled = [char_to_idx.get(c, 0) for c in generated[-seq_len:]]
        if len(sampled) < seq_len:
            sampled = [0] * (seq_len - len(sampled)) + sampled
        x = np.array([sampled])
        preds = model.predict(x, verbose=0)[0]
        idx = sample_with_temperature(preds, temperature)
        generated += idx_to_char.get(idx, '')
    return generated



def train_word_mode(args):
    data_path = download_shakespeare('data/shakespeare.txt')
    text = load_and_preprocess(data_path, lowercase=True, remove_punct=False)
    tokenizer, X, y, vocab_size = create_sequences_word_level(text, seq_len=args.seq_len, step=1)
    print(f"Vocab size: {vocab_size}")
    model = build_word_model(vocab_size=vocab_size, seq_len=args.seq_len, embedding_dim=args.embedding_dim, lstm_units=args.lstm_units)
    print(model.summary())

    # callbacks
    ckpt_dir = Path('models')
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / 'word_lstm_best.h5'
    callbacks = [
        ModelCheckpoint(str(ckpt_path), monitor='loss', save_best_only=True, verbose=1),
        EarlyStopping(monitor='loss', patience=5, verbose=1)
    ]
    model.fit(X, y, batch_size=args.batch_size, epochs=args.epochs, callbacks=callbacks)
    # save tokenizer and model
    tokenizer_json = tokenizer.to_json()
    Path('models/tokenizer.json').write_text(tokenizer_json)
    model.save('models/word_lstm_final.h5')
    print('Training finished. Model and tokenizer saved in models/')


def train_char_mode(args):
    data_path = download_shakespeare('data/shakespeare.txt')
    text = load_and_preprocess(data_path, lowercase=True, remove_punct=False)
    (char_to_idx, idx_to_char), X, y, vocab_size = create_sequences_char_level(text, seq_len=args.seq_len, step=1)
    model = build_char_model(vocab_size=vocab_size, seq_len=args.seq_len, embedding_dim=args.embedding_dim, lstm_units=args.lstm_units)
    print(model.summary())
    ckpt_dir = Path('models')
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / 'char_lstm_best.h5'
    callbacks = [
        ModelCheckpoint(str(ckpt_path), monitor='loss', save_best_only=True, verbose=1),
        EarlyStopping(monitor='loss', patience=5, verbose=1)
    ]
    model.fit(X, y, batch_size=args.batch_size, epochs=args.epochs, callbacks=callbacks)
    # save mappings and model
    Path('models/char_idx.json').write_text(json.dumps({'char_to_idx': char_to_idx, 'idx_to_char': idx_to_char}))
    model.save('models/char_lstm_final.h5')
    print('Training finished. Model and mappings saved in models/')



def generate_from_saved_word(args):
    # load tokenizer and model
    tokenizer_json = Path('models/tokenizer.json').read_text()
    tokenizer = Tokenizer.from_json(tokenizer_json)
    model = tf.keras.models.load_model('models/word_lstm_final.h5')

    out = generate_word_text(model, tokenizer, seed_text=args.seed, seq_len=args.seq_len, gen_len=args.length, temperature=args.temperature)
    print('\n--- GENERATED TEXT ---\n')
    print(out)


def generate_from_saved_char(args):
    mapping = json.loads(Path('models/char_idx.json').read_text())
    char_to_idx = mapping['char_to_idx']
    idx_to_char = {int(k): v for k, v in mapping['idx_to_char'].items()}
    model = tf.keras.models.load_model('models/char_lstm_final.h5')
    out = generate_char_text(model, idx_to_char, char_to_idx, seed_text=args.seed, seq_len=args.seq_len, gen_len=args.length, temperature=args.temperature)
    print('\n--- GENERATED TEXT ---\n')
    print(out)



def main():
    parser = argparse.ArgumentParser(description='LSTM text generator (word or char level)')
    parser.add_argument('--mode', choices=['train', 'gen'], required=True)
    parser.add_argument('--tokenizer', choices=['word', 'char'], default='word')
    parser.add_argument('--seq_len', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--embedding_dim', type=int, default=128)
    parser.add_argument('--lstm_units', type=int, default=256)
    # generation params
    parser.add_argument('--seed', type=str, default='to be or not to be')
    parser.add_argument('--length', type=int, default=200)
    parser.add_argument('--temperature', type=float, default=1.0)
    args = parser.parse_args()

    if args.mode == 'train':
        if args.tokenizer == 'word':
            train_word_mode(args)
        else:
            train_char_mode(args)
    else:
        if args.tokenizer == 'word':
            generate_from_saved_word(args)
        else:
            generate_from_saved_char(args)


if __name__ == '__main__':
    main()
