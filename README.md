# LSTM-Based Text Generation Engine

## Overview
This project implements a **text generation system** using **Long Short-Term Memory (LSTM) networks**.  
The system is trained on a large text corpus (Shakespeare’s works) to learn patterns in the text and generate coherent sequences based on a seed input.

---

## Features
- Word-level and character-level tokenization
- LSTM-based neural network for sequence modeling
- Embedding layer to learn dense representations of tokens
- Temperature-based text generation for creative outputs
- Configurable sequence length, batch size, and number of epochs
- Checkpoints and early stopping for efficient training

---

## Dataset
**Dataset Used:** Shakespeare’s complete works  
**Source:** [Tiny Shakespeare dataset on GitHub](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)

**Preprocessing Steps:**
1. Convert all text to lowercase
2. Remove unnecessary punctuation
3. Tokenize at **word-level** or **character-level**
4. Create input-output pairs (sequence → next token)

---

## Installation
**Requirements:**
- Python 3.9+
- TensorFlow / Keras
- NumPy
- Tqdm
- Requests

Install dependencies:

```bash
pip install tensorflow numpy keras tqdm requests
