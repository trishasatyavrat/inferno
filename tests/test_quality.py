"""Checks for tools/quality.py's scoring, with numbers worked out by hand.

Run: make pytest
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))

from quality import compare, perplexity


def check_uniform():
    # Every token equally likely: the model is as unsure as it can be,
    # and perplexity equals the vocabulary size.
    V = 50
    logits = np.zeros((6, V), dtype=np.float32)
    assert abs(perplexity(logits, [3, 7, 1, 0, 9, 2]) - V) < 1e-6


def check_confident():
    # A large logit on each real next token: perplexity close to 1.
    tokens = [0, 1, 2, 3]
    logits = np.zeros((4, 5), dtype=np.float32)
    for t in range(3):
        logits[t, tokens[t + 1]] = 30.0
    assert perplexity(logits, tokens) < 1.0 + 1e-9 + 4 * math.exp(-30)


def check_by_hand():
    # Two predictions over 2 tokens. Row 0 gives the real next token
    # (1) probability e/(1+e); row 1 gives the real next token (0)
    # probability 1/2. Perplexity = exp(mean NLL).
    logits = np.array([[0.0, 1.0], [0.0, 0.0], [5.0, 5.0]])
    p0 = math.e / (1 + math.e)
    want = math.exp(-(math.log(p0) + math.log(0.5)) / 2)
    assert abs(perplexity(logits, [0, 1, 0]) - want) < 1e-12


def check_compare():
    base = np.array([[1.0, 2.0, 0.0], [3.0, 0.0, 1.0]])
    other = np.array([[1.0, 1.5, 1.8], [3.1, 0.0, 1.0]])
    agree, dmax = compare(base, other)
    assert agree == 0.5            # row 0 changed its pick, row 1 didn't
    assert abs(dmax - 1.8) < 1e-12


def main():
    check_uniform()
    check_confident()
    check_by_hand()
    check_compare()
    print("quality: perplexity and agreement checks OK")


if __name__ == "__main__":
    main()
