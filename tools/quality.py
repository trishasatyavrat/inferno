"""Does float16 or int8 make the text worse? Measure it on the real model.

Usage:
    make quality            # needs weights/gpt2.bin (`make weights` first)

Runs the same passage through three copies of GPT-2 small (float32,
float16, int8) and reports, for each:

  perplexity   how surprised the model is by the real next token, on
               average. exp(mean negative log-likelihood). Lower is better.
               If quantization hurts, this goes up.
  top-1 agree  how often its most likely next token is the same as
               float32's. 100% means it would pick the same words.
  max |dlogit| the biggest change in any logit compared with float32.

Then it prints a greedy continuation from each, so you can read the
difference, not just measure it.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "build"))

# A plain paragraph written for this check (not from any training set
# I know of), long enough for a stable average.
PASSAGE = (
    "The library opened at nine, but the line outside started forming "
    "an hour earlier. Most people were students with exams the next "
    "week, carrying laptops and coffee. When the doors finally opened, "
    "they spread across the three floors in a few minutes, and the "
    "building went quiet. By noon every table near a power outlet was "
    "taken. The librarian at the front desk said this happened every "
    "year in the last week of the term, and that the busiest hour was "
    "always the one right after lunch, when everyone who had gone out "
    "to eat came back at once and started looking for a seat."
)
PROMPT = "The best way to learn a new programming language is"


def log_softmax(logits):
    """Row-wise log-softmax, max-subtracted so exp never overflows."""
    z = logits - logits.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def perplexity(logits, tokens):
    """exp(mean NLL of each actual next token).

    Row t of `logits` predicts token t+1, so the last row has nothing to
    score and the first token is never predicted.
    """
    logits = np.asarray(logits, dtype=np.float64)
    lp = log_softmax(logits[:-1])
    nll = -lp[np.arange(len(tokens) - 1), np.asarray(tokens[1:])]
    return float(np.exp(nll.mean()))


def compare(base_logits, logits):
    """Top-1 agreement and the largest logit change against a baseline."""
    agree = float((base_logits.argmax(axis=1) == logits.argmax(axis=1)).mean())
    return agree, float(np.abs(base_logits - logits).max())


def main():
    weights = os.path.join(ROOT, "weights", "gpt2.bin")
    tok_path = os.path.join(ROOT, "weights", "tokenizer.bin")
    if not os.path.exists(weights) or not os.path.exists(tok_path):
        sys.exit("no weights: run `make weights` first (downloads ~548 MB)")

    import inferno_core

    tok = inferno_core.Tokenizer(tok_path)
    tokens = tok.encode(PASSAGE)
    prompt = tok.encode(PROMPT)

    models = {}
    for mode in ("float32", "float16", "int8"):
        m = inferno_core.GPT2(weights)
        if mode == "float16":
            m.to_half()
        elif mode == "int8":
            m.to_int8()
        models[mode] = m

    logits = {k: np.asarray(m.forward(tokens)) for k, m in models.items()}
    base = logits["float32"]

    print(f"passage: {len(tokens)} tokens\n")
    print(f"{'weights':<9} {'perplexity':>10} {'top-1 agree':>12} {'max |dlogit|':>13}")
    for mode, lg in logits.items():
        agree, dmax = compare(base, lg)
        print(f"{mode:<9} {perplexity(lg, tokens):>10.2f} {agree:>11.1%} {dmax:>13.3f}")

    print(f"\ngreedy, 30 tokens, from: {PROMPT!r}")
    for mode, m in models.items():
        out = m.generate(prompt, max_new=30, temperature=0.0, top_k=0, seed=1)
        text = tok.decode(out[len(prompt):]).decode("utf-8", errors="replace")
        print(f"\n[{mode}]{text}")


if __name__ == "__main__":
    main()
