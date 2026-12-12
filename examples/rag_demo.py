# SPDX-License-Identifier: MIT
"""Phase 8 demo: retrieval for retrieval-augmented generation (RAG).

    python examples/rag_demo.py --corpus docs --query "How does the bitonic Top-K work?"
    python examples/rag_demo.py --corpus docs --device cuda:0 --interactive

Steps: split the text files of --corpus into ~120-word passages, embed them,
index them in a cosine FlatIndex (CPU or GPU), and print the best passages for
each query together with the prompt an LLM would receive.

Embeddings: sentence-transformers (all-MiniLM-L6-v2) if it is installed;
otherwise a deterministic hashing embedder (word unigrams + bigrams, TF-IDF
weights, 1024 dimensions), so the demo runs offline. No LLM is called.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import warpindex  # noqa: E402

_WORD = re.compile(r"[A-Za-z0-9_]+")


def passages(root: str, words: int = 120):
    out = []
    for dirpath, _, files in os.walk(root):
        for f in sorted(files):
            if not f.endswith((".md", ".txt", ".rst")):
                continue
            path = os.path.join(dirpath, f)
            with open(path, errors="replace") as fh:
                text = fh.read()
            for para in re.split(r"\n\s*\n", text):
                toks = para.split()
                for i in range(0, len(toks), words):
                    chunk = " ".join(toks[i:i + words])
                    if len(chunk) > 40:
                        out.append({"source": os.path.relpath(path, root), "text": chunk})
    return out


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.idf = {}

    def _features(self, text):
        w = [t.lower() for t in _WORD.findall(text)]
        return w + [a + "_" + b for a, b in zip(w, w[1:])]

    def fit(self, texts):
        df = Counter()
        for t in texts:
            df.update(set(self._features(t)))
        n = len(texts)
        self.idf = {f: math.log((1 + n) / (1 + c)) + 1 for f, c in df.items()}
        return self

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), np.float32)
        for r, t in enumerate(texts):
            for f, c in Counter(self._features(t)).items():
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                out[r, h % self.dim] += (1 if (h >> 63) & 1 else -1) * c * self.idf.get(f, 1.0)
        return out


def make_embedder(texts, force_hashing=False):
    if not force_hashing:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            model = SentenceTransformer("all-MiniLM-L6-v2")
            return "sentence-transformers/all-MiniLM-L6-v2", lambda xs: np.asarray(model.encode(xs), np.float32)
        except Exception:  # not installed or no network: fall back
            pass
    e = HashingEmbedder().fit(texts)
    return "hashing-1024", e.encode


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", default=os.path.join(os.path.dirname(__file__), "..", "docs"))
    p.add_argument("--query", action="append", default=[])
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--device", default="cpu")
    p.add_argument("--hashing", action="store_true", help="force the offline hashing embedder")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--json", action="store_true", help="print results as JSON")
    a = p.parse_args(argv)

    docs = passages(a.corpus)
    if not docs:
        print(f"no .md/.txt passages under {a.corpus}", file=sys.stderr)
        return 1
    name, embed = make_embedder([d["text"] for d in docs], a.hashing)
    vecs = embed([d["text"] for d in docs])
    index = warpindex.FlatIndex(vecs.shape[1], "cosine", a.device)
    index.add(vecs)
    print(f"indexed {len(docs)} passages from {a.corpus} with {name} on {a.device}", file=sys.stderr)

    queries = list(a.query)
    if a.interactive:
        try:
            while True:
                queries.append(input("query> "))
                run(queries[-1:], embed, index, docs, a)
        except (EOFError, KeyboardInterrupt):
            return 0
    run(queries or ["How does the GPU Top-K selection work?"], embed, index, docs, a)
    return 0


def run(queries, embed, index, docs, a):
    scores, ids = index.search(embed(queries), a.k)
    results = []
    for q, srow, irow in zip(queries, scores, ids):
        hits = [{"score": float(s), "source": docs[i]["source"], "text": docs[i]["text"]} for s, i in zip(srow, irow) if i >= 0]
        results.append({"query": q, "hits": hits})
        if not a.json:
            print(f"\n=== {q}")
            for h in hits:
                print(f"  [{h['score']:.3f}] {h['source']}: {h['text'][:160]}...")
            context = "\n\n".join(h["text"] for h in hits)
            print(f"\n--- prompt for an LLM ---\nAnswer using only this context:\n{context[:600]}...\n\nQuestion: {q}")
    if a.json:
        print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    raise SystemExit(main())
