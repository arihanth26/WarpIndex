# SPDX-License-Identifier: MIT
"""The RAG demo runs offline (hashing embedder) and retrieves relevant text."""

import importlib.util
import os

import pytest

import warpindex

pytestmark = [pytest.mark.native]
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_rag_demo_retrieves(tmp_path, capsys):
    if not warpindex.native_available():
        pytest.skip("native extension not built")
    (tmp_path / "a.md").write_text("Bitonic sorting networks merge sorted runs on the GPU for top-k selection.\n\n"
                                   "Gardening tips: water tomatoes in the morning and mulch the beds well.")
    (tmp_path / "b.txt").write_text("Product quantization compresses vectors into short codes using codebooks.")
    spec = importlib.util.spec_from_file_location("rag_demo", os.path.join(ROOT, "examples", "rag_demo.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--corpus", str(tmp_path), "--hashing", "--k", "1", "--json",
                     "--query", "how are vectors compressed with codebooks"]) == 0
    out = capsys.readouterr().out
    assert "b.txt" in out and "Product quantization" in out
