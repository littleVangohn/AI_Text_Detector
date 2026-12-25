# -*- coding: utf-8 -*-
"""语义向量：Granite-Embedding-311M-Multilingual-R2（CLS pooling，L2 归一化）。"""
from pathlib import Path
import numpy as np
import torch

DEFAULT_MODEL = str(Path(__file__).resolve().parent.parent.parent / "models" / "base" / "granite-embedding-311m-multilingual-r2")


class DenseEncoder:
    def __init__(self, model_dir=None, device=None, batch_size=64, max_len=256):
        from transformers import AutoTokenizer, AutoModel
        self.model_dir = str(model_dir or DEFAULT_MODEL)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_len = max_len
        self.tok = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModel.from_pretrained(self.model_dir, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval()

    @torch.no_grad()
    def encode(self, texts, batch_size=None, show_progress=False):
        bs = batch_size or self.batch_size
        n = len(texts)
        if n == 0:
            return np.zeros((0, 768), dtype=np.float16)
        out = np.zeros((n, self.model.config.hidden_size), dtype=np.float32)
        order = np.argsort([len(t) for t in texts], kind="stable")
        for s in range(0, n, bs):
            idx = order[s:s + bs]
            enc = self.tok([texts[i] for i in idx], truncation=True, max_length=self.max_len, padding=True,
                           return_tensors="pt", return_token_type_ids=False)
            enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" else torch.amp.autocast("cpu", enabled=False):
                h = self.model(**enc).last_hidden_state[:, 0, :].float()   # CLS pooling
            h = torch.nn.functional.normalize(h, p=2, dim=-1)
            out[idx] = h.cpu().numpy()
            if show_progress and (s // bs) % 50 == 0:
                print(f"  [dense] {s}/{n}", flush=True)
        return out

    def close(self):
        del self.model
        if self.device == "cuda":
            torch.cuda.empty_cache()


def chunk_sentences(sents, max_chars=360, max_sents=3):
    """把句子列表合并成 ~max_chars 的片段，用于语义向量索引。"""
    chunks, cur, clen = [], [], 0
    for s in sents:
        s = s.strip()
        if not s:
            continue
        if clen > 0 and (clen + len(s) > max_chars or len(cur) >= max_sents):
            chunks.append(" ".join(cur))
            cur, clen = [], 0
        cur.append(s); clen += len(s)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def split_long_text(text, max_chars=360, max_sents=3):
    from .text import split_sentences
    return chunk_sentences(split_sentences(text), max_chars=max_chars, max_sents=max_sents)
