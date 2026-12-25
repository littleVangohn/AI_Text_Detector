# -*- coding: utf-8 -*-
"""本地参考库索引：Winnowing 指纹倒排 / MinHash-LSH / 字符 n-gram TF-IDF / 语义向量。"""
import re, json, math, zlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import sparse

from .text import normalize, tokenize
from .hash import k_shingles, winnow, MinHasher

ROOT = Path(__file__).resolve().parent.parent          # D:\AI_Text_Detector\similarity
DB_DIR = ROOT / "db"

# 统一参数
WIN_K = 5          # k-shingle token 数（英文按词 / 中文按字）
WIN_W = 4          # winnowing 窗口
MH_PERM = 96       # MinHash 置换数
MH_ROWS = 4        # LSH 每带行数 -> 24 带
TFIDF_DIM = 1 << 19
TFIDF_NGRAMS = (2, 3)
SEG_MAX_CHARS = 360
SEG_MAX_SENTS = 3


def doc_fingerprints(text):
    toks = tokenize(text)
    hs = k_shingles(toks, WIN_K)
    fp = winnow(hs, WIN_W)
    return fp  # {hash: pos}


def doc_shingle_array(text):
    hs = k_shingles(tokenize(text), WIN_K)
    return np.asarray(sorted(set(hs)), dtype=np.uint64)


def _clean_for_ngrams(text):
    t = normalize(text)
    return re.sub(r"[^0-9a-z\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+", "", t)


def ngram_counts(text, ngrams=TFIDF_NGRAMS, dim=TFIDF_DIM, max_chars=4000):
    s = _clean_for_ngrams(text)[:max_chars]
    cnt = defaultdict(int)
    n = len(s)
    for k in ngrams:
        if n < k:
            continue
        for i in range(n - k + 1):
            h = zlib.crc32(s[i:i + k].encode("utf-8")) & (dim - 1)
            cnt[h] += 1
    return cnt


class CharTfidf:
    def __init__(self, dim=TFIDF_DIM):
        self.dim = dim
        self.idf = None
        self.mat = None  # (n_docs, dim) csr float32, L2 normalized

    def transform(self, texts):
        n = len(texts)
        rows, cols, vals = [], [], []
        for di, text in enumerate(texts):
            cnt = ngram_counts(text, dim=self.dim)
            if cnt:
                keys = np.fromiter(cnt.keys(), dtype=np.int32)
                tf = np.fromiter((1.0 + math.log(v) for v in cnt.values()), dtype=np.float32)
                rows.append(np.full(len(keys), di, dtype=np.int32)); cols.append(keys); vals.append(tf * self.idf[keys])
        if not rows:
            return sparse.csr_matrix((n, self.dim), dtype=np.float32)
        mat = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, self.dim), dtype=np.float32)
        norms = np.sqrt(np.asarray(mat.multiply(mat).sum(axis=1)).ravel())
        inv = np.where(norms > 0, 1.0 / np.maximum(norms, 1e-9), 0.0).astype(np.float32)
        return (sparse.diags(inv) @ mat).tocsr().astype(np.float32)

    def load(self, d):
        d = Path(d)
        self.mat = sparse.load_npz(d / "tfidf_mat.npz").tocsr()
        self.idf = np.load(d / "tfidf_idf.npy")
        return self


class CorpusIndex:
    """加载 db/ 下的参考库与四类索引。"""

    def __init__(self, db_dir=None, load_dense=True):
        self.db_dir = Path(db_dir or DB_DIR)
        self.meta = json.loads((self.db_dir / "meta.json").read_text(encoding="utf-8"))
        self.docs = pd.read_parquet(self.db_dir / "docs.parquet")
        self.doc_ids = self.docs["doc_id"].tolist()
        self.id2pos = {d: i for i, d in enumerate(self.doc_ids)}
        self.n_docs = len(self.docs)
        # --- winnowing inverted index
        w = np.load(self.db_dir / "winnow_fp.npy")
        wd = np.load(self.db_dir / "winnow_doc.npy")
        self.win_fp, self.win_doc = w, wd
        # --- minhash
        mh = np.load(self.db_dir / "minhash.npz")
        self.mh_sig = mh["sig"]; self.mh_bands = mh["bands"]
        self.band_keys = mh["band_sorted_keys"]; self.band_docs = mh["band_sorted_docs"]
        self.hasher = MinHasher(num_perm=MH_PERM)
        # --- tfidf
        self.tfidf = CharTfidf().load(self.db_dir)
        # --- dense
        self.dense_mat = None; self.chunks = None; self.chunk_doc_pos = None
        if load_dense and (self.db_dir / "dense_embs.npy").exists():
            self.dense_mat = np.load(self.db_dir / "dense_embs.npy").astype(np.float32)  # (n_chunks, 768)，一次转为 float32 避免每次检索拷贝
            self.chunks = pd.read_parquet(self.db_dir / "chunks.parquet")
            self.chunk_doc_pos = self.chunks["doc_pos"].to_numpy(dtype=np.int32)

    # -------------------------------------------------- 四种候选检索
    def search_winnowing(self, q_text, topk=30):
        fps = doc_fingerprints(q_text)
        if not fps:
            return []
        keys = np.fromiter(fps.keys(), dtype=np.uint64)
        keys.sort()
        lo = np.searchsorted(self.win_fp, keys, side="left")
        hi = np.searchsorted(self.win_fp, keys, side="right")
        segs = [self.win_doc[a:b] for a, b in zip(lo, hi) if b > a]
        if not segs:
            return []
        docs_hit, cnts = np.unique(np.concatenate(segs), return_counts=True)
        n_q = len(keys)
        if len(docs_hit) > topk:
            keep = np.argpartition(-cnts, topk - 1)[:topk]
            docs_hit, cnts = docs_hit[keep], cnts[keep]
        order = np.argsort(-cnts)
        return [(int(docs_hit[i]), float(cnts[i] / n_q)) for i in order]

    def search_minhash(self, q_text, topk=30, min_shared_bands=1):
        sh = doc_shingle_array(q_text)
        if len(sh) == 0:
            return []
        sig = self.hasher.signature(sh)
        q_keys = self.hasher.bands(sig, MH_ROWS)
        votes = defaultdict(int)
        for bi, key in enumerate(q_keys):
            arr = self.band_keys[bi]
            a = np.searchsorted(arr, np.uint64(key), side="left")
            b = np.searchsorted(arr, np.uint64(key), side="right")
            if b > a:
                for d in self.band_docs[bi, a:b]:
                    votes[int(d)] += 1
        out = []
        for d, v in votes.items():
            if v < min_shared_bands:
                continue
            jac = float((self.mh_sig[d] == sig).mean())
            out.append((d, jac, v))
        out.sort(key=lambda x: (-x[1], -x[2]))
        return [(d, jac) for d, jac, v in out[:topk]]

    def search_tfidf(self, q_text, topk=30):
        q = self.tfidf.transform([q_text])
        sims = (self.tfidf.mat @ q.T).toarray().ravel()
        idx = np.argpartition(-sims, min(topk, len(sims) - 1))[:topk]
        idx = idx[np.argsort(-sims[idx])]
        return [(int(i), float(sims[i])) for i in idx if sims[i] > 0]

    def search_dense_chunks(self, q_embs, topk=30):
        """q_embs: float16/float32 (k, 768) 归一化。返回 [(doc_pos, best_sim, best_chunk_pos)]。"""
        if self.dense_mat is None or len(q_embs) == 0:
            return []
        sims = q_embs.astype(np.float32, copy=False) @ self.dense_mat.T  # (k, n_chunks)，dense_mat 已是 float32
        doc_pos = self.chunk_doc_pos
        best = {}
        best_chunk = {}
        k = sims.shape[0]
        # 每个 query chunk 取 top 200 chunk 命中，再按 doc 聚合 max（避免全量 argsort 太慢）
        topc = min(300, sims.shape[1])
        for qi in range(k):
            row = sims[qi]
            idx = np.argpartition(-row, topc - 1)[:topc]
            for ci in idx:
                d = int(doc_pos[ci]); s = float(row[ci])
                if s > best.get(d, -1.0):
                    best[d] = s; best_chunk[d] = int(ci)
        out = sorted(((d, s, best_chunk[d]) for d, s in best.items()), key=lambda x: -x[1])[:topk]
        return out
