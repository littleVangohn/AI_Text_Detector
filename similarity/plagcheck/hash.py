# -*- coding: utf-8 -*-
"""指纹与近重复算法：Winnowing (MOSS 风格) / MinHash + LSH。"""
import hashlib
import numpy as np

MERSENNE = (1 << 61) - 1


def _h64(s):
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def k_shingles(tokens, k=5):
    """返回连续 k 个 token 的哈希序列（保持位置顺序）。"""
    if len(tokens) < k:
        return []
    out = []
    for i in range(len(tokens) - k + 1):
        out.append(_h64(" ".join(tokens[i:i + k])))
    return out


def winnow(hashes, window=4):
    """Winnowing 指纹选择：每个长度为 window 的窗口取最小哈希。返回 {fingerprint: 首次出现位置}。"""
    n = len(hashes)
    if n == 0:
        return {}
    if n <= window:
        return {min(hashes): int(np.argmin(hashes))}
    fp = {}
    # 单调队列 O(n)
    from collections import deque
    dq = deque()
    for i, h in enumerate(hashes):
        while dq and hashes[dq[-1]] >= h:
            dq.pop()
        dq.append(i)
        if dq[0] <= i - window:
            dq.popleft()
        if i >= window - 1:
            m = hashes[dq[0]]
            if m not in fp:
                fp[m] = dq[0]
    return fp


class MinHasher:
    """MinHash 签名 + LSH 分带。使用 61 位梅森素数上的通用哈希族。"""

    def __init__(self, num_perm=96, seed=2026):
        self.num_perm = num_perm
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, MERSENNE, size=num_perm, dtype=np.int64)
        self.b = rng.integers(0, MERSENNE, size=num_perm, dtype=np.int64)
        self.a = (self.a % (MERSENNE - 1)) + 1
        self.b = self.b % MERSENNE

    def signature(self, shingle_hashes):
        """shingle_hashes: 1D uint64 数组（取模到 61 位）；返回 num_perm 个 uint64 签名。"""
        if len(shingle_hashes) == 0:
            return np.full(self.num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
        x = (np.asarray(shingle_hashes, dtype=np.uint64) % np.uint64(MERSENNE)).astype(np.int64)
        # 分块避免 (96, n) 大矩阵
        mins = np.full(self.num_perm, MERSENNE, dtype=np.int64)
        step = 512
        for i in range(0, len(x), step):
            xs = x[i:i + step][None, :]  # (1, s)
            vals = (self.a[:, None] * xs + self.b[:, None]) % MERSENNE
            mins = np.minimum(mins, vals.min(axis=1))
        return mins.astype(np.uint64)

    def bands(self, sig, rows=4):
        """把签名切成 bands 个带，每个带内联合哈希成 64 位 key。"""
        n_bands = self.num_perm // rows
        keys = []
        for bi in range(n_bands):
            seg = sig[bi * rows:(bi + 1) * rows].astype(np.uint64)
            h = np.uint64(1469598103934665603)
            for v in seg:
                h = (h ^ v) * np.uint64(1099511628211)
            keys.append(int(h))
        return keys
