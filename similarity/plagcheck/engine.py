# -*- coding: utf-8 -*-
"""混合查重引擎（两阶段：多路候选召回 + 句子级对齐/改写识别/片段高亮）。

算法组合（参考 Turnitin / MOSS / PAN 评测中的最佳实践）：
  阶段 1 候选召回（四路 + RRF 融合）
    A. Winnowing 指纹（k=5 token，w=4）   —— 逐字/近逐字复制
    B. MinHash-LSH（96 置换，24 带）       —— 乱序/增删后的近重复
    C. 字符 2-3gram TF-IDF 余弦（VSM）     —— 词形变化、轻改写
    D. Granite-R2 语义向量（片段级）        —— 同义替换/改写/翻译
  阶段 2 精细比对（对 Top 候选）
    - 句子级混合相似度 = max(字符 trigram 余弦, SequenceMatcher 字面比, 语义余弦)
    - 种子匹配 + 相邻扩展 + 段落合并
    - 逐字匹配用 difflib 对齐块给出高亮区间；语义匹配标为“改写”
    - 有效覆盖率 = 加权匹配的有效字符 / 全文有效字符（类似 Turnitin 的匹配词数/总词数）
    - 汇总：多来源区间取并集；支持屏蔽引号、参考文献、最小匹配长度
"""
import re, time, math, difflib
from collections import defaultdict, Counter

import numpy as np

from .text import build_sentences, content_mask, quote_spans, norm_with_map, split_sentences, content_length
from .index import CorpusIndex, SEG_MAX_CHARS, SEG_MAX_SENTS
from .dense import DenseEncoder, split_long_text

RRF_K = 60
N_CANDIDATES = 10


def trigram_counter(norm_text):
    """返回 (trigram Counter, L2 范数)，范数只算一次供所有句对复用。"""
    s = re.sub(r"[^0-9a-z\u3400-\u9fff]", "", norm_text)
    if len(s) < 3:
        cnt = Counter([s]) if s else Counter()
    else:
        cnt = Counter(s[i:i + 3] for i in range(len(s) - 2))
    return cnt, math.sqrt(sum(v * v for v in cnt.values()))


def cosine_counters(a, na, b, nb):
    if not a or not b or na == 0.0 or nb == 0.0:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    num = sum(v * b.get(k, 0) for k, v in a.items())
    return num / (na * nb) if num else 0.0


class HybridChecker:
    def __init__(self, db_dir=None, encoder=None, use_dense=True, device=None):
        self.idx = CorpusIndex(db_dir=db_dir, load_dense=use_dense)
        self.encoder = encoder
        self.use_dense = use_dense
        if use_dense and encoder is None and self.idx.dense_mat is not None:
            self.encoder = DenseEncoder(device=device, batch_size=64)
        if use_dense and self.idx.dense_mat is None:
            self.use_dense = False
        self._doc_cache = {}

    # ------------------------------------------------------------ 工具
    def encode(self, texts):
        return self.encoder.encode(texts, show_progress=False) if self.use_dense else None

    def _prepare_query(self, paragraphs, exclude_quotes=True, exclude_references=True):
        full, sents, refs, cut = build_sentences(paragraphs, exclude_references=exclude_references)
        # 参考文献起始偏移
        refs_start = None
        if exclude_references and refs:
            first_ref_pidx = min(r["pidx"] for r in refs)
            # 找该段在 full 中的位置
            pos = 0
            for pi, par in enumerate(paragraphs):
                if pi == first_ref_pidx:
                    refs_start = pos; break
                pos += len(par) + 2
        if exclude_references:
            sents = [s for s in sents if s["pidx"] < cut]
        mask = content_mask(full, refs_start=refs_start, exclude_quotes=exclude_quotes)
        # 检索文本：屏蔽引文与参考文献后的正文
        chars = list(full)
        if exclude_quotes:
            for a, b in quote_spans(full):
                for i in range(a, min(b, len(chars))):
                    if chars[i] != "\n":
                        chars[i] = " "
        if refs_start is not None:
            for i in range(refs_start, len(chars)):
                chars[i] = " "
        retrieval_text = "".join(chars)
        return {"full": full, "sents": sents, "refs": refs, "cut": cut, "mask": mask,
                "retrieval_text": retrieval_text, "refs_start": refs_start}

    # ------------------------------------------------------------ 阶段 1
    def candidates(self, retrieval_text, q_sentences=None):
        idx = self.idx
        lists = {}
        t0 = time.time()
        lists["winnowing"] = idx.search_winnowing(retrieval_text, topk=30)
        lists["minhash"] = idx.search_minhash(retrieval_text, topk=30)
        lists["tfidf"] = idx.search_tfidf(retrieval_text, topk=30)
        q_chunks = split_long_text(retrieval_text, SEG_MAX_CHARS, SEG_MAX_SENTS) or [retrieval_text[:SEG_MAX_CHARS]]
        q_embs = None
        if self.use_dense:
            q_embs = self.encode(q_chunks)
            lists["dense"] = [(d, s) for d, s, c in idx.search_dense_chunks(q_embs, topk=30)]
        else:
            lists["dense"] = []
        # RRF 融合
        rrf = defaultdict(float)
        for name, lst in lists.items():
            for rank, (d, sc) in enumerate(lst):
                rrf[d] += 1.0 / (RRF_K + rank + 1)
        ranked = sorted(rrf.items(), key=lambda x: -x[1])
        score_maps = {name: dict(lists[name]) for name in ("winnowing", "minhash", "tfidf", "dense")}
        cand = []
        for d, r in ranked[:N_CANDIDATES]:
            scores = {name: float(score_maps[name].get(d, 0.0)) for name in score_maps}
            cand.append({"doc_pos": int(d), "rrf": float(r), "scores": scores})
        return cand, lists, {"q_chunks": q_chunks, "q_embs": q_embs, "t_candidates": time.time() - t0}

    # ------------------------------------------------------------ 阶段 2：对单个候选做句子对齐
    def _doc_artifacts(self, doc_pos, src_text):
        """按文档缓存源句切分与 trigram（benchmark/批量查询时复用）。"""
        art = self._doc_cache.get(doc_pos)
        if art is not None:
            return art
        sents = [s for s in split_sentences(src_text) if content_length(s) >= 6]
        norms, tris = [], []
        for s in sents:
            n, _ = norm_with_map(s)
            norms.append(n); tris.append(trigram_counter(n))
        art = {"sents": sents, "norms": norms, "tris": tris}
        if len(self._doc_cache) > 256:
            self._doc_cache.clear()
        self._doc_cache[doc_pos] = art
        return art

    def _compare_candidate(self, q, cand, art, se, q_sent_norm, q_sent_trigram, q_sent_maps, q_sent_embs, min_match_chars=10):
        doc = self.idx.docs.iloc[cand["doc_pos"]]
        src_sents, s_norms, s_tri = art["sents"], art["norms"], art["tris"]
        if not src_sents:
            return None
        q_idx_valid = [i for i, s in enumerate(q["sents"]) if not s["heading"] and content_length(s["text"]) >= 6]
        if not q_idx_valid:
            return None
        qn = [q_sent_norm[i] for i in q_idx_valid]
        qt = [q_sent_trigram[i] for i in q_idx_valid]
        qe = q_sent_embs[q_idx_valid] if q_sent_embs is not None else None
        sim_dense = (qe @ se.T) if (qe is not None and se is not None) else None
        # 全局语义对齐强度：用于判断是否值得启用较宽松的改写匹配（整篇改写）
        loose_para = False
        if sim_dense is not None and len(sim_dense):
            best_q = sim_dense.max(axis=1)
            dense_doc = float(cand["scores"].get("dense", 0.0))
            loose_para = bool((float(best_q.mean()) >= 0.90 or dense_doc >= 0.93) and float(np.median(best_q)) >= 0.88)

        pairs = []
        for a, qi in enumerate(q_idx_valid):
            qa_cnt, qa_norm = qt[a]
            for b in range(len(src_sents)):
                sem = float(sim_dense[a, b]) if sim_dense is not None else 0.0
                if sem < 0.80 and sim_dense is not None:
                    # 有语义信号时先按语义预过滤，省去绝大多数 Counter 求交
                    continue
                sb_cnt, sb_norm = s_tri[b]
                lex = cosine_counters(qa_cnt, qa_norm, sb_cnt, sb_norm)
                if lex < 0.25 and sem < 0.80:
                    continue
                sm_ratio = 0.0
                if lex < 0.42 and (lex >= 0.30 or sem >= 0.90):
                    # lex 已达字面阈值时 SequenceMatcher 只影响 conf 缩放，跳过以省时
                    sm_ratio = difflib.SequenceMatcher(None, qn[a], s_norms[b], autojunk=False).ratio()
                lit = max(lex, sm_ratio)
                if lit >= 0.42:
                    kind = "literal"
                    conf = min(1.0, max(0.35, (lit - 0.25) / 0.65))
                    score = 0.7 * lit + 0.3 * sem if sim_dense is not None else lit
                elif (sem >= 0.90 and (lex >= 0.12 or sem >= 0.94)) or (loose_para and sem >= 0.84):
                    kind = "paraphrase"
                    if loose_para:
                        conf = min(0.88, max(0.20, (sem - 0.82) / 0.12))
                    else:
                        conf = min(0.90, max(0.25, (sem - 0.86) / 0.10))
                    score = 0.25 * lit + 0.75 * sem
                else:
                    continue
                pairs.append({"a": a, "qi": qi, "b": b, "lex": float(lex), "sm": float(sm_ratio), "sem": float(sem),
                              "lit": float(lit), "kind": kind, "conf": float(conf), "score": float(score)})
        if not pairs:
            return None
        # 贪心一对一匹配（按得分降序）
        pairs.sort(key=lambda p: (-p["score"], -p["lit"]))
        used_q, used_s, chosen = set(), set(), []
        for p in pairs:
            if p["a"] in used_q or p["b"] in used_s:
                continue
            used_q.add(p["a"]); used_s.add(p["b"]); chosen.append(p)
        # 相邻扩展（低阈值），帮助把连续复制的边界句纳入
        for p in list(chosen):
            for da, db in ((1, 1), (-1, -1), (1, 0), (0, 1), (-1, 0), (0, -1)):
                a2, b2 = p["a"] + da, p["b"] + db
                if a2 < 0 or b2 < 0 or a2 >= len(q_idx_valid) or b2 >= len(src_sents):
                    continue
                if a2 in used_q or b2 in used_s:
                    continue
                lex = cosine_counters(qt[a2][0], qt[a2][1], s_tri[b2][0], s_tri[b2][1])
                sem = float(sim_dense[a2, b2]) if sim_dense is not None else 0.0
                if lex >= 0.30 or (sem >= 0.90 and lex >= 0.10) or sem >= 0.94 or (loose_para and sem >= 0.84):
                    lit = lex
                    conf = min(0.85, max(0.3, (max(lex, sem) - 0.25) / 0.7))
                    np_ = {"a": a2, "qi": q_idx_valid[a2], "b": b2, "lex": float(lex), "sm": 0.0, "sem": float(sem),
                           "lit": float(lit), "kind": "literal" if lex >= 0.30 else "paraphrase",
                           "conf": float(conf), "score": float(max(lex, sem))}
                    used_q.add(a2); used_s.add(b2); chosen.append(np_)

        # 纯改写来源门控：必须有文档级语义对齐证据（避免语义相近但非抄袭的误报）
        has_literal = any(p["kind"] == "literal" for p in chosen)
        if not has_literal:
            nq = len(q_idx_valid)
            dense_doc = float(cand["scores"].get("dense", 0.0))
            ok = ((dense_doc >= 0.90 and len(chosen) >= max(2, int(0.15 * nq) + 1))
                  or (dense_doc >= 0.945 and len(chosen) >= 2)
                  or (dense_doc >= 0.95 and len(chosen) >= 1))
            if not ok:
                return None
        # 构建高亮区间与加权覆盖
        full = q["full"]
        weight_by_char = np.zeros(len(full), dtype=np.float32)
        spans = []
        for p in chosen:
            qs = q["sents"][p["qi"]]
            q_start, q_end = qs["start"], qs["end"]
            s_sent = src_sents[p["b"]]
            sn_full = s_norms[p["b"]]
            # 在规范化序列上找逐字匹配块（映射回原文），query 映射已在 check() 预计算
            q_norm_sent, qmap_sent = q_sent_norm[p["qi"]], q_sent_maps[p["qi"]]
            if p["kind"] == "paraphrase" and p["lex"] < 0.25:
                # 低词面重合的改写句对：直接走整句语义片段，跳过昂贵的逐字对齐
                blocks = []
            else:
                sm = difflib.SequenceMatcher(None, q_norm_sent, sn_full, autojunk=False)
                blocks = [b for b in sm.get_matching_blocks() if b.size >= min_match_chars]
            sent_weight = np.zeros(q_end - q_start, dtype=np.float32)
            made_literal = False
            for b in blocks:
                qa = qmap_sent[b.a] if b.a < len(qmap_sent) else len(qs["text"]) - 1
                qb = qmap_sent[min(b.a + b.size - 1, len(qmap_sent) - 1)] + 1 if qmap_sent else 0
                # 规范化字符对应到原文的完整字符范围
                a_orig = q_start + qa; b_orig = q_start + qb
                seg_mask = q["mask"][a_orig:b_orig]
                n_content = int(seg_mask.sum())
                if n_content < min(2, b.size):
                    continue
                sent_weight[qa:qb] = np.maximum(sent_weight[qa:qb], p["conf"])
                made_literal = True
                spans.append({"start": a_orig, "end": b_orig, "type": "literal", "similarity": float(p["conf"]),
                              "lex": p["lex"], "sem": p["sem"], "source_snippet": s_sent[:160]})
            # 逐字覆盖不足有效字符的一半 → 用整句作为语义/改写匹配
            sent_content = max(1, int(q["mask"][q_start:q_end].sum()))
            lit_content = int((sent_weight > 0)[q["mask"][q_start:q_end]].sum())
            if not made_literal or lit_content < 0.45 * sent_content:
                # 取整句
                w = p["conf"] if p["kind"] == "paraphrase" else max(p["conf"], 0.4)
                sub_mask = q["mask"][q_start:q_end]
                sent_weight[sub_mask] = np.maximum(sent_weight[sub_mask], w)
                spans.append({"start": q_start, "end": q_end, "type": "paraphrase" if p["kind"] == "paraphrase" else "literal",
                              "similarity": float(p["conf"]), "lex": p["lex"], "sem": p["sem"], "source_snippet": s_sent[:160]})
            # 回填全局权重（仅有效字符）
            seg_mask = q["mask"][q_start:q_end]
            w_now = sent_weight * seg_mask
            weight_by_char[q_start:q_end] = np.maximum(weight_by_char[q_start:q_end], w_now)

        # 过滤过短片段（逐字块 < min_match_chars 有效字符）
        spans2 = []
        for sp in spans:
            nc = int(q["mask"][sp["start"]:sp["end"]].sum())
            if sp["type"] == "literal" and nc < min_match_chars:
                continue
            spans2.append(sp)
        # 合并同一来源相邻/重叠区间
        spans2.sort(key=lambda x: (x["start"], -x["end"]))
        merged = []
        for sp in spans2:
            if merged and sp["start"] <= merged[-1]["end"] + 1 and sp["type"] == merged[-1]["type"]:
                m = merged[-1]
                m["end"] = max(m["end"], sp["end"]); m["similarity"] = max(m["similarity"], sp["similarity"])
                m["lex"] = max(m["lex"], sp["lex"]); m["sem"] = max(m["sem"], sp["sem"])
            else:
                merged.append(dict(sp))
        # 重新计算权重只保留保留的片段
        total_content = max(1, int(q["mask"].sum()))
        matched_weighted = float(weight_by_char[q["mask"]].sum())
        coverage = matched_weighted / total_content
        return {
            "doc_pos": cand["doc_pos"], "doc_id": str(doc["doc_id"]), "source": str(doc["source"]), "lang": str(doc["lang"]),
            "rrf": cand["rrf"], "scores": cand["scores"], "coverage": coverage,
            "matched_weighted": matched_weighted, "n_sent_pairs": len(chosen), "spans": merged,
            "weight_by_char": weight_by_char,
        }

    # ------------------------------------------------------------ 主入口
    def check(self, paragraphs, exclude_quotes=True, exclude_references=True, min_match_chars=10,
              top_sources=5):
        if isinstance(paragraphs, str):
            paragraphs = [p.strip() for p in re.split(r"\n\s*\n", paragraphs) if p.strip()] or [paragraphs.strip()]
        t0 = time.time()
        q = self._prepare_query(paragraphs, exclude_quotes=exclude_quotes, exclude_references=exclude_references)
        full = q["full"]
        total_content = int(q["mask"].sum())
        if total_content == 0:
            return {"error": "no content", "overall_similarity": 0.0, "band": "blue", "top_sources": [], "highlights": []}
        cands, lists, info = self.candidates(q["retrieval_text"])
        # 预先编码 query 句子
        q_sents = q["sents"]
        q_sent_norm, q_sent_tri, q_sent_maps = [], [], []
        for s in q_sents:
            n, mp = norm_with_map(s["text"])
            q_sent_norm.append(n); q_sent_tri.append(trigram_counter(n)); q_sent_maps.append(mp)
        q_sent_embs = None
        if self.use_dense and q_sents:
            q_sent_embs = self.encode([s["text"] for s in q_sents])
        # 跨候选一次批量编码源句（此前逐候选各编码一次，批小且重复 launch）
        arts, src_embs = [], []
        if self.use_dense and cands:
            all_texts, spans_se = [], []
            for c in cands:
                art = self._doc_artifacts(c["doc_pos"], str(self.idx.docs.iloc[c["doc_pos"]]["text"]))
                arts.append(art)
                spans_se.append((len(all_texts), len(all_texts) + len(art["sents"])))
                all_texts.extend(art["sents"])
            if all_texts:
                enc_all = self.encode(all_texts)
                src_embs = [enc_all[a:b] if b > a else None for a, b in spans_se]
            else:
                src_embs = [None] * len(cands)
        else:
            for c in cands:
                arts.append(self._doc_artifacts(c["doc_pos"], str(self.idx.docs.iloc[c["doc_pos"]]["text"])))
            src_embs = [None] * len(cands)
        results = []
        for ci_, c in enumerate(cands):
            try:
                r = self._compare_candidate(q, c, arts[ci_], src_embs[ci_], q_sent_norm, q_sent_tri, q_sent_maps, q_sent_embs, min_match_chars=min_match_chars)
            except Exception as e:
                import os as _os
                if _os.environ.get("PLAG_DEBUG"):
                    raise
                r = None
            if r is not None:
                results.append(r)
        # 来源排序：覆盖率为主，叠加 TF-IDF/语义检索证据（同一新闻多份拷贝时避免仅凭偶合词面误排）
        for r in results:
            sc = r["scores"]
            r["rank_score"] = float(r["coverage"] + 0.30 * sc.get("dense", 0.0) + 0.15 * sc.get("tfidf", 0.0) + 0.05 * sc.get("winnowing", 0.0))
        results.sort(key=lambda x: -x["rank_score"])
        # 并集覆盖率
        union_w = np.zeros(len(full), dtype=np.float32)
        for r in results:
            union_w = np.maximum(union_w, r["weight_by_char"])
        matched_weighted = float(union_w[q["mask"]].sum())
        overall = matched_weighted / total_content
        # 高亮（top_sources 的片段区间合并；区间含空格与标点）
        keep_sources = results[:top_sources]
        raw_spans = []
        for r in keep_sources:
            for sp in r["spans"]:
                raw_spans.append((sp["start"], sp["end"], r["doc_id"], sp["type"], float(sp["similarity"])))
        raw_spans.sort(key=lambda x: (x[0], -x[1]))
        merged_hl = []
        for a, b, did, typ, sim in raw_spans:
            if merged_hl and a <= merged_hl[-1][1] + 2:
                m = merged_hl[-1]
                m[1] = max(m[1], b)
                if sim > m[4]:
                    m[2], m[3], m[4] = did, typ, sim
            else:
                merged_hl.append([a, b, did, typ, sim])
        highlights = []
        for a, b, did, typ, sim in merged_hl:
            while a < b and full[a].isspace():
                a += 1
            while b > a and full[b - 1].isspace():
                b -= 1
            if b - a >= 6:
                highlights.append({"start": a, "end": b, "text": full[a:b], "source_doc_id": did,
                                   "type": typ, "similarity": float(sim)})
        def band_of(x):
            if x <= 0.0001: return "blue"
            if x < 0.25: return "green"
            if x < 0.50: return "yellow"
            if x < 0.75: return "orange"
            return "red"
        out_sources = []
        for r in keep_sources:
            if r["coverage"] <= 0.001:
                continue
            doc = self.idx.docs.iloc[r["doc_pos"]]
            spans = []
            for sp in r["spans"]:
                a, b = sp["start"], sp["end"]
                txt = full[a:b]
                if len(txt) > 300:
                    txt = txt[:300] + "…"
                spans.append({"start": a, "end": b, "text": txt, "type": sp["type"],
                              "similarity": sp["similarity"], "lex": sp["lex"], "sem": sp["sem"],
                              "source_snippet": sp["source_snippet"]})
            out_sources.append({
                "doc_id": r["doc_id"], "source": r["source"], "lang": r["lang"],
                "coverage": r["coverage"], "rank_score": r.get("rank_score", r["coverage"]), "rrf": r["rrf"], "algo_scores": r["scores"],
                "n_sent_pairs": r["n_sent_pairs"], "n_spans": len(spans),
                "title": str(doc.get("title", ""))[:120] if "title" in doc else "",
                "preview": str(doc["text"])[:200].replace("\n", " "),
                "spans": spans,
            })
        return {
            "overall_similarity": float(overall),
            "band": band_of(overall),
            "n_content_chars": total_content,
            "matched_chars": matched_weighted,
            "n_paragraphs": len(paragraphs),
            "n_sentences_scored": len(q_sents),
            "n_refs_excluded": len(q["refs"]),
            "n_quotes_excluded": len(quote_spans(full)) if exclude_quotes else 0,
            "top_sources": out_sources,
            "highlights": highlights,
            "candidates_considered": len(cands),
            "query_chunks": len(info["q_chunks"]),
            "elapsed_s": time.time() - t0,
            "params": {"win_k": 5, "win_w": 4, "min_match_chars": min_match_chars,
                       "exclude_quotes": exclude_quotes, "exclude_references": exclude_references},
        }
