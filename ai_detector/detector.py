# -*- coding: utf-8 -*-
"""AI 写作检测器：滑窗切段 -> 窗口概率 -> 句子 token 加权聚合 -> AI 句占比判定。

参考 Turnitin AIW-2/AIR-1 与 Hastewire Oculus 的句子级设计；不依赖查重模块，
仅共享 common.text 文本层。模型目录默认 models/finetuned（含 calibration.json）。
"""
import json, re, sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common.text import REF_RE, detect_lang, is_heading, split_sentences

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LAT_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*")


def classify_ai_verdict(headline_ai_prob, strict_sentence_share, share_ge_50):
    """统一文档判定口径。

    headline_ai_prob: token 加权平均概率；
    strict_sentence_share: ≥严格阈值（校准后验证集 FPR≤1%，约 0.956）的句子占比；
    share_ge_50: 概率 ≥0.5 的句子占比。
    只看 strict share 会把“大量句子都在 80%~95%”误判为 Human，
    因此任一高风险信号达到阈值时都不判 Human。
    """
    headline = float(headline_ai_prob or 0.0)
    strict_share = float(strict_sentence_share or 0.0)
    ge50_share = float(share_ge_50 or 0.0)
    if headline >= 0.70 or strict_share >= 0.50 or ge50_share >= 0.70:
        return "AI"
    if headline >= 0.50 or strict_share > 0.20 or ge50_share >= 0.50:
        return "Mixed"
    return "Human"


class Evaluator:
    def __init__(self, model_dir, calibration="auto", max_len=256, max_window_sentences=8, device=None):
        self.model_dir = Path(model_dir)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_len
        self.max_window_sentences = max_window_sentences
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(self.model_dir), dtype=torch.bfloat16).to(self.device).eval()
        self.temperature = 1.0
        self.calib = None
        cal_path = Path(calibration) if calibration not in ("auto", "none", None) else self.model_dir / "calibration.json"
        if calibration != "none" and cal_path.exists():
            self.calib = json.loads(cal_path.read_text(encoding="utf-8"))
            self.temperature = float(self.calib.get("temperature", 1.0))
        self.sentence_threshold = float((self.calib or {}).get("thresholds", {}).get("fpr1pct") or 0.5)
        self.doc_share_threshold = float((self.calib or {}).get("doc_ai_share_threshold", 0.20))
        print(f"[模型] {self.model_dir}  temperature={self.temperature:.4f}  sentence_thr={self.sentence_threshold:.4f}  device={self.device}", file=sys.stderr)

    @torch.no_grad()
    def score_texts(self, texts, batch_size=32):
        if not texts:
            return np.zeros(0, dtype=np.float32)
        order = np.argsort([len(t) for t in texts], kind="stable")
        out = np.zeros(len(texts), dtype=np.float32)
        for i in range(0, len(texts), batch_size):
            b = order[i:i + batch_size]
            enc = self.tok([texts[j] for j in b], truncation=True, max_length=self.max_len, padding=True,
                           return_tensors="pt", return_token_type_ids=False)
            enc = {k: v.to(self.device, non_blocking=True) for k, v in enc.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if self.device == "cuda" else torch.float32):
                logits = self.model(**enc).logits.float() / self.temperature
            out[b] = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        return out

    def count_tokens(self, text):
        return len(self.tok(text, add_special_tokens=False)["input_ids"])

    def score_document(self, paragraphs, include_references=False):
        # 1) 去掉参考文献部分
        cut = len(paragraphs)
        if not include_references:
            for i, par in enumerate(paragraphs):
                if REF_RE.match(par.strip()):
                    cut = i
                    break
        body_paras = paragraphs[:cut]
        ref_paras = paragraphs[cut:]

        # 2) 句子切分
        sentences = []  # {pidx, pidx_display, text, tokens, heading}
        for pi, par in enumerate(body_paras):
            heading = is_heading(par)
            for st in split_sentences(par):
                sentences.append({"pidx": pi, "text": st, "tokens": max(1, self.count_tokens(st)), "heading": heading})
        if not sentences:
            return {"error": "no text"}

        # 3) 滑窗
        max_body = self.max_len - 2
        windows = []
        n = len(sentences)
        for s in range(n):
            idxs, toks = [], 0
            for j in range(s, min(n, s + self.max_window_sentences)):
                t = sentences[j]["tokens"]
                if idxs and toks + t > max_body:
                    break
                idxs.append(j); toks += t
                if toks >= max_body:
                    break
            windows.append(idxs)
        w_texts = [" ".join(sentences[j]["text"] for j in w) for w in windows]
        w_probs = self.score_texts(w_texts)

        # 4) 句子分数 = 覆盖该句的窗口分数的 token 加权平均
        acc = np.zeros(n, dtype=np.float64); wsum = np.zeros(n, dtype=np.float64)
        for w, p in zip(windows, w_probs):
            for j in w:
                wt = sentences[j]["tokens"]
                acc[j] += float(p) * wt; wsum[j] += wt
        sent_scores = acc / np.maximum(wsum, 1e-9)
        for j in range(n):
            sentences[j]["score"] = float(sent_scores[j])
            sentences[j]["flagged"] = bool(sent_scores[j] >= self.sentence_threshold)

        # 5) 文档级汇总（标题不计入文档判定）
        content_idx = [j for j in range(n) if not sentences[j]["heading"]]
        if not content_idx:
            content_idx = list(range(n))
        toks_all = np.array([sentences[j]["tokens"] for j in content_idx], dtype=float)
        scores_all = np.array([sentences[j]["score"] for j in content_idx], dtype=float)
        flagged_all = scores_all >= self.sentence_threshold
        ge50_all = scores_all >= 0.5
        headline = float((scores_all * toks_all).sum() / toks_all.sum())
        share = float(flagged_all.mean())
        share_ge_50 = float(ge50_all.mean())
        n_flagged = int(flagged_all.sum())
        n_ge_50 = int(ge50_all.sum())
        total_toks = float(toks_all.sum()) or 1.0
        ai_token_share_strict = float(toks_all[flagged_all].sum() / total_toks)
        ai_token_share_50 = float(toks_all[ge50_all].sum() / total_toks)
        median_sentence_prob = float(np.median(scores_all)) if len(scores_all) else 0.0
        latin_words = sum(len(LAT_WORD_RE.findall(sentences[j]["text"])) for j in content_idx)
        cjk_chars = sum(len(CJK_RE.findall(sentences[j]["text"])) for j in content_idx)
        if cjk_chars > latin_words:
            length_units, length_kind = cjk_chars, "字"
        else:
            length_units, length_kind = latin_words, "words"
        lang = detect_lang(" ".join(par[:200] for par in body_paras))
        reliable = (length_units >= 100) if lang == "en" else (length_units >= 150)
        flagged_doc = share > self.doc_share_threshold
        label = classify_ai_verdict(headline, share, share_ge_50)
        if label == "AI":
            verdict_reason = "平均概率、严格命中占比或过半概率句子占比达到高风险阈值"
        elif label == "Mixed":
            verdict_reason = "平均概率或句子占比达到复核阈值，需结合高亮句人工判断"
        else:
            verdict_reason = "平均概率与两类句子占比均未达到复核阈值"

        # 6) 段落级汇总
        paras_out = []
        for pi, par in enumerate(body_paras):
            idxs = [j for j, s in enumerate(sentences) if s["pidx"] == pi]
            heading = is_heading(par)
            if not idxs:
                continue
            wt = np.array([sentences[j]["tokens"] for j in idxs], dtype=float)
            sc = np.array([sentences[j]["score"] for j in idxs], dtype=float)
            pscore = float((sc * wt).sum() / wt.sum())
            pshare = float((sc >= self.sentence_threshold).mean()) if len(sc) else 0.0
            pshare_ge_50 = float((sc >= 0.5).mean()) if len(sc) else 0.0
            if heading:
                plabel = "标题"
            elif pscore >= 0.70 or pshare >= 0.50:
                plabel = "AI"
            elif pscore >= 0.50 or pshare_ge_50 >= 0.50 or pshare > 0.20:
                plabel = "疑似AI"
            elif pscore >= 0.35 or pshare > 0 or pshare_ge_50 > 0:
                plabel = "部分疑似"
            else:
                plabel = "人工"
            paras_out.append({
                "index": pi + 1, "heading": heading, "score": pscore, "flagged_share": pshare,
                "share_ge_50": pshare_ge_50,
                "n_sentences": len(idxs), "label": plabel, "text": par,
                "sentence_indices": idxs,
            })
        for pi, par in enumerate(ref_paras):
            paras_out.append({"index": cut + pi + 1, "heading": False, "score": None, "flagged_share": None,
                              "n_sentences": 0, "label": "参考文献", "text": par, "sentence_indices": []})

        return {
            "file": None,
            "lang": lang,
            "length": {"value": length_units, "unit": length_kind, "latin_words": latin_words, "cjk_chars": cjk_chars},
            "n_paragraphs_total": len(paragraphs),
            "n_paragraphs_scored": len(body_paras),
            "n_reference_paragraphs": len(ref_paras),
            "n_sentences": len(content_idx),
            "n_windows": len(windows),
            "headline_ai_prob": headline,
            "ai_sentence_share": share,
            "ai_sentence_share_50": share_ge_50,
            "n_flagged_sentences": n_flagged,
            "n_sentences_ge_50": n_ge_50,
            "ai_token_share_strict": ai_token_share_strict,
            "ai_token_share_50": ai_token_share_50,
            "median_sentence_prob": median_sentence_prob,
            "turnitin_style_flagged": bool(flagged_doc),
            "verdict_label": label,
            "verdict_reason": verdict_reason,
            "reliable": bool(reliable),
            "thresholds": {"sentence": self.sentence_threshold, "doc_share": self.doc_share_threshold,
                           "temperature": self.temperature, "max_len": self.max_len,
                           "max_window_sentences": self.max_window_sentences},
            "paragraphs": paras_out,
            "sentences": sentences,
            "windows": [{"sentence_indices": w, "prob": float(p)} for w, p in zip(windows, w_probs)],
        }


    def close(self):
        del self.model
        self.tok = None
        if self.device == "cuda":
            torch.cuda.empty_cache()
