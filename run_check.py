# -*- coding: utf-8 -*-
"""统一检测入口：AI 写作检测 + 本地查重（相似度）。

用法：
  python run_check.py RDL_English.docx                  # 两项都跑
  python run_check.py RDL_English.docx --mode ai        # 只跑 AI 检测
  python run_check.py RDL_English.docx --mode similarity --top 5
  python run_check.py --text "一段待检测的文本" --sentences
  python run_check.py file.txt --json --output-dir outputs/run1
说明：
  - AI 检测：滑窗 + 句子聚合 + AI 句占比判定（模型 models/finetuned，已校准）。
  - 查重：Winnowing + MinHash-LSH + 字符 TF-IDF + 语义向量混合（similarity/db 参考库）。
  - 两项均为概率/线索指标，不能单独证明作者身份。
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for _k, _v in {
    "HF_HOME": str(ROOT / "cache" / "hf"),
    "HF_HUB_CACHE": str(ROOT / "cache" / "hf" / "hub"),
    "HF_DATASETS_CACHE": str(ROOT / "cache" / "hf" / "datasets"),
    "TORCH_HOME": str(ROOT / "cache" / "torch"),
    "TMP": str(ROOT / "cache" / "tmp"),
    "TEMP": str(ROOT / "cache" / "tmp"),
    "TOKENIZERS_PARALLELISM": "false",
    "HF_HUB_DISABLE_SYMLINKS_WARNING": "1",
    "PYTHONUTF8": "1",
}.items():
    os.environ.setdefault(_k, _v)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
import re

from common.text import extract_paragraphs


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def print_ai(res, show_sentences=False, max_preview=52):
    L = res["length"]
    print("\n================ AI 写作检测 ================")
    print(f"文件        : {res.get('file') or '(直接输入文本)'}")
    print(f"语言        : {'中文' if res['lang'] == 'zh' else '英文'}    长度: {L['value']:,} {L['unit']}")
    print(f"段落/句子   : {res['n_paragraphs_scored']} 段计分（另 {res['n_reference_paragraphs']} 段参考文献已跳过）, {res['n_sentences']} 句, {res['n_windows']} 个滑窗")
    print(f"AI 平均概率: {pct(res['headline_ai_prob'])}（token 加权平均，已温度校准）")
    print(f"严格阈值命中: {pct(res['ai_sentence_share'])}（{res['n_flagged_sentences']}/{res['n_sentences']} 句 ≥ 阈值 {res['thresholds']['sentence']:.3f}）")
    print(f"概率≥50%句子: {pct(res.get('ai_sentence_share_50'))}（{res.get('n_sentences_ge_50', 0)}/{res['n_sentences']} 句）")
    flag_txt = "检出 AI 生成内容（严格命中句占比 > 20%）" if res["turnitin_style_flagged"] else "未达到严格命中判定线（严格命中句占比 ≤ 20%）"
    print(f"Turnitin 规则: {flag_txt}")
    label_cn = {"AI": "AI 生成", "Mixed": "混合/需复核", "Human": "暂未发现明显 AI 特征"}[res["verdict_label"]]
    print(f"综合标签    : {res['verdict_label']}（{label_cn}）")
    if res.get("verdict_reason"):
        print(f"判定理由    : {res['verdict_reason']}")
    if not res["reliable"]:
        print("⚠️ 文本较短（<100 词/150 字），结果不稳定，仅供参考。")
    print("  说明：概率不是证据；人工润色、翻译、混合写作、非母语写作都可能造成误判。")
    print("\n---------------- 段落级别 ----------------")
    print(f"{'#':>3}  {'AI概率':>7}  {'AI句占比':>7}  {'判定':<6}  段落摘要")
    for p in res["paragraphs"]:
        preview = re.sub(r"\s+", " ", p["text"])[:max_preview]
        if p["score"] is None:
            print(f"{p['index']:>3}  {'--':>7}  {'--':>7}  {'参考文献':<6}  {preview}…")
        else:
            print(f"{p['index']:>3}  {pct(p['score']):>7}  {pct(p['flagged_share']):>7}  {p['label']:<6}  {preview}…")
    if show_sentences:
        print("\n---------------- 句子热图（[红]≥80%  [橙]≥阈值  [黄]≥阈值一半  [绿]<一半） ----------------")
        for p in res["paragraphs"]:
            if p["score"] is None or p["heading"]:
                continue
            print(f"\n[段 {p['index']}]")
            for j in p["sentence_indices"]:
                s = res["sentences"][j]
                sc = s["score"]
                if sc >= 0.8:
                    tag = "红"
                elif sc >= res["thresholds"]["sentence"]:
                    tag = "橙"
                elif sc >= res["thresholds"]["sentence"] * 0.5:
                    tag = "黄"
                else:
                    tag = "绿"
                print(f"  {'★' if s['flagged'] else ' '}[{tag} {100*sc:5.1f}%] {s['text']}")


def print_sim(res, top_n=5, preview_chars=90):
    band_cn = {"blue": "蓝(0%)", "green": "绿(1-24%)", "yellow": "黄(25-49%)", "orange": "橙(50-74%)", "red": "红(75-100%)"}
    print("\n================ 查重（相似度）================")
    print(f"文件/输入    : {res.get('file') or '(直接输入)'}")
    print(f"全文有效字符 : {res['n_content_chars']:,} 个（参考文献跳过 {res['n_refs_excluded']} 段，引文按设置屏蔽）")
    print(f"总体相似度   : {pct(res['overall_similarity'])}  [色带: {band_cn.get(res['band'], res['band'])}]  —— 匹配有效字符约 {res['matched_chars']:.0f} / {res['n_content_chars']}")
    print(f"比对范围     : 参考库 {res.get('db_docs', 0):,} 篇；候选 {res['candidates_considered']} 篇；查询片段 {res['query_chunks']} 个；耗时 {res['elapsed_s']:.2f}s")
    srcs = res.get("top_sources", [])
    if not srcs:
        print("\n未发现明显相似来源。")
        return
    print(f"\n---------------- Top {min(top_n, len(srcs))} 相似来源 ----------------")
    print(f"{'#':>2}  {'覆盖率':>7}  {'片段':>4}  {'类型':<10}  {'doc_id':<26} {'来源库':<22} 摘要")
    for i, s in enumerate(srcs[:top_n]):
        types = set(sp["type"] for sp in s["spans"])
        tcn = "逐字" if types == {"literal"} else ("改写" if types == {"paraphrase"} else "逐字+改写")
        prev = re.sub(r"\s+", " ", s.get("preview", ""))[:preview_chars]
        print(f"{i+1:>2}  {pct(s['coverage']):>7}  {s['n_spans']:>4}  {tcn:<10}  {s['doc_id']:<26} {s['source']:<22} {prev}…")
    print("\n---------------- 相似片段 ----------------")
    for h in res.get("highlights", [])[:40]:
        typ = "逐字" if h["type"] == "literal" else "改写"
        txt = re.sub(r"\s+", " ", h["text"])
        if len(txt) > 220:
            txt = txt[:220] + "…"
        print(f"[{typ} {100*h['similarity']:.0f}% → {h['source_doc_id']}] {txt}")
    if len(res.get("highlights", [])) > 40:
        print(f"…… 其余 {len(res['highlights']) - 40} 段见 JSON 输出")


def main():
    ap = argparse.ArgumentParser(description="AI 写作检测 + 本地查重（统一入口）")
    ap.add_argument("path", nargs="?", help=".txt / .md / .docx 文件路径")
    ap.add_argument("--text", default=None, help="直接传入文本")
    ap.add_argument("--mode", choices=["both", "ai", "similarity"], default="both")
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "finetuned"))
    ap.add_argument("--calibration", default="auto", help="auto|none|calibration.json 路径")
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--max-window-sentences", type=int, default=8)
    ap.add_argument("--device", default=None, help="cuda / cpu（默认自动）")
    ap.add_argument("--include-references", action="store_true", help="不跳过 References/参考文献 之后的内容")
    ap.add_argument("--include-quotes", action="store_true", help="查重时不屏蔽引号内文字")
    ap.add_argument("--no-dense", action="store_true", help="查重只用词面/指纹算法")
    ap.add_argument("--min-match", type=int, default=10, help="逐字匹配最少有效字符数")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--sentences", action="store_true", help="打印 AI 句子热图")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--output-dir", default=None, help="把 ai.json / similarity.json 写到该目录")
    args = ap.parse_args()

    if args.text is not None:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", args.text) if p.strip()] or [args.text.strip()]
        title = None
    elif args.path:
        paragraphs = extract_paragraphs(args.path)
        title = os.path.basename(args.path)
    else:
        ap.error("需要提供文件路径或 --text")

    results = {}
    if args.mode in ("both", "ai"):
        from ai_detector.detector import Evaluator
        ev = Evaluator(args.model_dir, calibration=args.calibration, max_len=args.max_len,
                       max_window_sentences=args.max_window_sentences, device=args.device)
        res = ev.score_document(paragraphs, include_references=args.include_references)
        ev.close()
        res["file"] = title
        results["ai"] = res
        if res.get("error"):
            print(f"AI 检测错误: {res['error']}")
        elif not args.json:
            print_ai(res, show_sentences=args.sentences)

    if args.mode in ("both", "similarity"):
        sim_root = str(ROOT / "similarity")
        if sim_root not in sys.path:
            sys.path.insert(0, sim_root)
        from plagcheck.engine import HybridChecker
        checker = HybridChecker(use_dense=not args.no_dense, device=args.device)
        res = checker.check(paragraphs, exclude_quotes=not args.include_quotes,
                            exclude_references=not args.include_references,
                            min_match_chars=args.min_match, top_sources=args.top)
        res["file"] = title
        res["db_docs"] = checker.idx.n_docs
        res["algorithms"] = ["winnowing", "minhash", "tfidf", "dense"] if checker.use_dense else ["winnowing", "minhash", "tfidf"]
        results["similarity"] = res
        if not args.json:
            print_sim(res, top_n=args.top)
        del checker

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        if "ai" in results:
            (out / "ai.json").write_text(json.dumps(results["ai"], ensure_ascii=False, indent=2), encoding="utf-8")
        if "similarity" in results:
            (out / "similarity.json").write_text(json.dumps(results["similarity"], ensure_ascii=False, indent=2), encoding="utf-8")
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
