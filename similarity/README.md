# 本地查重（文本相似度检测）模块

`D:\AI_Text_Detector\similarity\` 是一个**完全本地运行**的中英文查重系统，思路参考 Turnitin Similarity Report（指纹 + 来源库 + 匹配词数/总词数）以及 PAN 抄袭检测评测中表现最好的**两阶段混合架构**（词面检索 + 语义检索 + 精细对齐）。它与上一级目录的 AI 写作检测器（`ai_detector/detector.py`（统一入口为根目录 `run_check.py`））是两套独立工具：

| | 查重（本目录） | AI 写作检测（上级目录） |
|---|---|---|
| 判断依据 | 与本地参考库的字面/语义重合 | 文本统计风格（分类器概率） |
| 是否需要原文在库中 | 需要 | 不需要 |
| 输出 | 相似度 %、来源列表、逐字/改写高亮片段 | AI 概率、段落/句子热图 |

## 1. 为什么选“混合算法”

调研 Turnitin 公开资料、MOSS/Winnowing、MinHash-LSH、VSM/TF-IDF、Sentence-BERT 语义相似度以及 PAN 2014–2026 评测结果后，结论一致：**没有单一算法在所有场景都最好**。

- **Winnowing 指纹**（MOSS 风格，k=5 token、窗口 w=4）：逐字/近逐字复制几乎必中、毫秒级、几乎零误报；但**改写/回译完全失效**。
- **MinHash-LSH**（96 置换、24 带）：对乱序/增删更稳，速度快；但对短文本和低重合不敏感（本基准 Top-1 只有 41%）。
- **字符 2-3gram TF-IDF 余弦**：词面变化/轻改写仍然强；纯语义改写会掉分，且同领域原创文本余弦偏高。
- **语义向量**（Granite-Embedding-311M-Multilingual-R2，2026-04，CLS pooling，片段级）：抓住 AI 改写/回译/同义替换，检索命中率最高；但**任何同主题文本的余弦都偏高（原创对照均分 0.9+）**，单独拿它做阈值不可靠。
- **本系统的混合算法**：四路候选 → RRF 融合 → 句子级精细对齐（逐字块用 `difflib` 对齐并映射回原文位置；语义匹配按置信度折算）→ 覆盖率加权汇总 + 纯改写来源文档级门控。既保留指纹类的高精度，又获得语义类的改写召回，同时把原创对照相似度压到很低。

基准对比详见 [`BENCHMARK.md`](BENCHMARK.md)。

## 2. 混合查重流水线

```
查询文档 (.txt/.md/.docx)
  │  分段 → 分句 → 默认屏蔽 References/参考文献、引号内文字（可开关）
  ▼
阶段 1：四路候选召回（各取 Top-30，RRF k=60 融合 → 取 Top-10 进入精细比对）
  A. Winnowing 指纹倒排（3.84M 指纹对，k=5, w=4）
  B. MinHash-LSH（96 置换，24 带，估计 Jaccard）
  C. 字符 2-3gram 哈希 TF-IDF（2^19 维，L2 归一化余弦）
  D. 语义向量：Granite-R2 片段级向量（160,853 个片段，768 维，CLS pooling）
  ▼
阶段 2：句子级精细对齐（对每个候选来源）
  · 句对相似度 = 字符 trigram 余弦 / SequenceMatcher 字面比 / 语义余弦
  · 种子匹配：字面 ≥0.42；或语义 ≥0.90 且词面 ≥0.12／语义 ≥0.94；整篇改写（loose）时语义 ≥0.84
  · 贪心一对一 + 相邻句扩展
  · 逐字块对齐高亮（长度 ≥ min_match_chars），语义匹配标为“改写”并按置信度加权
  · 纯改写来源门控：必须有文档级语义对齐证据（dense≥0.90 且 ≥2 句、dense≥0.945 且 ≥2 句，或 dense≥0.95 且 ≥1 句），过滤偶合句
  ▼
汇总
  · 来源覆盖率 = 该来源加权匹配有效字符 / 全文有效字符
  · 总体相似度 = 多来源区间并集加权覆盖 / 全文有效字符（Turnitin 式“匹配词数 ÷ 总词数”）
  · 色带：蓝 0% / 绿 1-24% / 黄 25-49% / 橙 50-74% / 红 75-100%
  · 输出 Top 来源、逐字/改写高亮片段、各算法原始分数
```

## 3. 参考库（`db/`）

| 项 | 值 |
|---|---|
| 文档数 | **30,547** 篇（英文 20,462 / 中文 10,085） |
| 来源 | MAGA 中英人类文本、AIGC-text-bank 人类文本、HC3 人类回答、human-vs-ai-50k 人类文本、DAIGT 人类作文、DetectRL-X 人类原文（中英各约 6,000，用于改写/回译基准） |
| 语义片段 | 160,853 个（≤360 字符、≤3 句），`dense_embs.npy` 247 MB |
| 指纹倒排 | 3.84M 条（`winnow_fp.npy` + `winnow_doc.npy`） |
| MinHash | 签名 96×30,547，24 带排序索引（`minhash.npz`） |
| TF-IDF | 30,547 × 524,288，25.9M 非零（`tfidf_mat.npz` + `tfidf_idf.npy`） |

> 参考库索引为预构建产物（`db/` 下 docs/chunks 与四类索引），检测流水线直接加载；原始语料与构建脚本已在精简清理中删除，如需扩库需重新准备语料并重建索引。

## 4. 使用方法

```bash
# 在 D:\AI_Text_Detector 根目录下（统一入口，--mode similarity 只跑查重）
.venv/Scripts/python.exe run_check.py 你的文档.docx --mode similarity
.venv/Scripts/python.exe run_check.py 论文.txt --mode similarity --top 10 --include-quotes --include-references
.venv/Scripts/python.exe run_check.py --text "待查重的段落……" --mode similarity --json
.venv/Scripts/python.exe run_check.py 文档.docx --mode similarity --no-dense   # 只跑词面/指纹，约 0.2 秒/篇
```

Python API：

```python
import sys; sys.path.insert(0, r"D:\AI_Text_Detector\similarity")
from plagcheck.engine import HybridChecker
checker = HybridChecker()                       # 默认加载 dense_embs.npy，约 30 秒（含模型）
res = checker.check(paragraphs)                 # paragraphs: list[str] 或整段字符串
print(res["overall_similarity"], res["band"], res["top_sources"][0]["doc_id"], res["highlights"][:3])
```

## 5. 输出说明

- `overall_similarity`：0~1 的加权相似度；逐字匹配权重≈1，AI 改写按语义置信度 0.2~0.88 折算；分母为全文有效字符数（字母/数字/汉字，默认排除引文与参考文献）。
- `band`：Turnitin 风格色带（blue/green/yellow/orange/red）。
- `top_sources[i]`：`doc_id`、来源库、覆盖率、`algo_scores`（四路原始分：winnowing 包含度、minhash 估计 Jaccard、tfidf 余弦、dense 片段余弦）、逐条 `spans`（`literal` 逐字 / `paraphrase` 改写，`start/end` 为原文偏移，`similarity` 为置信度）。
- `highlights`：合并后的高亮片段，可直接做前端/报告高亮。
- 相似度是**线索不是结论**：正确引用、通用表述、同主题写作都会产生一定相似度，必须人工看来源与片段。

## 6. 已知局限

- 参考库来自公开数据集（约 3 万篇）而非全互联网；对库外文献的抄袭只能靠语义层部分发现（无法给出原文来源）。
- 跨语言抄袭（中译英/英译中）目前只能靠多语言语义向量弱检测（Granite-R2 支持 200+ 语言，但句子级阈值未针对翻译专门校准）。
- 语义改写检测依赖 Granite-R2 向量质量；对“深度改写且保留极少原词”的片段，召回有限（见基准 `paraphrase` 一行）。
- 同主题、同模板的原创文本（如相同题目的范文）可能产生语义相似分，需结合逐字高亮与人工判断。
- 性能：206 条基准中混合算法单次平均 818ms（RTX 5060，含四路检索与精细比对）；文档耗时随长度和候选数变化。参考库 3 万篇规模；百万级库建议换 FAISS/HNSW 与分片倒排。
