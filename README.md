# AI Text Detector — 本地检测流水线（AI 写作检测 + 查重）

完全本地运行的中英文双检测器。训练与评测的中间文件已删除，本目录只保留可直接运行的检测流水线、最终模型、查重索引、前端和最终报告。

## 快速开始

仓库包含源码、已构建的前端、示例文档和检测报告。模型权重、分词器、校准参数、查重原文库与索引存放在 [GitHub Releases](https://github.com/littleVangohn/AI_Text_Detector/releases/tag/runtime-v2)。克隆仓库或解压源码后，在根目录运行以下命令。下载脚本只使用 Python 标准库。

在 Windows PowerShell 中安装依赖并恢复完整运行环境（Python 3.13）：

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe download_runtime.py
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

完整下载约 1.49 GB，共 60 个分卷。脚本按 `runtime.json` 校验每卷的 SHA-256，解压至 `models/finetuned/`、`models/base/` 和 `similarity/db/`，会覆盖这些目录下的同名文件。中断后重新执行可复用已校验的分卷。成功后可删除 `cache/runtime-v2/`。只需要单项功能时可加 `--mode ai` 或 `--mode similarity`。

如需修改前端，可用 Node.js 重新构建：

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
```

### 命令行检测

在 `D:\AI_Text_Detector` 根目录：

```bash
.venv/Scripts/python.exe run_check.py RDL_English.docx            # AI 检测 + 查重
.venv/Scripts/python.exe run_check.py RDL_English.docx --mode ai  # 只跑 AI 检测
.venv/Scripts/python.exe run_check.py RDL_English.docx --mode similarity --top 5
.venv/Scripts/python.exe run_check.py --text "一段待检测的文本" --sentences
```

### 网页后端

```bash
$env:PORT="8765"
$env:TEXTFLAG_DEVICE="cuda"
.venv\Scripts\python.exe backend\app.py
# 打开 http://127.0.0.1:8765/
```

后端接口为 `POST /api/check`，返回 AI 平均概率、严格阈值命中占比、概率 ≥50% 的句子占比、查重率与 PDF 报告地址。详细说明见 `backend/README.md`。

## 目录结构

```text
run_check.py                  # 命令行统一入口（--mode both|ai|similarity）
requirements.txt              # Python 依赖（含 PyTorch CUDA 索引与后端依赖）
README.md                     # 本说明

common/
  text.py                     # 共享文本层：docx/pdf/txt 读取、分句、规范化、引文处理

ai_detector/
  detector.py                 # AI 检测器：滑窗评分、句子聚合、统一综合判定

backend/
  app.py                      # FastAPI 服务：/api/check、/api/health、PDF 下载
  report_pdf.py               # Turnitin 式 PDF 报告生成
  README.md                   # 后端运行与部署说明

similarity/
  plagcheck/
    text.py                   # 转发到 common.text 的兼容层
    hash.py                   # Winnowing / MinHash
    dense.py                  # Granite-R2 语义编码器
    index.py                  # 参考库四路索引加载与检索
    engine.py                 # 两阶段混合查重引擎
  db/                         # 预构建参考库与索引（30,547 篇）
  BENCHMARK.md                # 查重算法对比基准
  README.md                   # 查重模块说明

frontend/
  index.html                  # 页面入口
  main.js / style.css / report.js
  public/                     # 图片与图标素材
  dist/                       # 已构建静态前端

models/
  finetuned/                  # 最终 AI 检测模型（best epoch 2）及校准参数
  base/granite-embedding-311m-multilingual-r2/
                              # 基座模型，同时供查重语义编码器使用

outputs/
  REPORT.md                   # 最终评测报告
  RDL_ai.json                 # RDL_English.docx 的 AI 检测明细
  RDL_similarity.json         # RDL_English.docx 的查重明细
  reports/                    # 示例报告及后端生成的检测记录

RDL_English.docx              # 已修订测试文档
Turnitin_2024_p05-12.pdf      # Turnitin AIW-2/AIR-1 技术白皮书
image/                        # 用户提供的设计素材
.venv/                        # 项目 Python 环境
```

## AI 写作检测器

- 基座为 `ibm-granite/granite-embedding-311m-multilingual-r2`，微调 5 epochs 后选择验证集最佳 epoch 2。
- 判定顺序：滑窗评分 → 句子 token 加权聚合 → 同时查看平均概率、严格阈值命中占比和概率 ≥50% 的句子占比。
- 严格句子阈值为校准后的 0.9555；综合判定只要平均概率、严格命中占比或 ≥50% 句子占比任一达到复核阈值，就不会再判为低风险。
- 验证集结果（epoch 2）：AUROC 0.9867、Accuracy@0.5 94.29%、TPR@1%FPR 85.16%。
- 温度校准参数 T=1.0874。详细外部测试、MAGE 标签更正及基线完成情况见 `outputs/REPORT.md`。

## 查重

- 两阶段混合架构：Winnowing、MinHash-LSH、字符 2-3gram TF-IDF、Granite-R2 语义向量四路召回，经 RRF 融合后做句子级对齐与加权覆盖率计算。
- 默认排除引文和参考文献；输出逐字/改写片段、相似来源与各算法分数。
- 最终基准（206 条查询）：混合算法 Top-1 91.7%、MRR 0.921、AUROC 0.9506、FPR@TPR90 6.0%、原创对照均分 0.044、平均耗时 818ms。
- 检索命中最强的是 TF-IDF（Top-1 96.2%），阈值区分最好的是语义向量（AUROC 0.9754）；混合算法用于生成可解释的文档相似度和高亮。详见 `similarity/BENCHMARK.md`。

## RDL_English.docx 定稿结果

- AI 平均概率：**24.3%**
- 严格阈值命中占比：**0.0%**（0/57）
- 概率 ≥50% 的句子占比：**0.0%**
- 查重率：**3.6%**
- 结论：暂未发现明显 AI 特征；查重为绿带。

两项指标均是概率或线索，不能单独证明作者身份，也不应作为处分或结论的唯一依据。
