# TextFlag 后端（AI 写作检测 + 查重）

模型运行在**服务器**上（Python），不在网页里。浏览器只把文件发到 `/api/check`，后端用本项目的两个模型检测后返回百分比，并生成可下载的 PDF 报告。Cloudflare Pages 只能放静态前端，跑不了 Python/PyTorch——部署时前端放 Pages、后端放下面任意一台服务器，前端用 API 地址连过去。

## 本地运行（先跑通）

在 `D:\AI_Text_Detector` 根目录：

```bash
# 本机 8000 端口被系统保留，本地用 8765
set PORT=8765
set TEXTFLAG_DEVICE=cuda        # 有显卡用 cuda；无显卡删掉此行自动用 CPU
.venv\Scripts\python.exe backend\app.py
# 打开 http://127.0.0.1:8765/
```

接口：

| 接口 | 说明 |
|---|---|
| `POST /api/check` | multipart：`file`（docx/pdf/txt/md，≤20MB）或 `text`；`ai=true/false`、`similarity=true/false` → 返回 `ai.headline_ai_prob`（AI 平均概率）、`ai.ai_sentence_share`（严格阈值命中占比）、`ai.ai_sentence_share_50`（概率≥50%句子占比）、`ai.verdict_label`（综合判定）、`similarity.overall_similarity`（查重率）、`report_url` |
| `GET /api/reports/{id}/pdf` | 下载 Turnitin 式 PDF 报告（双指标卡+明细+逐句高亮正文+相似来源+方法页） |
| `GET /api/health` | 健康检查（设备、模型是否已加载、参考库文档数） |

改前端/API 地址：`frontend/index.html` 里 `window.TEXTFLAG_API_BASE=''` 为同源（后端同域托管 `frontend/dist`）；部署分离时改成后端地址，如 `window.TEXTFLAG_API_BASE='https://你的后端域名'`，重新 `npm --prefix frontend run build` 后把 `frontend/dist` 上传 Pages。后端 CORS 当前放行全部来源，正式上线建议收敛到你的站点域名（改 `backend/app.py` 的 `allow_origins`）。

依赖见根目录 `requirements.txt`（含 PyTorch CUDA 轮子索引）。模型与参考库已在本目录：`models/finetuned/`（AI 检测）、`models/base/granite-embedding-311m-multilingual-r2/`（查重语义编码器）、`similarity/db/`（30,547 篇参考库与四类索引，约 500MB）。

## 部署到服务器（三选一，按推荐顺序）

1. **Oracle Cloud 免费机（长期免费，最适合本项目）**：Ampere ARM 免费机（4 核/24GB）跑 CPU 推理可接受（一篇万字文档约几十秒）；装 Python 3.11+、克隆本项目后 `pip install -r requirements.txt`（ARM 用 CPU 版 torch，删掉 `requirements.txt` 首行 CUDA 索引并把 torch 改为普通版），`TEXTFLAG_DEVICE=cpu PORT=8000 .venv/bin/python backend/app.py`，前面套 Nginx/Caddy 反代 + HTTPS，再把 Pages 前端 `TEXTFLAG_API_BASE` 指到该域名。
2. **本机运行 + Cloudflare Tunnel**：先在本机按上文启动后端，再用 `cloudflared tunnel` 映射出公网域名——免费但电脑必须开着。
3. **任意云 GPU 机**（按小时）：把 `TEXTFLAG_DEVICE=cuda`，速度最快，适合流量大时再升级。

注意事项：上传文件只在内存/服务器临时处理后生成报告存 `outputs/reports/`；查重库是本地 3 万篇公开语料，不是全网库；分数均为概率指标，报告页已注明不可作唯一判定依据。
