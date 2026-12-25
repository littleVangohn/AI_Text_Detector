# -*- coding: utf-8 -*-
"""TextFlag 后端：AI 写作检测 + 本地查重（FastAPI）。

接口：
  POST /api/check            multipart: file(.docx/.pdf/.txt/.md) 或 text；ai/similarity 开关 → 核心指标 JSON + report_url
  GET  /api/health           健康检查（模型是否已加载、设备、参考库规模）
  GET  /api/reports/{id}/pdf 下载生成的 PDF 报告
同源托管 frontend/dist（本地一体化预览）；部署到 Cloudflare Pages 时前端用同域或 VITE_API_BASE 指向本服务。

环境变量：TEXTFLAG_DEVICE=cuda|cpu（默认自动）、PORT（默认 8000）、TEXTFLAG_HOST（默认 127.0.0.1）
"""
import os
import re
import sys
import json
import uuid
import threading
import time
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
ROOT = BACKEND_DIR.parent
for _p in (str(ROOT), str(ROOT / 'similarity')):
    if _p not in sys.path:
        sys.path.insert(0, _p)
for _k, _v in {'HF_HOME': str(ROOT / 'cache' / 'hf'), 'HF_HUB_CACHE': str(ROOT / 'cache' / 'hf' / 'hub'),
               'TORCH_HOME': str(ROOT / 'cache' / 'torch'), 'TMP': str(ROOT / 'cache' / 'tmp'),
               'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUTF8': '1'}.items():
    os.environ.setdefault(_k, _v)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from common.text import extract_paragraphs_from_bytes
from backend import report_pdf

app = FastAPI(title='TextFlag Dual Detector', version='1.0.0')
app.add_middleware(
    CORSMiddleware,
    allow_origins=['*'],  # 本地开发默认放行；生产部署请收敛为站点域名
    allow_methods=['GET', 'POST'],
    allow_headers=['*'],
)

REPORTS_DIR = ROOT / 'outputs' / 'reports'
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 20 * 1024 * 1024
DEVICE = os.environ.get('TEXTFLAG_DEVICE') or None  # None=自动(cuda 优先)

_lock = threading.Lock()
_ai = None
_checker = None
_load_error = None


def _device():
    if DEVICE:
        return DEVICE
    try:
        import torch
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def get_ai():
    global _ai, _load_error
    if _ai is None:
        try:
            from ai_detector.detector import Evaluator
            _ai = Evaluator(str(ROOT / 'models' / 'finetuned'), calibration='auto', device=_device())
        except Exception as e:
            _load_error = f'AI 模型加载失败：{e!r}'
            raise
    return _ai


def get_checker():
    global _checker, _load_error
    if _checker is None:
        try:
            from plagcheck.engine import HybridChecker
            _checker = HybridChecker(use_dense=True, device=_device())
        except Exception as e:
            _load_error = f'查重引擎加载失败：{e!r}'
            raise
    return _checker


def _pdf_pages(data):
    try:
        from pypdf import PdfReader
        import io
        return len(PdfReader(io.BytesIO(data)).pages)
    except Exception:
        return 0


def _new_report_id():
    h = uuid.uuid4().hex.upper()
    return f'TF-{h[0:4]}-{h[4:8]}-{h[8:12]}'


def _run_check(paragraphs, name, do_ai, do_sim, file_size=0, pages=0):
    ai_res = sim_res = None
    with _lock:
        if do_ai:
            ai_res = get_ai().score_document(paragraphs, include_references=False)
            if ai_res.get('error'):
                raise ValueError('未读取到可检测的正文（标题之外内容不足）')
        if do_sim:
            sim_res = get_checker().check(paragraphs, exclude_quotes=True, exclude_references=True)
            if sim_res.get('error'):
                raise ValueError('未读取到可查重的正文内容')
    # 报告生成（CPU 密集）放在锁外，避免阻塞其他检测请求
    report_id = _new_report_id()
    created = time.strftime('%Y-%m-%d %H:%M')
    meta = {'report_id': report_id, 'name': name, 'created_at': created,
            'file_size': file_size, 'pages': pages}
    pdf_path = REPORTS_DIR / f'{report_id}.pdf'
    report_pdf.generate(str(pdf_path), paragraphs, ai_res if do_ai else None,
                        sim_res if do_sim else None, meta)
    stored = {'report_id': report_id, 'name': name, 'created_at': created, 'ai': ai_res, 'similarity': sim_res}
    (REPORTS_DIR / f'{report_id}.json').write_text(json.dumps(stored, ensure_ascii=False), encoding='utf-8')

    out = {'report_id': report_id, 'name': name, 'created_at': created,
           'report_url': f'/api/reports/{report_id}/pdf'}
    if do_ai and ai_res:
        out['ai'] = {
            'headline_ai_prob': ai_res.get('headline_ai_prob'),
            'ai_sentence_share': ai_res.get('ai_sentence_share'),
            'ai_sentence_share_50': ai_res.get('ai_sentence_share_50'),
            'n_flagged_sentences': ai_res.get('n_flagged_sentences'),
            'n_sentences_ge_50': ai_res.get('n_sentences_ge_50'),
            'ai_token_share_strict': ai_res.get('ai_token_share_strict'),
            'ai_token_share_50': ai_res.get('ai_token_share_50'),
            'median_sentence_prob': ai_res.get('median_sentence_prob'),
            'n_sentences': ai_res.get('n_sentences'),
            'verdict_label': ai_res.get('verdict_label'),
            'verdict_reason': ai_res.get('verdict_reason'),
            'turnitin_style_flagged': ai_res.get('turnitin_style_flagged'),
            'reliable': ai_res.get('reliable'),
            'lang': ai_res.get('lang'),
            'length': ai_res.get('length'),
            'paragraphs': [{k: p.get(k) for k in ('index', 'heading', 'score', 'flagged_share', 'share_ge_50', 'n_sentences', 'label')}
                           for p in ai_res.get('paragraphs', [])],
        }
    if do_sim and sim_res:
        out['similarity'] = {
            'overall_similarity': sim_res.get('overall_similarity'),
            'band': sim_res.get('band'),
            'matched_chars': sim_res.get('matched_chars'),
            'n_content_chars': sim_res.get('n_content_chars'),
            'top_sources': [{'doc_id': s.get('doc_id'), 'source': s.get('source'),
                             'coverage': s.get('coverage'), 'n_spans': s.get('n_spans')}
                            for s in sim_res.get('top_sources', [])],
        }
    return out


@app.get('/api/health')
def health():
    return {
        'status': 'ok',
        'device': _device(),
        'ai_loaded': _ai is not None,
        'similarity_loaded': _checker is not None,
        'similarity_docs': int(_checker.idx.n_docs) if _checker is not None else None,
        'load_error': _load_error,
    }


@app.post('/api/check')
async def api_check(file: UploadFile | None = File(None, description='文档文件 .docx/.pdf/.txt/.md'),
                    text: str | None = Form(None, description='直接传入的文本（与 file 二选一）'),
                    ai: bool = Form(True, alias='ai'),
                    similarity: bool = Form(True, alias='similarity')):
    if not ai and not similarity:
        raise HTTPException(400, detail='请至少选择一个检测项目（AI 或查重）')
    name = '粘贴文本.txt'
    file_size = 0
    pages = 0
    try:
        if file is not None and (file.filename or ''):
            name = Path(file.filename).name
            if not re.search(r'\.(docx|pdf|txt|md)$', name, re.I):
                raise HTTPException(400, detail='仅支持 DOCX、PDF、TXT、MD 文件')
            data = await file.read()
            if len(data) == 0:
                raise HTTPException(400, detail='文件为空')
            if len(data) > MAX_BYTES:
                raise HTTPException(400, detail='文件超过 20 MB 上限')
            file_size = len(data)
            if name.lower().endswith('.pdf'):
                pages = await run_in_threadpool(_pdf_pages, data)
            paragraphs = await run_in_threadpool(extract_paragraphs_from_bytes, data, name)
        elif text and text.strip():
            paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
            file_size = len(text.encode('utf-8'))
        else:
            raise HTTPException(400, detail='请上传文件或粘贴文本')
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, detail=str(e))
    if not paragraphs:
        raise HTTPException(400, detail='未读取到正文（扫描件 PDF 需先做文字识别）')
    try:
        result = await run_in_threadpool(_run_check, paragraphs, name, ai, similarity, file_size, pages)
    except ValueError as e:
        raise HTTPException(400, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, detail=f'检测失败：{e!r}')
    return JSONResponse(result)


@app.get('/api/reports/{report_id}/pdf')
def download_report(report_id: str):
    if not re.fullmatch(r'TF-[0-9A-F]{4}-[0-9A-F]{4}-[0-9A-F]{4}', report_id or ''):
        raise HTTPException(404, detail='报告不存在')
    p = REPORTS_DIR / f'{report_id}.pdf'
    if not p.exists():
        raise HTTPException(404, detail='报告不存在')
    return FileResponse(str(p), media_type='application/pdf', filename=f'TextFlag_{report_id}.pdf')


# 同源托管前端（dist 构建产物）；API 路由优先于静态挂载
_dist = ROOT / 'frontend' / 'dist'
if _dist.exists():
    app.mount('/', StaticFiles(directory=str(_dist), html=True), name='frontend')


if __name__ == '__main__':
    import uvicorn
    host = os.environ.get('TEXTFLAG_HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', '8000'))
    uvicorn.run(app, host=host, port=port)
