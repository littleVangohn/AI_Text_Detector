# -*- coding: utf-8 -*-
"""向后兼容 shim：文本层实现已统一移到项目根目录的 common/text.py。

保留本模块的全部公开名称，避免 similarity 引擎内部 import 改动；
新增代码应直接从 common.text 导入。
"""
import sys
from pathlib import Path

_root = str(Path(__file__).resolve().parents[2])
if _root not in sys.path:
    sys.path.insert(0, _root)

from common.text import *  # noqa: F401,F403
from common.text import (  # noqa: F401
    ABBR, CJK_RE, HEAD_NUM_RE, INVIS_RE, LAT_RE, QUOTE_RES, REF_RE, W_NS, WS_RE,
    build_sentences, content_length, content_mask, detect_lang,
    extract_paragraphs, is_heading, norm_with_map,
    normalize, quote_spans, split_sentences, tokenize,
)
