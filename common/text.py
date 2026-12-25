# -*- coding: utf-8 -*-
"""文本预处理：文件读取、分句、规范化、引文/参考文献屏蔽、中英混合分词。"""
import re, unicodedata, zipfile, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np

W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LAT_RE = re.compile(r"[A-Za-z]+")
INVIS_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff\u115f\u1160\u00ad]")
WS_RE = re.compile(r"\s+")
QUOTE_RES = [
    re.compile(r"“[^”]{2,}”"),
    re.compile(r"‘[^’]{2,}’"),
    re.compile(r'"[^"]{2,}"'),
]
REF_RE = re.compile(r"^(references?|bibliography|works\s+cited|reference\s+list|参考文献|引用文献)\s*[:：]?$", re.I)
HEAD_NUM_RE = re.compile(r"^\d+(\.\d+)*[\.\)、]?\s+\S")
ABBR = {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "al", "fig", "no", "pp", "p",
        "vol", "ed", "eds", "cf", "approx", "dept", "univ", "inc", "ltd", "co", "corp", "jan", "feb",
        "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "e.g", "i.e", "u.s", "u.k", "eg", "ie"}


# ------------------------------------------------------------------ 读取
def extract_paragraphs_from_bytes(data, filename=""):
    """从上传字节提取段落：.docx 用 zip/XML，.pdf 用 pypdf，其余按 UTF-8 文本处理。"""
    import io
    name = (filename or "").lower()
    if name.endswith(".docx"):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            xml = z.read("word/document.xml")
        root = ET.fromstring(xml)
        paras = []
        for para in root.iter(W_NS + "p"):
            s = "".join(t.text or "" for t in para.iter(W_NS + "t")).strip()
            if s:
                paras.append(s)
        return paras
    if name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise ValueError("PDF 已加密，无法读取")
            pages = []
            for pg in reader.pages:
                pages.append(pg.extract_text() or "")
        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"PDF 读取失败（可能为扫描件或已损坏）：{e}") from e
        text = "\n\n".join(pages)
        return [x.strip() for x in re.split(r"\n\s*\n", text) if x.strip()]
    text = data.decode("utf-8", errors="replace") if isinstance(data, (bytes, bytearray)) else str(data)
    return [x.strip() for x in re.split(r"\n\s*\n", text) if x.strip()]


def extract_paragraphs(path):
    p = Path(path)
    return extract_paragraphs_from_bytes(p.read_bytes(), p.name)


# ------------------------------------------------------------------ 基本处理
def normalize(text):
    t = unicodedata.normalize("NFKC", text or "")
    t = INVIS_RE.sub("", t)
    t = t.lower()
    t = WS_RE.sub(" ", t)
    return t.strip()


def detect_lang(text):
    cjk = len(CJK_RE.findall(text)); lat = len(LAT_RE.findall(text))
    if cjk == 0:
        return "en"
    if lat == 0:
        return "zh"
    return "zh" if cjk / (cjk + lat) > 0.35 else "en"


def is_heading(par):
    s = par.strip()
    if not s or len(s) > 90 or s[-1] in ".。!！?？;；,，":
        return False
    if HEAD_NUM_RE.match(s):
        return True
    words = LAT_RE.findall(s)
    return 0 < len(words) <= 9 and len(CJK_RE.findall(s)) <= 15 and not re.search(r"[,，;；]", s)


def _split_long_segment(seg, max_len=380):
    """把没有句末标点的超长片段在逗号/分号/冒号处切开，便于逐句匹配与向量编码。"""
    if len(seg) <= max_len:
        return [seg]
    parts, start = [], 0
    for i, ch in enumerate(seg):
        if ch in ",，;；:：、" and i - start + 1 >= 120:
            parts.append(seg[start:i + 1].strip())
            start = i + 1
    if start < len(seg):
        parts.append(seg[start:].strip())
    out = []
    for p in parts:
        if len(p) > max_len * 2:
            for k in range(0, len(p), max_len):
                out.append(p[k:k + max_len].strip())
        elif p:
            out.append(p)
    return [x for x in out if x]


def split_sentences(text):
    text = text.strip()
    if not text:
        return []
    if is_heading(text):
        return [text]
    parts, start, i, n = [], 0, 0, len(text)
    while i < n:
        ch = text[i]
        if ch in "。！？":
            j = i + 1
            while j < n and text[j] in "。！？”’」』）)]":
                j += 1
            seg = text[start:j].strip()
            if seg:
                parts.append(seg)
            start = j; i = j; continue
        if ch in ".!?":
            j = i + 1
            while j < n and text[j] in ".!?\"”’')]":
                j += 1
            k = j
            while k < n and text[k] in " \t\n\u3000":
                k += 1
            if k >= n:
                seg = text[start:n].strip()
                if seg:
                    parts.append(seg)
                start = n; i = n; break
            nxt = text[k]
            is_abbr = False
            if ch == ".":
                m = re.search(r"([A-Za-z][A-Za-z.]*)\.$", text[start:j].rstrip("\"”’')]"))
                if m:
                    w = m.group(1).lower().rstrip(".")
                    if w in ABBR or (len(w) == 1 and w.isalpha()):
                        is_abbr = True
            if not is_abbr and ("\u4e00" <= nxt <= "\u9fff" or nxt.isupper() or nxt.isdigit() or nxt in "\"“'‘(["):
                seg = text[start:j].strip()
                if seg:
                    parts.append(seg)
                start = k; i = k; continue
        i += 1
    if start < n:
        seg = text[start:].strip()
        if seg:
            parts.append(seg)
    out = []
    for seg in parts:
        out.extend(_split_long_segment(seg))
    return out


def tokenize(text):
    """统一词元：英文/数字按词，中文按单字。"""
    return re.findall(r"[a-z0-9]+|[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", normalize(text))




def content_length(text):
    """用于覆盖率计算的有效字符数（去掉空白和标点）。"""
    return len(re.findall(r"[a-z0-9\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", normalize(text)))


# ------------------------------------------------------------------ 分句 + 屏蔽
def build_sentences(paragraphs, exclude_references=True):
    """返回 [{text, pidx, start, end, heading}]，start/end 为在全文(段落用 \n\n 连接)中的字符偏移。"""
    cut = len(paragraphs)
    if exclude_references:
        for i, par in enumerate(paragraphs):
            if REF_RE.match(par.strip()):
                cut = i; break
    full = "\n\n".join(paragraphs)
    sents = []
    pos = 0
    for pi, par in enumerate(paragraphs):
        p_start = full.find(par, pos)
        if p_start < 0:
            p_start = pos
        pos = p_start + len(par)
        heading = is_heading(par)
        cursor = 0
        for st in split_sentences(par):
            k = par.find(st, cursor)
            if k < 0:
                k = cursor
            cursor = k + len(st)
            sents.append({"text": st, "pidx": pi, "start": p_start + k, "end": p_start + k + len(st), "heading": heading})
    refs = [{"text": p, "pidx": i} for i, p in enumerate(paragraphs) if i >= cut]
    return full, sents, refs, cut




def norm_with_map(text):
    """返回 (规范化字符串, 每个规范化字符对应的原文下标)。保留空格与字母数字/汉字/撇号连字符。"""
    out, pos = [], []
    prev_space = False
    for i, ch in enumerate(text):
        if INVIS_RE.match(ch):
            continue
        c = unicodedata.normalize("NFKC", ch).lower()
        for cc in c:
            if cc.isspace():
                if not prev_space:
                    out.append(" "); pos.append(i); prev_space = True
            elif cc.isalnum() or "\u3400" <= cc <= "\u9fff" or cc in "'-":
                out.append(cc); pos.append(i); prev_space = False
    return "".join(out), pos


def quote_spans(full):
    spans = []
    for rx in QUOTE_RES:
        for m in rx.finditer(full):
            spans.append((m.start(), m.end()))
    return spans


def content_mask(full, refs_start=None, exclude_quotes=True):
    """布尔数组：True 表示该字符是计入分母的有效内容（字母/数字/汉字，不在引文/参考文献中）。"""
    n = len(full)
    mask = np.zeros(n, dtype=bool) if False else bytearray(n)
    for i, ch in enumerate(full):
        if ch.isalnum() or "\u3400" <= ch <= "\u9fff":
            mask[i] = 1
    if refs_start is not None and refs_start < n:
        for i in range(refs_start, n):
            mask[i] = 0
    if exclude_quotes:
        for a, b in quote_spans(full):
            for i in range(a, min(b, n)):
                mask[i] = 0
    return np.frombuffer(bytes(mask), dtype=np.uint8).astype(bool)
