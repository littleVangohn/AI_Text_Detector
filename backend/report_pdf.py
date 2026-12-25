# -*- coding: utf-8 -*-
"""Turnitin/TextFlag 式 PDF 报告生成（reportlab）。

结构：扉页双指标汇总卡（AI 圆环 + 查重）→ 文档明细 → 解读说明 →
逐句高亮正文页（AI 疑似句蓝底/相似片段黄底）→ 相似来源页 → 方法与免责页。
"""
import os, html

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_JUSTIFY
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph, Spacer,
                                Table, TableStyle, PageBreak, Flowable)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

from common.text import is_heading
from ai_detector.detector import classify_ai_verdict

PAGE_W, PAGE_H = A4
INK = colors.HexColor('#202b3d')
MUTED = colors.HexColor('#576575')
LIGHT = colors.HexColor('#f5f7f8')
LINE = colors.HexColor('#dbe1e5')
RED = colors.HexColor('#dc4032')
AMBER = colors.HexColor('#f5a623')
GREEN = colors.HexColor('#137859')
CYAN_BG = '#afe6f2'
YELLOW_BG = '#ffe19a'
BOTH_BG = '#ffc98a'

_font_ready = False


def _register_fonts():
    global _font_ready
    if _font_ready:
        return
    cands = [('YaHei', r'C:\Windows\Fonts\msyh.ttc', 0), ('YaHei-Bold', r'C:\Windows\Fonts\msyhbd.ttc', 0)]
    ok = True
    for name, path, sub in cands:
        if os.path.exists(path):
            try:
                pdfmetrics.registerFont(TTFont(name, path, subfontIndex=sub))
            except Exception:
                ok = False
        else:
            ok = False
    if not ok:
        # 无中文字体时回退内置字体（英文正常，中文可能缺字）
        for n in ('YaHei', 'YaHei-Bold'):
            try:
                pdfmetrics.registerFont(TTFont(n, 'Helvetica') if n == 'YaHei' else TTFont(n, 'Helvetica-Bold'))
            except Exception:
                pass
    _font_ready = True


def st(name, **kw):
    base = dict(fontName='YaHei', textColor=INK, leading=16)
    base.update(kw)
    return ParagraphStyle(name, **base)


class Donut(Flowable):
    def __init__(self, frac, color, size=80):
        super().__init__()
        self.frac = max(0.0, min(1.0, frac or 0.0))
        self.color = color
        self.width = size
        self.height = size
        self.size = size

    def draw(self):
        c = self.canv
        s = self.size
        lw = 20
        c.saveState()
        c.setStrokeColor(colors.HexColor('#e6eaef'))
        c.setLineWidth(lw)
        c.circle(s / 2, s / 2, s / 2 - lw / 2, stroke=1, fill=0)
        if self.frac > 0:
            c.setStrokeColor(self.color)
            c.setLineWidth(lw)
            c.setLineCap(1)
            c.arc(lw / 2, lw / 2, s - lw / 2, s - lw / 2, startAng=90, extent=-self.frac * 360)
        c.restoreState()


class NumberedCanvasMixin:
    pass


from reportlab.pdfgen import canvas as _canvas_mod


class NumberedCanvas(_canvas_mod.Canvas):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self._saved = []

    def showPage(self):
        self._saved.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved)
        for state in self._saved:
            self.__dict__.update(state)
            self._draw_footer(total)
            super().showPage()
        super().save()

    def _draw_footer(self, total):
        rid = getattr(self, '_report_id', '')
        self.saveState()
        self.setFont('YaHei', 7.5)
        self.setFillColor(MUTED)
        self.drawString(44, 34, 'textflag.com · Free AI detector')
        self.drawRightString(PAGE_W - 44, 34, f'Page {self._pageNumber} of {total} · {rid}')
        self.restoreState()


def _header_footer(canv, doc, report_id):
    canv.saveState()
    canv.setFont('YaHei-Bold', 10)
    canv.setFillColor(INK)
    canv.drawString(44, PAGE_H - 36, 'TextFlag')
    canv.setFont('YaHei', 7.5)
    canv.setFillColor(MUTED)
    canv.drawCentredString(PAGE_W / 2, PAGE_H - 36, f"Page {canv.getPageNumber()} · Highlighted document")
    canv.setFont('YaHei', 7.5)
    canv.drawRightString(PAGE_W - 44, PAGE_H - 36, report_id)
    canv.setStrokeColor(LINE); canv.setLineWidth(0.7)
    canv.line(44, PAGE_H - 44, PAGE_W - 44, PAGE_H - 44)
    canv.restoreState()


def _first_header(canv, doc, report_id):
    canv.saveState()
    # logo 方块 + TextFlag
    canv.setFillColor(colors.HexColor('#f2542d'))
    canv.roundRect(44, PAGE_H - 64, 22, 22, 5, stroke=0, fill=1)
    canv.setFillColor(colors.white)
    canv.setFont('YaHei-Bold', 11)
    canv.drawCentredString(55, PAGE_H - 57, 'T')
    canv.setFillColor(INK); canv.setFont('YaHei-Bold', 15)
    canv.drawString(72, PAGE_H - 57, 'Text')
    w = canv.stringWidth('Text', 'YaHei-Bold', 15)
    canv.setFillColor(colors.HexColor('#f2542d'))
    canv.drawString(72 + w, PAGE_H - 57, 'Flag')
    canv.setFont('YaHei', 7.5); canv.setFillColor(MUTED)
    canv.drawRightString(PAGE_W - 44, PAGE_H - 48, 'AI DETECTION REPORT')
    canv.setFont('YaHei-Bold', 10); canv.setFillColor(INK)
    canv.drawRightString(PAGE_W - 44, PAGE_H - 62, report_id)
    canv.setStrokeColor(LINE); canv.setLineWidth(0.7)
    canv.line(44, PAGE_H - 74, PAGE_W - 44, PAGE_H - 74)
    canv.restoreState()


def _esc(t):
    return html.escape(t or '', quote=False)


def _pill(text, bg, fg='white'):
    _w = pdfmetrics.stringWidth(text, 'YaHei-Bold', 8) + 20
    t = Table([[Paragraph(f'<font color="{fg}"><b>{_esc(text)}</b></font>',
                          st('pill', fontName='YaHei-Bold', fontSize=8, leading=11, textColor=colors.white))]], colWidths=[_w])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), bg),
        ('ROUNDEDCORNERS', [7, 7, 7, 7]),
        ('LEFTPADDING', (0, 0), (-1, -1), 9), ('RIGHTPADDING', (0, 0), (-1, -1), 9),
        ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    t.hAlign = 'LEFT'
    return t


def _ai_share_ge_50(ai):
    value = ai.get('ai_sentence_share_50')
    if value is not None:
        return float(value or 0.0)
    scores = [s.get('score', 0) or 0 for s in ai.get('sentences', []) if not s.get('heading')]
    return sum(1 for x in scores if x >= 0.5) / len(scores) if scores else 0.0


def _verdict_ai(ai):
    headline = ai.get('headline_ai_prob', 0) or 0
    strict_share = ai.get('ai_sentence_share', 0) or 0
    label = classify_ai_verdict(headline, strict_share, _ai_share_ge_50(ai))
    if label == 'AI':
        return ('LIKELY AI-GENERATED', RED, 'Text reads largely as AI-generated.')
    if label == 'Mixed':
        return ('MIXED SIGNALS', AMBER, 'Some passages read as AI-generated. This is the least reliable range — read the highlighted passages before concluding ...')
    return ('LIKELY HUMAN-WRITTEN', GREEN, 'Little or no AI-like writing detected.')


def _segmented_para_html(para_text, para_global_start, sentences, sim_spans, lang):
    """sentences: [(local_start, local_end, flagged_ai)]；sim_spans: [(global_start, global_end)]。"""
    # 构建分段：事件边界 = 句界 + 相似区间界（全转为段落局部坐标）
    bounds = {0, len(para_text)}
    for a, b, _f in sentences:
        bounds.add(a); bounds.add(b)
    for a, b in sim_spans:
        la, lb = a - para_global_start, b - para_global_start
        if lb <= 0 or la >= len(para_text):
            continue
        bounds.add(max(0, la)); bounds.add(min(len(para_text), lb))
    pts = sorted(bounds)
    parts = []
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if b <= a:
            continue
        seg = para_text[a:b]
        ai_flag = any(f and a >= sa and b <= sb for sa, sb, f in sentences)
        in_sim = any(a >= sa - para_global_start and b <= sb - para_global_start for sa, sb in sim_spans)
        txt = _esc(seg)
        if ai_flag and in_sim:
            parts.append(f'<font backColor="{BOTH_BG}">{txt}</font>')
        elif ai_flag:
            parts.append(f'<font backColor="{CYAN_BG}">{txt}</font>')
        elif in_sim:
            parts.append(f'<font backColor="{YELLOW_BG}">{txt}</font>')
        else:
            parts.append(txt)
    return ''.join(parts)


def generate(out_path, paragraphs, ai_res, sim_res, meta):
    _register_fonts()
    report_id = meta.get('report_id', 'TF-0000-0000-0000')
    name = meta.get('name', 'document')
    created = meta.get('created_at', '')
    file_size = meta.get('file_size') or 0
    pages_in = meta.get('pages') or 0

    S = {
        'title': st('title', fontName='YaHei-Bold', fontSize=22, leading=26),
        'h2': st('h2', fontName='YaHei-Bold', fontSize=15, leading=19, spaceBefore=10, spaceAfter=7),
        'h3': st('h3', fontName='YaHei-Bold', fontSize=12, leading=16, spaceBefore=12, spaceAfter=6),
        'body': st('body', fontSize=11, leading=17, alignment=TA_JUSTIFY, spaceAfter=10),
        'body_small': st('bodys', fontSize=9.5, leading=13, textColor=MUTED, spaceAfter=4),
        'small': st('small', fontSize=8.5, leading=12, textColor=MUTED),
        'detail_v': st('dv', fontName='YaHei-Bold', fontSize=13, leading=16),
        'detail_l': st('dl', fontSize=7.5, leading=10, textColor=MUTED),
        'cell': st('cell', fontSize=9, leading=12),
        'cellb': st('cellb', fontName='YaHei-Bold', fontSize=9, leading=12),
    }

    def first_page(canv, doc):
        canv._report_id = report_id
        _first_header(canv, doc, report_id)

    def later_pages(canv, doc):
        canv._report_id = report_id
        _header_footer(canv, doc, report_id)

    doc = BaseDocTemplate(str(out_path), pagesize=A4, leftMargin=44, rightMargin=44, topMargin=64, bottomMargin=52,
                          title=f'TextFlag Report {report_id}', author='TextFlag')
    first_frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, PAGE_H - 92 - doc.bottomMargin, id='firstf')
    later_frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, PAGE_H - 64 - doc.bottomMargin, id='laterf')
    doc.pageTemplates = []
    doc.addPageTemplates([PageTemplate(id='first', frames=[first_frame], onPage=first_page),
                          PageTemplate(id='later', frames=[later_frame], onPage=later_pages)])

    story = []
    from reportlab.platypus import NextPageTemplate
    story.append(Paragraph('DOCUMENT', st('doclab', fontSize=8, leading=10, textColor=MUTED)))
    story.append(Paragraph(_esc(name), S['title']))
    story.append(Paragraph(f'Checked {created} · Standard mode · Dual detector (AI + similarity)', S['small']))
    story.append(Spacer(1, 10))

    cards = []
    ai = ai_res or {}
    sim = sim_res or {}
    if ai_res:
        pill_txt, pill_color, headline = _verdict_ai(ai)
        h = ai.get('headline_ai_prob', 0) or 0
        share = ai.get('ai_sentence_share', 0) or 0
        ge50_share = _ai_share_ge_50(ai)
        nflag = ai.get('n_flagged_sentences', 0); nsent = ai.get('n_sentences', 0)
        nge50 = ai.get('n_sentences_ge_50')
        if nge50 is None:
            nge50 = int(round(ge50_share * nsent)) if nsent else 0
        prob_color = GREEN if h < 0.2 else (AMBER if h < 0.7 else RED)
        bar = Table([
            [Paragraph('', S['cell']), Paragraph('', S['cell'])]], colWidths=[max(8, 300 * h), max(8, 300 * (1 - h))])
        bar.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, 0), prob_color),
            ('BACKGROUND', (1, 0), (1, 0), GREEN),
            ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ('LEFTPADDING', (0, 0), (-1, -1), 0), ('RIGHTPADDING', (0, 0), (-1, -1), 0),
            ('ROUNDEDCORNERS', [4, 4, 4, 4]),
        ]))
        right = [
            _pill(pill_txt, pill_color),
            Spacer(1, 5),
            Paragraph(f'<b>{_esc(headline)}</b>', st('hl', fontName='YaHei-Bold', fontSize=13.5, leading=18)),
            Spacer(1, 4),
            Paragraph(f'{nflag} of {nsent} sentences flagged (≥{ai.get("thresholds",{}).get("sentence",0.9555):.2f} threshold) · '
                      f'strict share {100*share:.1f}% · sentences ≥50%: {nge50} ({100*ge50_share:.1f}%)', S['small']),
            Spacer(1, 6),
            bar,
            Spacer(1, 4),
            Paragraph(f'<font color="#f5a623">■</font> Mean AI probability {100*h:.0f}% &nbsp;&nbsp; '
                      f'<font color="#137859">■</font> Mean human probability {100*(1-h):.0f}%', S['small']),
        ]
        donut_cell = [Donut(h, prob_color), Spacer(1, 4),
                      Paragraph(f'<b>{100*h:.0f}%</b>', st('pct', fontName='YaHei-Bold', fontSize=26, leading=28, alignment=1)),
                      Paragraph('AI probability', st('pct2', fontSize=9, leading=11, textColor=MUTED, alignment=1))]
        cards.append([donut_cell, right])
    if sim_res:
        ov = sim_res.get('overall_similarity', 0) or 0
        band_cn = {'blue': '0%', 'green': '1–24%', 'yellow': '25–49%', 'orange': '50–74%', 'red': '75–100%'} .get(sim_res.get('band', ''), '')
        tops = sim_res.get('top_sources', [])[:3]
        top_lines = '<br/>'.join(
            f"{i+1}. {_esc(s.get('doc_id',''))} — coverage {100*s.get('coverage',0):.1f}%" for i, s in enumerate(tops)) or 'No close matches in the local reference library.'
        right = [
            _pill(f"SIMILARITY · BAND {band_cn}", GREEN if ov < 0.25 else (AMBER if ov < 0.5 else RED)),
            Spacer(1, 5),
            Paragraph('<b>Text similarity</b>', st('hl2', fontName='YaHei-Bold', fontSize=13.5, leading=18)),
            Spacer(1, 4),
            Paragraph(top_lines, S['small']),
            Spacer(1, 5),
            Paragraph(f"Matched ≈{sim_res.get('matched_chars',0):.0f} / {sim_res.get('n_content_chars',0):,} content characters", S['small']),
        ]
        donut_cell = [Donut(ov, GREEN), Spacer(1, 4),
                      Paragraph(f'<b>{100*ov:.0f}%</b>', st('pct3', fontName='YaHei-Bold', fontSize=26, leading=28, alignment=1)),
                      Paragraph('similarity', st('pct4', fontSize=9, leading=11, textColor=MUTED, alignment=1))]
        cards.append([donut_cell, right])

    for card in cards:
        t = Table([card], colWidths=[185, doc.width - 185])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), LIGHT),
            ('BOX', (0, 0), (-1, -1), 0.7, LINE),
            ('ROUNDEDCORNERS', [10, 10, 10, 10]),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LEFTPADDING', (0, 0), (-1, -1), 10), ('RIGHTPADDING', (0, 0), (-1, -1), 10),
            ('TOPPADDING', (0, 0), (-1, -1), 8), ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ]))
        story.append(t)
        story.append(Spacer(1, 7))

    # details grid
    L = ai_res.get('length', {}) if ai_res else {}
    words = L.get('value', 0)
    chars = sum(len(p) for p in paragraphs)
    sent_hi = 0
    if ai_res:
        sent_hi = sum(1 for s in ai_res.get('sentences', []) if not s.get('heading') and (s.get('score') or 0) >= 0.5)
    details = [
        ('WORDS / 字数', f"{words:,}"), ('CHARACTERS', f"{chars:,}"),
        ('PAGES', f"{pages_in}" if pages_in else '—'), ('FILE SIZE', f"{file_size/1024:.1f} KB" if file_size else '—'),
        ('SENTENCES ANALYSED', f"{ai_res.get('n_sentences','—')}" if ai_res else '—'),
        ('SENTENCES HIGHLIGHTED (≥50%)', f"{sent_hi}" if ai_res else '—'),
        ('DETECTION MODE', 'Standard'),
        ('SIMILARITY BAND', sim_res.get('band', '—').upper() if sim_res else '—'),
    ]
    grid = []
    for i in range(0, 8, 4):
        grid.append([Paragraph(details[j][0], S['detail_l']) for j in range(i, i + 4)])
        grid.append([Paragraph(details[j][1], S['detail_v']) for j in range(i, i + 4)])
    story.append(Paragraph('Document details', S['h2']))
    gt = Table(grid, colWidths=[doc.width / 4] * 4)
    gt.setStyle(TableStyle([
        ('LINEBELOW', (0, 1), (-1, 1), 0.7, LINE), ('LINEBELOW', (0, 3), (-1, 3), 0.7, LINE),
        ('TOPPADDING', (0, 0), (-1, -1), 3), ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
    ]))
    story.append(gt)

    story.append(NextPageTemplate('later'))
    story.append(Paragraph('How to read this report', S['h2']))
    story.append(Paragraph(
        f'<font backColor="{CYAN_BG}">Highlighted text</font> marks sentences scoring ≥50% as AI-like. '
        f'<font backColor="{YELLOW_BG}">Matched text</font> overlaps a reference-library source. '
        'Text without a highlight was not flagged.', S['body_small']))
    bullets = [
        'The AI percentage is the token-weighted share attributed to AI writing; the AI sentence share counts sentences above the calibrated threshold (≤1% FPR on validation).',
        'Similarity is weighted matched content characters divided by total content characters (quotes and reference lists excluded by default), in the spirit of Turnitin similarity reports.',
        'Highlights mark passages worth a closer look. They are not proof of misconduct: consider drafts, sources and a conversation with the writer before drawing conclusions.',
    ]
    for btxt in bullets:
        story.append(Paragraph(f'<font color="#f2542d">●</font>&nbsp;&nbsp;{_esc(btxt)}', S['body_small']))
    warn = Table([[Paragraph('<b>AI detection is probabilistic</b><br/>'
                             'No AI detector is 100% accurate. Use this report to guide a review, never as the sole basis for a decision about someone\'s work. '
                             'Similarity likewise indicates overlap, which may come from proper quotation or common phrasing.', S['body_small'])]], colWidths=[doc.width])
    warn.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#fdf0ec')),
        ('BOX', (0, 0), (-1, -1), 0.7, colors.HexColor('#f3c6b8')),
        ('ROUNDEDCORNERS', [8, 8, 8, 8]),
        ('LEFTPADDING', (0, 0), (-1, -1), 12), ('RIGHTPADDING', (0, 0), (-1, -1), 12),
        ('TOPPADDING', (0, 0), (-1, -1), 10), ('BOTTOMPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(Spacer(1, 10))
    story.append(warn)

    # ---- highlighted document ----
    story.append(PageBreak())
    story.append(Paragraph('Highlighted document', st('hd', fontName='YaHei-Bold', fontSize=13, leading=16, spaceAfter=4)))
    story.append(Paragraph(f'<font backColor="{CYAN_BG}">Possible AI sentence (≥50%)</font> &nbsp; '
                           f'<font backColor="{YELLOW_BG}">Matched text</font> &nbsp; '
                           f'<font backColor="{BOTH_BG}">Both</font>', S['small']))
    story.append(Spacer(1, 8))

    full_all = '\n\n'.join(paragraphs)
    para_offsets = []
    pos = 0
    for ptxt in paragraphs:
        para_offsets.append(pos)
        pos += len(ptxt) + 2
    sim_spans = []
    if sim_res:
        for hl in sim_res.get('highlights', []) or []:
            sim_spans.append((int(hl['start']), int(hl['end'])))
    ai_sents = (ai_res or {}).get('sentences', [])
    ai_paras = (ai_res or {}).get('paragraphs', [])
    # map pidx -> sentences (local ranges)
    by_pidx = {}
    for s in ai_sents:
        by_pidx.setdefault(s['pidx'], []).append(s)
    if ai_paras:
        scored_indices = [p['index'] - 1 for p in ai_paras if p.get('score') is not None]
        ref_start = min(scored_indices + [len(paragraphs)]) if scored_indices else len(paragraphs)
    else:
        ref_start = len(paragraphs)
    for pi, ptxt in enumerate(paragraphs):
        if pi >= ref_start:
            continue
        if is_heading(ptxt):
            story.append(Paragraph(_esc(ptxt), st(f'h{pi}', fontName='YaHei-Bold', fontSize=12.5, leading=16, spaceBefore=14, spaceAfter=6)))
            continue
        plist = by_pidx.get(pi, [])
        local_sents = []
        cursor = 0
        for s in plist:
            k = ptxt.find(s['text'], cursor)
            if k < 0:
                k = cursor
            cursor = k + len(s['text'])
            local_sents.append((k, k + len(s['text']), (s.get('score') or 0) >= 0.5))
        if not local_sents:
            local_sents = [(0, len(ptxt), False)]
        rendered = _segmented_para_html(ptxt, para_offsets[pi], local_sents, sim_spans, (ai_res or {}).get('lang', 'en'))
        # join sentences: segmented html already covers full text incl. separators
        story.append(Paragraph(rendered, S['body']))
    # references (unscored tail)
    if ref_start < len(paragraphs):
        story.append(Paragraph(_esc(paragraphs[ref_start]), S['h3']))
        for ptxt in paragraphs[ref_start + 1:]:
            story.append(Paragraph(_esc(ptxt), st(f'ref{para_offsets[ref_start]}', fontSize=9.5, leading=14, textColor=MUTED, spaceAfter=6)))

    # ---- similarity sources ----
    if sim_res and sim_res.get('top_sources'):
        story.append(PageBreak())
        story.append(Paragraph('Similarity sources', S['h2']))
        rows = [[Paragraph('<b>#</b>', S['cellb']), Paragraph('<b>Source</b>', S['cellb']),
                 Paragraph('<b>Library</b>', S['cellb']), Paragraph('<b>Coverage</b>', S['cellb']),
                 Paragraph('<b>Fragments</b>', S['cellb'])]]
        for i, s in enumerate(sim_res['top_sources'][:10]):
            rows.append([Paragraph(str(i + 1), S['cell']), Paragraph(_esc(s.get('doc_id', '')), S['cell']),
                         Paragraph(_esc(s.get('source', '')), S['cell']),
                         Paragraph(f"{100*s.get('coverage', 0):.1f}%", S['cellb']),
                         Paragraph(str(s.get('n_spans', 0)), S['cell'])])
        t = Table(rows, colWidths=[28, 210, 150, 80, doc.width - 28 - 210 - 150 - 80])
        t.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), LIGHT),
            ('LINEBELOW', (0, 0), (-1, -2), 0.5, LINE),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ]))
        story.append(t)
        for i, s in enumerate(sim_res['top_sources'][:3]):
            story.append(Paragraph(f"Source {i+1}: {_esc(s.get('doc_id',''))} ({_esc(s.get('source',''))}) — coverage {100*s.get('coverage',0):.1f}%", S['h3']))
            for sp in s.get('spans', [])[:5]:
                typ = 'verbatim' if sp.get('type') == 'literal' else 'paraphrase'
                txt = _esc((sp.get('text') or '')[:300])
                story.append(Paragraph(f'<font backColor="{YELLOW_BG}">{txt}</font> '
                                       f"<font color=\"#576575\">[{typ} · {100*(sp.get('similarity') or 0):.0f}%]</font>", S['body_small']))

    # ---- methods ----
    story.append(PageBreak())
    story.append(Paragraph('Methods and limitations', S['h2']))
    methods = [
        '<b>AI detection.</b> Sliding windows (≤8 sentences, ≤256 tokens, stride 1) scored by a fine-tuned multilingual encoder (Granite-Embedding-311M-Multilingual-R2, mixed Chinese/English training, 5 epochs, best epoch selected on a grouped validation split: AUROC 0.9867). Window scores are token-weighted into sentence scores; the document AI share counts sentences above the calibrated threshold (validation FPR ≤1%, T=1.0874 temperature scaling). AI sentence share &gt;20% applies the Turnitin-style document rule.',
        '<b>Similarity.</b> Two-stage hybrid: Winnowing fingerprints + MinHash-LSH + character TF-IDF + semantic vectors (Granite-R2) retrieve candidates from a local 30,547-document library; sentence-level alignment then distinguishes verbatim overlap from paraphrase and weights matched content characters. Quotes and reference lists are excluded by default.',
        '<b>Limitations.</b> Both scores are probabilistic. Human-edited AI text, translation, mixed authorship, formulaic or non-native writing can be misclassified; similarity can arise from correct quotation or common phrasing and only covers the local library (not the full web). Treat highlights as leads for human review, not as proof.',
    ]
    for mtxt in methods:
        story.append(Paragraph(mtxt, S['body']))
    story.append(Paragraph(f'Report ID {report_id} · Generated {created} · TextFlag dual detector', S['small']))

    doc.build(story, canvasmaker=lambda *a, **kw: NumberedCanvas(*a, **kw))
