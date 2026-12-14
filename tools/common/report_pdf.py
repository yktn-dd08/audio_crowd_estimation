"""セクション定義 JSON（report_html.sections_to_html と同じ形）を、日本語フォント入りの PDF（A4 横）にする。reportlab が必要。"""
import html
import json
import re
from pathlib import Path

PAGE_MARGIN = 35
FONT = 'ReportJP'
FONT_CANDIDATES = ('/System/Library/Fonts/Supplemental/Arial Unicode.ttf', '/Library/Fonts/Arial Unicode.ttf')


def safe(text):
    """reportlab の Paragraph 用にエスケープし、URL をリンクにする。"""
    value = html.escape(str(text))
    return re.sub(r'https?://[^\s<]+', lambda m: f'<link href="{m.group(0)}" color="#155e9b">{m.group(0)}</link>', value)


def render_sections_pdf(sections_path, output, header_left='', header_right='', footer_note='', title='', author='',
                        image_max_height=lambda path: 410):
    """セクション定義 JSON を PDF にする。

    header_left / header_right / footer_note は各ページの上下に描く文字、title / author は PDF の文書情報。
    image_max_height(path) は画像ごとの最大の高さ（pt）。見出しは PDF のしおりにも入る。
    """
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_RIGHT
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    page = landscape(A4)
    margin = PAGE_MARGIN
    width = page[0] - 2 * margin

    class ReportDocument(SimpleDocTemplate):
        def afterFlowable(self, flowable):
            if hasattr(flowable, 'report_anchor'):
                self.canv.bookmarkPage(flowable.report_anchor)
                self.canv.addOutlineEntry(flowable.getPlainText(), flowable.report_anchor, 0, False)

    def decoration(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor('#526173')); canvas.setFont(FONT, 8)
        canvas.drawString(margin, page[1] - 21, header_left)
        canvas.drawRightString(page[0] - margin, page[1] - 21, header_right)
        canvas.setStrokeColor(colors.HexColor('#cbd5e1')); canvas.line(margin, page[1] - 27, page[0] - margin, page[1] - 27)
        canvas.setFont(FONT, 8); canvas.drawString(margin, 18, footer_note)
        canvas.drawRightString(page[0] - margin, 18, str(doc.page))
        canvas.restoreState()

    fontpath = next((Path(p) for p in FONT_CANDIDATES if Path(p).exists()), None)
    if fontpath is None:
        raise FileNotFoundError('Japanese TrueType font is required')
    pdfmetrics.registerFont(TTFont(FONT, str(fontpath)))
    pdfmetrics.registerFontFamily(FONT, normal=FONT, bold=FONT, italic=FONT, boldItalic=FONT)
    body = ParagraphStyle('ReportBody', fontName=FONT, fontSize=9.4, leading=15, spaceAfter=8, textColor=colors.HexColor('#172033'), wordWrap='CJK', splitLongWords=True)
    heading = ParagraphStyle('ReportHeading', parent=body, fontSize=16, leading=22, spaceAfter=13, textColor=colors.HexColor('#123b5d'), keepWithNext=True)
    caption = ParagraphStyle('ReportCaption', parent=body, fontSize=8, leading=12, textColor=colors.HexColor('#526173'), spaceBefore=3, spaceAfter=9)
    cell = ParagraphStyle('ReportCell', parent=body, fontSize=7.8, leading=10, spaceAfter=0)
    numeric = ParagraphStyle('ReportNumeric', parent=cell, alignment=TA_RIGHT)
    header = ParagraphStyle('ReportTableHeader', parent=cell, textColor=colors.white)
    sections = json.loads(Path(sections_path).read_text())
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    doc = ReportDocument(str(output), pagesize=page, leftMargin=margin, rightMargin=margin, topMargin=41, bottomMargin=33,
                         title=title, author=author, pageCompression=1)
    story = []
    for index, section in enumerate(sections):
        if index:
            story.append(PageBreak())
        h = Paragraph(safe(section['title']), heading); h.report_anchor = f'section_{index}'; story.append(h)
        for block in section['blocks']:
            if block['type'] == 'p':
                story.append(Paragraph(safe(block['text']), body))
            elif block['type'] == 'table':
                heads = block['headers']; rows = block['rows']

                def units(s):
                    return sum(2 if ord(c) > 127 else 1 for c in str(s))
                weights = []
                for j, head in enumerate(heads):
                    sample = max([units(r[j]) for r in rows] + [6])
                    weights.append(max(6, min(35, max(min(units(head), 16), sample))) ** .65)
                widths = [width * w / sum(weights) for w in weights]
                data = [[Paragraph(safe(x), header) for x in heads]]
                for row in rows:
                    data.append([Paragraph(safe(x), numeric if re.fullmatch(r'-?\d+(\.\d+)?', str(x)) else cell) for x in row])
                table = Table(data, colWidths=widths, repeatRows=1, hAlign='LEFT')
                table.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#123b5d')),
                    ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f1f5f9')]),
                    ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                    ('LINEBELOW', (0, 0), (-1, 0), .5, colors.HexColor('#123b5d')),
                    ('LINEBELOW', (0, 1), (-1, -1), .25, colors.HexColor('#d8e0e8')),
                    ('LEFTPADDING', (0, 0), (-1, -1), 6), ('RIGHTPADDING', (0, 0), (-1, -1), 6),
                    ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 4)]))
                story.append(table); story.append(Spacer(1, 5))
                if block.get('caption'):
                    story.append(Paragraph(safe(block['caption']), caption))
            else:
                path = Path(block['path'])
                with PILImage.open(path) as image:
                    iw, ih = image.size
                factor = min(width / iw, image_max_height(path) / ih)
                story.append(Image(str(path), width=iw * factor, height=ih * factor, hAlign='CENTER'))
                if block.get('caption'):
                    story.append(Paragraph(safe(block['caption']), caption))
    doc.build(story, onFirstPage=decoration, onLaterPages=decoration)
    print(output)
