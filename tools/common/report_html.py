"""HTML レポートの部品。"""
import base64
import html
from pathlib import Path


def html_table(headers, rows, thead=True):
    """見出しと行のリストから <table> を作る（値はエスケープする）。thead=False なら <thead>/<tbody> を付けない。"""
    head = ''.join(f'<th>{html.escape(str(x))}</th>' for x in headers)
    body = ''.join('<tr>' + ''.join(f'<td>{html.escape(str(x))}</td>' for x in row) + '</tr>' for row in rows)
    if thead:
        return '<table><thead><tr>' + head + '</tr></thead><tbody>' + body + '</tbody></table>'
    return '<table><tr>' + head + '</tr>' + body + '</table>'


def sections_to_html(sections):
    """セクション定義（[{title, blocks:[{type:'p'|'table'|'image', ...}]}]）を HTML 断片のリストにする。

    見出しには id="s<番号>" を付け、画像は base64 で埋め込む。目次や前後の部分は呼び出し側で付ける。
    """
    parts = []
    for i, s in enumerate(sections):
        parts.append(f'<h2 id="s{i}">{html.escape(s["title"])}</h2>')
        for block in s['blocks']:
            if block['type'] == 'p':
                parts.append('<p>' + html.escape(block['text']) + '</p>')
            elif block['type'] == 'table':
                parts.append('<div class="scroll"><table><thead><tr>' + ''.join('<th>' + html.escape(c) + '</th>' for c in block['headers']) + '</tr></thead><tbody>')
                for row in block['rows']:
                    parts.append('<tr>' + ''.join('<td>' + html.escape(str(c)) + '</td>' for c in row) + '</tr>')
                parts.append('</tbody></table></div>')
                if block['caption']:
                    parts.append('<p class="caption">' + html.escape(block['caption']) + '</p>')
            else:
                encoded = base64.b64encode(Path(block['path']).read_bytes()).decode()
                parts.append(f'<img src="data:image/png;base64,{encoded}" alt="{html.escape(block["caption"])}"><p class="caption">{html.escape(block["caption"])}</p>')
    return parts
