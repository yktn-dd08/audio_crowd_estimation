"""ファイル入出力の共通関数（JSON・ハッシュ・CSV）。"""
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path


def write_json(path, obj, mkdir=True, trailing_newline=False, allow_nan=False):
    """日本語をそのまま、indent=2 で JSON を書く。既定では NaN/inf を含むとエラーにする。"""
    path = Path(path)
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=allow_nan)
    path.write_text(text + ('\n' if trailing_newline else ''))


def sha256_file(path, chunk_size=1024 * 1024):
    """ファイルの SHA-256（16進）。大きなファイルも分割して読む。"""
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            h.update(chunk)
    return h.hexdigest()


def write_dataclass_csv(path, records):
    """dataclass のリストを、フィールド名を見出しにした CSV（改行 LF）で書く。"""
    fields = list(asdict(records[0]))
    with Path(path).open('w', encoding='utf-8', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)
