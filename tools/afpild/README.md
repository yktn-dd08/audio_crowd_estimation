# tools/afpild

AFPILD データセット（マイクアレイ + LiDAR による足音データ）の準備と、足音シミュレーションと実録音の比較評価を行うプログラムです。
以前は `analysis/afpild_*.py` と `tools/*afpild*.py` に分かれていました（2026-12-15 に移動）。

| ファイル | 内容 |
| --- | --- |
| `prepare/prepare_afpild.py` | AFPILD_v1.zip から音声・足音注釈・軌跡を取り出し、最初の足音を t=0 にそろえる |
| `prepare/interpolate_trajectories.py` | 軌跡を PCHIP 補間で 1 秒間隔にする |
| `prepare/convert_to_crowd_csv.py` | 1 秒間隔の軌跡を、リポジトリの crowd CSV（`id,start_time,geom`）に変換 |
| `simulate.py` | 足音タグの付与と音響シミュレーション |
| `evaluate.py` | 足音イベントの再現性と、実録音との音響特徴の比較 |
| `supplement.py` / `audio_bands.py` | ランダム化ベースライン、帯域別の比較、ブートストラップ |
| `multiband.py` | 多帯域スペクトルサブトラクション（雑音除去）の AFPILD 用の設定。実装は `tools/common/denoise.py` |
| `denoise_evaluate.py` / `denoise_validate.py` / `denoise_report.py` | 雑音除去を適用した評価、その検証とレポート |
| `report.py` | 評価レポート（HTML）の作成 |
| `archive/` | 一度きりの診断（再実行用ではない） |

## データ準備

```bash
python -m tools.afpild.prepare.prepare_afpild <AFPILD_v1.zip> <出力フォルダ>
```
```bash
python -m tools.afpild.prepare.interpolate_trajectories <入力フォルダ> <出力フォルダ>
```
```bash
python -m tools.afpild.prepare.convert_to_crowd_csv <入力フォルダ> <出力フォルダ>
```

それぞれ `--overwrite` で既存の出力を置き換えます。変換結果は `data/gis/afpild/crowd/org/` に置いて使います。

## シミュレーションと実録音の比較

AFPILD データセット（マイクアレイ + LiDAR による足音データ）の実測軌跡を用いて、足音シミュレーションと実録音を比較します。
`data/gis/afpild/` 以下のデータと `workspace/afpild/foottag/` の foottag 設定が必要です。
リポジトリのルートから `python -m tools.afpild.<モジュール>` の形式で実行します。

実行順：
```bash
python -m tools.afpild.simulate --limit 160
```
```bash
python -m tools.afpild.evaluate --finalize
```
```bash
python -m tools.afpild.supplement
```
```bash
python -m tools.afpild.audio_bands
```
```bash
python -m tools.afpild.report
```

| スクリプト | オプション | 内容 |
| --- | --- | --- |
| `simulate.py` | `--limit`（既定 160） | 160 試行の軌跡に足音タグを付与し、反射次数 3 で音響シミュレーション。入力のハッシュが変わらなければ完了済みはスキップ |
| `evaluate.py` | `--finalize` | 足音イベントの再現性と、実録音との音響特徴の比較。`--finalize` で全 160 件揃った後に集計表・図を作成 |
| `supplement.py` | | ランダム化ベースライン、共通時間長での比較、シミュレーション品質確認 |
| `audio_bands.py` | | 周波数帯域別のスペクトル比較と被験者単位のブートストラップ |
| `report.py` | | `workspace/afpild/evaluation/report.html` を作成 |
| `archive/discontinuity.py` | | 生成された足音の途切れの診断（読み取りのみ。セッション s06_3 だけを調べた一度きりのもの） |

## 雑音除去を適用した評価

多帯域スペクトルサブトラクション（[multiband.py](multiband.py)）を実録音に適用して比較します。

```bash
python -m tools.afpild.denoise_evaluate --noise-mode quiet
```
```bash
python -m tools.afpild.denoise_evaluate --noise-mode first3s
```
```bash
python -m tools.afpild.denoise_report
```

| スクリプト | オプション | 内容 |
| --- | --- | --- |
| `denoise_evaluate.py` | `--noise-mode`（`quiet`：静かなフレームから雑音推定 / `first3s`：冒頭 3 秒から推定）、`--start`, `--limit`（処理する試行の範囲） | 雑音除去と評価指標の計算 |
| `denoise_report.py` | | 雑音除去前後の比較レポートを作成 |
| `denoise_validate.py` | | 保存された雑音除去済み WAV の検証 |

## 注意

- `denoise_evaluate.py` が `method.json` に記録する `implementation_sha256` は、2026-12-15 以降 `tools/common/denoise.py` のハッシュです（それ以前の結果は旧 `tools/afpild_multiband.py` のハッシュ）。処理内容は同じです。
- `report.py` と `denoise_report.py` は、本文の数値（信頼区間など）が 2026-11 時点の結果で書かれています。データを変えて再実行すると本文と表が合わなくなります。
