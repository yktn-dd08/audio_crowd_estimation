# tools/common

データセットに依らない共通部品です。AFPILD（[tools/afpild](../afpild/README.md)）と STARSS23（[tools/starss23](../starss23/README.md)）のプログラムから切り出しました（2026-12-15）。
切り出す前と同じ入力に対して同じ出力（数値・型・HTML・PDF のバイト列まで）になることを確認しています。

| モジュール | 主な関数・クラス | 内容 |
| --- | --- | --- |
| `files.py` | `write_json`, `sha256_file`, `write_dataclass_csv` | JSON 保存（日本語そのまま、既定で NaN 禁止）、ファイルの SHA-256、dataclass のリストを CSV に |
| `audio.py` | `read_audio`, `read_multichannel`, `reference_rms` | 1ch / 多チャンネルの読み込みとリサンプリング、100 ms 移動 RMS の最大値 |
| `stats.py` | `score`, `macro_mae`, `corr`, `bootstrap_means`, `match_events`, `label_bins`, `make_profile` | 評価指標、まとまり（録音・被験者）単位のブートストラップ、足音イベントの 1 対 1 照合、ラベル分布を合わせる抽選確率 |
| `noise.py` | `quiet_statistics`, `gaussian_filter`, `noise_pair` | 静かなフレームからの背景パワー・スペクトル推定と、それに合わせたガウス雑音の生成 |
| `denoise.py` | `MultiBandSpectralSubtraction`, `quantile_spectral_subtraction` | 多帯域スペクトル減算（周波数・帯域・係数は引数）と、分位点による単純なスペクトル減算 |
| `trajectory.py` | `inside_duration`, `occupancy`, `motion_stats`, `interpolate_one_second`, `write_trajectory_csv`, `linestring_wkt`, `write_crowd_csv` | 半径内の滞在時間とラベル、速度・旋回・直進性、1 秒間隔への補間、軌跡 CSV と crowd CSV の出力 |
| `report_html.py` | `html_table`, `sections_to_html` | HTML の表と、セクション定義（`[{title, blocks:[p/table/image]}]`）の HTML 化 |
| `report_pdf.py` | `render_sections_pdf` | 同じセクション定義を日本語 PDF に（`reportlab` が必要。`.venv` には未導入） |
| `remote_zip.py` | `HttpRangeReader` | HTTP の Range 要求でリモート ZIP の必要なメンバーだけ読む |

既定値はこれまでの使い方に合わせています（サンプリング周波数 16 kHz など）。
`tools/denoise.py`（スペクトル減算・ウィーナーフィルタ）は以前からある別の実装で、ここには含めていません。

## テスト

```bash
python -m unittest discover -s tools/common/tests -t .
```
