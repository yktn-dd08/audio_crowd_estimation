# tools/starss23

STARSS23 データセットを使った評価のためのプログラムです。
以前は `analysis/starss23_*.py` と `tools/*starss23*.py` に分かれていました（2026-12-15 に移動）。
リポジトリのルートから `python -m tools.starss23.<フォルダ>.<モジュール>` の形式で実行します。

| フォルダ | 内容 |
| --- | --- |
| `data/` | データの取得と評価用データの作成：公式 ZIP から必要な録音だけを取得（`fetch_recordings.py`）、足音素材と評価録音の重なりの確認と除外済み foottag 設定の作成（`audit_footstep_overlap.py`）、評価クリップの作成（`eval_clips/`） |
| `codex/` | codex による一連の比較実験（下記）と、そのレポート・検証 |
| `tests/` | `codex/` のテスト（`python -m unittest discover -s tools/starss23/tests -t .`） |
| `archive/` | 一度きりの作業（パス移行、特定の実験結果への後付けの修正、本文直書きの PDF など）。再実行用ではありません |

## data/eval_clips：評価クリップの作成

`data/starss23_footstep/`（5 秒の評価クリップ）を作ったスクリプトの写しです。元は `data/starss23_footstep/scripts/` にあり、`data/` は git の管理外のため、ここに置いています。
`build.py`（作成）、`verify.py`（検証）、`report.py`（レポート）。出力先は `data/starss23_footstep/` です。
入力にリポジトリ外のフォルダ（`/Users/ykitano/Documents/ChatGPT/社会人博士/` 以下）を使うため、そのままでは別の環境では動きません。

## codex：比較実験の流れ

各実験は前の実験の出力フォルダ（`workspace/starss23_auto_codex/...`）を読みます。順番は次のとおりです。

`experiment` → `improve` → `distribution_match` / `gaussian_noise` → `speed_matched` → `existing_pipeline`

シミュレーション・対数メル・学習ループはこのフォルダ内の独自実装です（`existing_pipeline` だけはリポジトリ本体の生成プログラムを使います）。
音声の読み込み、評価指標、ブートストラップ、雑音生成、ラベル計算などの汎用部分は `tools/common` にあり、各モジュールはそれを従来と同じ名前で読み込んでいます（例：`experiment.occupancy` は `tools.common.trajectory.occupancy`）。
`render_report_pdf.py` には `reportlab` が必要です（`.venv` には未導入）。

## 足音源・窓長・出力層の比較

```bash
python -m tools.starss23.codex.experiment -c template/starss23_experiment.json
python -m unittest tools.starss23.tests.test_experiment -v
```

`template/starss23_experiment.json` の入力先は取得済みローカルデータを指します。別環境ではパスを変更してください。STARSS23の選別済み一歩manifest、連続歩ペア・速度の解析CSV、足音のみの評価区間が必要です。外部の入力ファイルは変更せず、生成物は `workspace/starss23_auto_codex/starss23_comparison/` に保存します。

- 比較：ESC-50 wood／STARSS23、中央3秒／5秒、`SimpleCNN2`／新規 `SimpleCNN2Sigmoid` の8条件。モデル乱数3種類で各50 epoch、合成検証MSEが最小のモデルを保存します。既存CNNの構造を共有し、sigmoidの有無だけを変更します。
- 正解：水平半径1m以内の活動注釈付き歩行者の平均人数。一人のランダム歩行を生成するため0〜1。位置の線形補間と円の交差を積分し、評価区間末尾の位置は最大100ms保持します。無音者を含む全員の占有人数ではありません。
- 分割：評価15区間の全録音をSTARSS23一歩テンプレートから除外し、残りも録音単位で合成学習／検証に分割。ESCは元Freesound ID単位で分割します。独自分割であり公式dev-train/dev-testの評価ではありません。
- 音量：評価区間内の選別済み一歩から `max_100ms_RMS × 3D距離[m]` の中央値を1m基準とします。両ライブラリを同じ基準RMSへ変更後、受音振幅を `1/r` で計算。FLOAT WAVでデジタル振幅を保存し、シーンごとのピーク正規化は行いません。音圧校正がないためSPL値は出しません。
- 音響：専用の直接伝搬シミュレータを使います。録音済みSTARSS23テンプレートには残響が含まれるため、新しい室内反射は加えません。既存pyroomacoustics室内シミュレータとの同等性は主張しません。各テンプレートのRMSは統一しますが床・靴・残響の差は残ります。
- 歩幅：学習録音だけの連続一歩ペアの経路長の25〜75%範囲から人物ごとに一様抽選。速度も学習録音だけから推定。ランダムな初期位置・進行方向・方向変動・開始位相を使い、両音源で同じ軌跡・歩幅を共有。`foot_tag`, `foot_step` をCSVに明示します。身体軌跡からの歩幅代理値であり物理的接地点の正解ではありません。
- 評価：MAE、RMSE、範囲外予測率、定数予測、録音単位bootstrapによる音源間の誤差差を保存。評価録音からの音量校正は依頼に沿ったドメイン適応で、厳密な未参照テストではありません。

`report_ja.html` が結果レポート、`comparison.csv` が8条件のseed平均、`predictions.csv` が全予測、`baselines.csv` が定数予測、`learning_curves.csv` が学習履歴、`models/*/best.pt` が重み・特徴標準化統計・構造・設定です。チェックサム、音量校正に使った歩、歩幅算出ペア、分割録音、foottag付き軌跡、一歩単位の発生情報、正規化済みテンプレート、生成音声も保存します。作成後は同じ設定に限り `--reuse-features` で特徴量を再利用できます。

### 精度改善の比較実験

```bash
python -m tools.starss23.data.fetch_recordings --out workspace/starss23_auto_codex/starss23_improved/additional_audio fold3_room4_mix008 fold3_room9_mix002 fold3_room9_mix003
python -m tools.starss23.codex.improve -c template/starss23_improve.json
python -m unittest tools.starss23.tests.test_experiment tools.starss23.tests.test_improve -v
```

前回の実験を残し、別フォルダ `workspace/starss23_auto_codex/starss23_improved/` に生成します。人数分布の均衡、学習録音の無注釈背景、音量・周波数・反射のばらつき、低域保持、相対メル／PCEN／複数解像度、SpecAugment／mixup、損失関数、フレーム教師、公式MIC剛球応答を使う4ch特徴を比較します。初期段階は13手法×2音源×2窓長。条件とepochは開発録音だけで選び、上位2手法はデータ量を増やして各3seed、混合音源も含めて再実験します。

以前の15窓のうち5録音を開発に、4録音を比較に分けます。前回参照済みなので、比較結果は探索的です。新規3録音の3窓は学習・校正・条件選択に使いません。候補の順位と選択ルールをJSONへ固定してから比較・追加録音の予測を出します。窓数が少なく追加セットの陽性は1窓なので、定数予測、録音単位の誤差差の区間、音量を変えた場合の感度も併記します。

主比較の重み学習は合成音だけです。別条件として、開発用実録音のラベルで出力を補正する方法と最終層だけを微調整する方法も保存します。この別条件を合成音のみの結果と混同しないでください。比較・追加録音はその微調整にも入りません。

`--stage data` / `train` / `report` で段階実行できます。モデルごとの `done.json` がある学習は再開時に省略します。設定を変えて再生成するときは別の出力先を使ってください。公式ZIPの追加録音は必要なメンバーだけHTTP Rangeで取得し、ZIP CRCとSHA256を記録します。4ch生成は公式の剛球方向応答の比を用い、録音済み一歩が無響音源であることは仮定しません。追加反射は実測RIRではなく拡張用カーネルです。

### 人数分布を近づける対照実験

```bash
python -m tools.starss23.codex.distribution_match
python -m unittest tools.starss23.tests.test_distribution_match -v
```

改善実験で生成済みの音響特徴・軌跡1536例を固定し、単chの `regularized` 条件（SimpleCNN2Sigmoid）で学習時の抽選確率だけを変更します。0専用区分＋正値の0.2刻み5区分について、参照分布90%と元の学習分布10%を混ぜます。各epochの抽選回数、学習率、最大60 epoch、特徴標準化、開発録音によるepoch選択は同じです。重複抽選を含むため、異なる軌跡の数・有効サンプルサイズは減ります。mixup前の分布を合わせ、mixup自体は共通条件として維持します。

開発7窓の分布を参照する条件を主比較とします。比較8窓、追加3窓の分布を参照する条件も参考実験として実行しますが、これらは評価ラベルの分布を既知とした条件であり、未参照評価ではありません。音声波形を評価から学習に混ぜる処理はありません。2音源×2窓長×3seed×3参照分布の36モデルを、前回の均衡化条件と比較します。

出力先は `workspace/starss23_auto_codex/starss23_distribution_match/` です。分布、抽選実績、全予測、録音単位の誤差差、定数予測を `report_ja.html` とCSVに保存します。`features` は前回の生成特徴へのリンクで、前回の音声・モデル・結果は変更しません。

人数分布の実験では、均衡化分布のまま同じ重複抽選を行う12モデルも追加し、合計48モデルを学習します。主比較の `resampling_control_comparison.csv` は、この同じ抽選方法の対照との比較です。元の重複なし抽選のモデルも参考として残します。

### 評価音の背景レベルに合わせたガウシアン雑音

```bash
python -m tools.starss23.codex.gaussian_noise
python -m unittest tools.starss23.tests.test_gaussian_noise -v
```

出力は `workspace/starss23_auto_codex/starss23_gaussian_noise/`。単ch・SimpleCNN2Sigmoid・相対＋絶対メルを使い、学習時のマスク／mixup／Dropout／特徴量上の音量拡張は全て無効です。保存済みの音声を学習中に変化させません。Gaussian雑音はシミュレーションで一度だけ加えます。

開発7窓・5録音の50msフレームの低エネルギー側20%点から背景パワーを推定し、録音内→録音間の中央値を採用します。足音を含む全信号のパワーには合わせません。雑音なし／同じ期待パワーの白色Gaussian／同じ期待パワーで周波数特性も近づけた有色Gaussianの3条件、2音源・2窓長・3seedの36モデルを比較します。有色雑音もGaussian過程で、正規乱数を線形フィルタに通して生成します。各実現を強制的にRMS正規化せず、フィルタ係数の二乗和で期待パワーを合わせます。

全条件で同じ1536学習軌跡・256検証軌跡・足音を共有し、人数分布は前回の均衡化条件を固定します。新たなEQ・反射・一歩ごとの音量変動・速度による素材変形は加えません。元の一歩素材に含まれる背景・残響は残ります。全条件のFLOAT WAV、軌跡、一歩発生情報、ノイズ校正値、生成ノイズの実測パワー、モデル、全予測を保存します。

比較・追加評価の背景レベルは診断表示だけで、雑音条件は開発録音のみから決めます。足音の既存1m音量校正値は維持します。低エネルギーフレームにも残響や足音が残る可能性があり、推定背景は純粋な雑音の正解ではありません。`--stage data` / `train` / `report` で分割実行できます。

## 評価速度に合わせた人流の再生成

```sh
.venv/bin/python -m tools.starss23.codex.speed_matched --stage all
.venv/bin/python -m tools.starss23.archive.audit_speed_matched
.venv/bin/python -m tools.starss23.archive.speed_control
.venv/bin/python -m tools.starss23.archive.speed_confirmation
.venv/bin/python -m tools.starss23.codex.report_speed_matched
.venv/bin/python -m tools.starss23.codex.verify_speed_results
```

出力は `workspace/starss23_auto_codex/starss23_speed_matched/`。既存の結果は上書きしません。元の評価15区間の座標注釈から、100ms座標の平滑化後に1秒変位の速度、角速度、直進性を測定します。この評価情報による校正は依頼に基づくもので、未参照の独立評価という位置づけではありません。追加3区間は人流パラメータの校正に使いません。

速度・角速度を時間変化する確率過程で生成し、マイクとの相対配置を独立にランダム化します。実測軌跡はコピーしません。旧方式の人数ビンによる軌跡の採択処理を撤廃し、実際に生成した人流の速度・旋回・直進性を評価注釈と同じ推定器で検証します。歩幅・1mでの足音RMS・録音単位の素材分離・水平1mのラベル定義は従来を維持します。

本体202件と、旧／新軌跡の人数ヒストグラムを揃える追加対照12件を学習します。初回の開発スクリーニングで選んだ低周波メル候補を固定し、追加2seed（8モデル）も確認したため、今回の最終結果は222モデルです。全てモノラル・SimpleCNN2（通常／sigmoid）・学習時拡張なし・Dropoutなしです。中心比較は3seed、補助的な特徴・損失・シミュレーション条件の探索は1seedです。履歴、全区間の予測、人数分布、共有色範囲のスペクトログラム、軌跡を保存します。`--stage train` は完了済みモデルを再利用して再開できます。人数分布を揃えるtest／external条件は評価ラベル分布が既知という参考比較で、通常の評価と区別してください。

`tools.starss23.tests.test_speed_matched` は速度推定、決定性、歩幅に沿う足音時刻、ラベル、現在の学習制約、独立乱数での速度・直進性の近さを検証します。


## 既存の生成プログラムを使う再評価

```sh
.venv/bin/python -m tools.starss23.codex.existing_pipeline --stage prepare
.venv/bin/python -m tools.starss23.codex.existing_pipeline --stage audio
.venv/bin/python -m tools.starss23.codex.existing_pipeline --stage features
.venv/bin/python -m tools.starss23.codex.existing_pipeline --stage train
.venv/bin/python -m tools.starss23.codex.existing_pipeline --stage evaluate
.venv/bin/python -m tools.starss23.codex.audit_existing_pipeline
.venv/bin/python -m tools.starss23.codex.report_existing_pipeline
.venv/bin/python -m tools.starss23.codex.verify_existing_results
```

出力は `workspace/starss23_auto_codex/starss23_existing_pipeline/`。生成は既存の `simulation.crowd_trajectory.execute_json` → `preprocess.footstep_sound.add_foot_tag` → `simulation.crowd_audio.footstep_simulation_task` を通します。専用の `random_scenes`／`simulate` は呼びません。既存のランダム生成器の人流から7秒を形状変更せず切り出し、中央5秒・中央3秒をモデル入力にします。1シーン1人、学習1536／合成検証256軌跡です。

歩幅0.20119～0.47276m、評価速度を基準とした校正、1m受音の最大100ms RMS 0.00708424を維持します。既存エンジンの1m伝達応答に合わせて素材を校正し、素材の標準偏差・出力のピーク正規化を設定で無効にします。基本は `max_order=0`、domain条件は同じ素材・発生時刻の `max_order=1` であり、旧専用の弱反射・EQ・時間伸縮ではありません。Gaussian雑音は前回と同じ開発由来固定パワーで生成時に付加します。

現在の制約に合う198モデルを再学習します。旧専用軌跡を使う24対照モデルはこの経路に該当せず、旧結果として保存しています。実録音の特徴・ラベル・分割は前回と同一です。学習時拡張とDropoutなし。今回から合成検証・実開発のエポック別MSEと学習と同じ関数の損失も記録します。test／externalの既知人数分布を使う条件は参考値です。

`--stage train --start 0 --end 66` のようにジョブ範囲を分けられます。別プロセスには重ならない範囲を指定してください。`evaluate` は198件の完了を検査してから全結果を集計します。
