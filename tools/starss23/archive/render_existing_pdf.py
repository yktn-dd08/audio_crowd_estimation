"""Render the motion-calibrated rerun as a reviewable PDF with full metrics."""
from pathlib import Path
import json,csv,html
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Image,Table,TableStyle,PageBreak,KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import landscape,A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'workspace/starss23_auto_codex/starss23_existing_pipeline'
pdfmetrics.registerFont(TTFont('Unicode','/System/Library/Fonts/Supplemental/Arial Unicode.ttf'))
styles=getSampleStyleSheet()
for key in ('Normal','Title','Heading1','Heading2'):styles[key].fontName='Unicode';styles[key].wordWrap='CJK'
styles['Normal'].fontSize=9;styles['Normal'].leading=14
styles['Heading1'].fontSize=17;styles['Heading1'].leading=23
styles['Heading2'].fontSize=12;styles['Heading2'].leading=17
styles.add(ParagraphStyle(name='Cell',fontName='Unicode',fontSize=7,leading=9.5,wordWrap='CJK'))
story=[];width,height=landscape(A4);W=width-64

def para(text,style='Normal'):
    story.append(Paragraph(text,styles[style]));story.append(Spacer(1,8))
def image(name,max_h=390):
    p=OUT/'figures'/name;w,h=PILImage.open(p).size;s=min(W/w,max_h/h);story.append(Image(str(p),width=w*s,height=h*s));story.append(Spacer(1,8))
def table(file,filter=None,columns=None):
    with (OUT/file).open() as f:rows=list(csv.DictReader(f))
    if filter:rows=[r for r in rows if filter(r)]
    cols=columns or list(rows[0]);data=[[Paragraph(html.escape(c),styles['Cell']) for c in cols]]
    for row in rows:
        cells=[]
        for c in cols:
            v=row[c]
            try:v=f'{float(v):.4f}' if '.' in v or 'e-' in v else v
            except ValueError:pass
            cells.append(Paragraph(html.escape(v),styles['Cell']))
        data.append(cells)
    weights=[2.0 if c in ('variant','control','treatment','source','dataset') else 1.0 for c in cols];ws=[W*w/sum(weights) for w in weights]
    t=Table(data,colWidths=ws,repeatRows=1,hAlign='LEFT');t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dfebf5')),('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.3,colors.HexColor('#bcc9d5')),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),2),('BOTTOMPADDING',(0,0),(-1,-1),2)]));story.append(t);story.append(Spacer(1,10))
def page(title):
    if story:story.append(PageBreak())
    para(title,'Heading1')

page('既存プログラムを使用した人流・足音生成と再評価')
para('2026年12月10日 / モノラル / 学習時拡張なし / SimpleCNN2・SimpleCNN2Sigmoid')
para('学習データ生成を、既存の simulation.crowd_trajectory、preprocess.footstep_sound、simulation.crowd_audio の順に変更した。人流・タグ付加・pyroomacousticsによる伝搬計算は既存本体が担当し、専用のrandom_scenes／simulateによる代替生成を使わない。新しい実験入口は設定・呼出し・切り出し・特徴量保存・学習を管理する。')
para('既存プログラムには、時間刻みと人物間速度分散、歩幅範囲、音源フォルダ、素材・出力の正規化を設定するオプションを追加した。生成済みデータの速度・歩幅・1mでの実受音レベルを検証した。')
table('motion_summary.csv')
para('目標の平均速度は評価の約0.631m/s。生成実測は学習約0.611m/s、検証約0.601m/s（差は約3～5%）。完全に同じ軌跡分布という意味ではない。歩幅は従来の学習用データ由来の0.20119～0.47276mを人物ごとに設定する。')
table('native_1m_received_level_verification.csv')
para('1mの最大100ms RMSは0.00708424、約−42.99dBFSを維持。既存エンジンの伝達応答を含めて素材レベルを校正し、素材の標準偏差・出力ピークによる再正規化を無効にした。マイクのSPL校正ではない。')
findings=json.loads((OUT/'key_findings.json').read_text())
page('再評価の主な結果')
para(f'通常のsigmoid条件では予測がほぼ0に偏った。固定した低周波メルの比較用4条件平均MAEは、{findings["feature_lowfreq"]["test"]["previous_mean_mae"]:.4f}から{findings["feature_lowfreq"]["test"]["native_mean_mae"]:.4f}へ悪化した。追加3区間で0予測のMAEが低くなることを、人数識別能力の向上と解釈しない。')
para(f'実開発の人数分布に合わせた条件が今回の開発候補となった。同じ分布合わせ条件の比較用4条件平均MAEは、前回{findings["distribution_dev"]["test"]["previous_mean_mae"]:.4f}、今回{findings["distribution_dev"]["test"]["native_mean_mae"]:.4f}。少数録音の探索的結果で、明確な一般化改善を示すものではない。')
table('comparison.csv',lambda r:r['variant']=='distribution_dev' and r['split']!='dev',['source','seconds','split','n','mae','rmse','recording_macro_mae'])
para('人数分布を変えず通常学習した条件と、開発分布に合わせた復元抽出の条件を分けて読む。1m以内が0人の区間にも外側の足音が含まれる。音声全体が無音という意味ではない。')
page('既存生成器の軌跡とタグ付きCSV')
para('既存生成器はROI境界から開始するランダム歩行。各シーン1人とし、生成軌跡の7秒を形状変更せず切り出して中央5秒を入力とする。3秒はさらに中央。足音タグ・身長・歩幅・時間刻みをCSVに保存し、既存音響プログラムへ渡す。緑が開始、赤が終了、破線円が水平1m。図だけは平均人数別に表示例を選んだ。生成時の採否には人数ラベルを使っていない。')
image('native_trajectories.png',400)
page('学習・評価データの件数と人数分布')
para('学習1536軌跡・合成検証256軌跡を両足音源で共有。音源混合は計3072音声、768件条件は学習半減。評価は従来と同じ開発7区間5録音、比較用8区間4録音、追加3区間3録音。モデルの重み更新には合成音だけを使う。')
table('target_distribution.csv')
para('基本学習波形の確認','Heading2')
table('waveform_level_summary.csv')
para('5秒の学習波形3072本は全て非無音。positive=Trueは1m以内の平均人数が0より大きい区間。Falseでも外側の足音は含まれる。')
para('既存生成器では1m以内が0人の区間が増え、前回の専用生成器の5秒平均約0.255人に対し今回は約0.077人となった。速度・歩幅・1m音量を維持しても、精度差を音響エンジンだけの効果には帰属できない。dev人数分布に合わせた復元抽出も再評価した。test／externalの既知ラベル分布を使う条件は参考値として別扱いにする。')
page('モデル・実験条件')
para('今回の再学習は198モデル。通常／sigmoid、ESC-50／STARSS23、3秒／5秒、特徴・損失・Gaussian雑音・人数分布合わせ・音源混合・データ数の比較を再実行した。前回の専用軌跡を使う旧対照24モデルは、既存生成経路の条件に該当しないため再利用せず、過去資料として保存した。')
para('基本の足音伝搬は既存pyroomacoustics経路のmax_order=0。domain条件は同じ素材・発生時刻でmax_order=1。以前の専用の弱反射・EQ・時間伸縮は使わない。白色／有色Gaussianは従来の開発由来固定パワーで生成時に一度付加して保存する。')
para('SimpleCNN2／SimpleCNN2Sigmoid、batch64、AdamW(lr0.0007)、最大60epoch。開発録音別平均MAEで最良epochを保存し、12epoch改善なしで停止。マスク・mixup・オンライン音量変更・Dropoutは全てなし。固定した低周波メル候補は3seedで比較する。')
selection=json.loads((OUT/'development_selection.json').read_text());para('今回の開発データだけによる参考候補：'+selection['variant']+'。固定比較の低周波メルとは区別する。比較用・追加評価はepochや候補選択に使わないが、評価の位置・音量統計を生成条件の校正に使った探索的実験である。')
page('固定比較：低周波メル＋sigmoid')
para('各条件は3seed平均予測の指標。MAE・RMSEは小さいほど良い。通常の分類正解率ではなく、水平1m以内の活動注釈付き歩行者の時間平均人数を回帰する。静かな在室者は正解人数に含めない。')
table('comparison.csv',lambda r:r['variant']=='feature_lowfreq' and r['split']!='dev',['source','seconds','split','n','mae','rmse','recording_macro_mae'])
para('定数予測との比較','Heading2')
table('constant_baselines.csv',columns=['seconds','split','baseline','value','mae','rmse'])
para('追加3区間は陽性1・0人2区間であり、0予測で低いMAEが出る。定数基準を上回る人数識別ができているかを併せて判断する。')
page('前回の専用生成経路との比較')
para('同じ実録音区間・窓長・特徴・モデル条件を対応させた。macro_gainは旧誤差−今回誤差の録音別平均で正が改善。95%区間は録音単位bootstrap。生成器・音響エンジン・位置分布が変わっており、単独要因の因果効果ではない。')
table('previous_pipeline_comparison.csv',lambda r:r['variant'] in ('feature_lowfreq','robust_sigmoid','distribution_dev') and r['split']!='dev',['variant','source','seconds','split','old_mae','native_mae','macro_gain','ci_low','ci_high'])
for source in ('esc50','starss23'):
    page(source+'：エポック別MSE')
    para('今回は学習損失に加え、合成検証と実開発のMSE・学習と同じ関数による検証損失を毎epoch保存した。図は固定した低周波メル＋sigmoid。学習MSEは更新中のミニバッチ平均、検証・実開発はepoch終了時。マーカーは実開発録音別MAEで採用したepoch。')
    image(f'learning_mse_{source}.png',390)
for split,label in [('dev','開発'),('test','比較用'),('external','追加')]:
    page(label+'：全条件')
    table('comparison.csv',lambda r:r['split']==split,['variant','source','seconds','n','mae','rmse','recording_macro_mae'])
page('補助診断')
para('以下は主評価と分離した感度分析。入力音量の変更は評価時のみで、学習時拡張には使わない。半径はラベル境界への感度。実開発ラベルによるaffine後処理、評価距離を使う録音別校正は、合成学習だけのモデルの性能とは区別する。')
para('入力音量の感度','Heading2');table('gain_stress.csv',columns=['variant','source','seconds','split','gain_db','mae','rmse'])
para('人数ラベルの半径感度','Heading2');table('boundary_sensitivity.csv',columns=['variant','source','seconds','split','radius_m','mae','rmse'])
para('実開発ラベルによるaffine後処理','Heading2');table('real_label_calibration.csv',columns=['variant','source','seconds','split','slope','intercept','mae','rmse'])
para('評価距離を用いる録音別音量校正：参考上限','Heading2');table('record_calibration_diagnostic.csv',columns=['variant','source','seconds','split','mae','rmse'])
para('データ数モデルの混合','Heading2');table('data_size_ensemble.csv',columns=['source','seconds','split','small_weight','mae','rmse'])
for w in (5,3):
    for part in (1,2,3):
        page(f'共通色範囲の対数メル：{w}秒 ({part}/3)')
        para('16kHz、FFT512、hop160、64メル、30～4000Hz、ln(power+1e-10)。全図・両窓長・前回図と同じ色範囲−23.02585～5.0。クリップごとの最大値合わせやRMS正規化はしない。')
        image(f'logmel_{w}s_part{part}.png',420)
page('検証資料と制約')
para('native_pipeline_verification.json：既存入口・ソースコードのハッシュ・原軌跡切り出し・タグ・歩幅間隔・正規化・録音分離の検証。native_1m_received_level_verification.csv：既存音響プログラムによる実受音1mレベル。各入力CSV、設定JSON、signal_info.json、footstep_info.json、未正規化WAVを保存した。')
para('training.csv、comparison.csv、predictions_per_seed.csv、all_epoch_histories.csvに全学習・評価・履歴を保存。report_ja.htmlには高解像度図と全結果表がある。過去の出力は上書きしていない。')
para('足音のみは他クラスの注釈がない時間帯の意味であり、背景雑音や残響のない分離音ではない。評価録音は過去の探索で参照済み。速度・レベル校正にも評価情報を使うため、未知の独立データでの性能保証ではない。')

def footer(canvas,doc):
    canvas.setFont('Unicode',8);canvas.setFillColor(colors.HexColor('#5f7180'));canvas.drawString(32,20,'STARSS23 existing pipeline / 2026-12-10');canvas.drawRightString(width-32,20,str(doc.page))
path=ROOT/'workspace/starss23_auto_codex/reports/pdf/starss23_existing_pipeline_report.pdf';path.parent.mkdir(exist_ok=True,parents=True)
SimpleDocTemplate(str(path),pagesize=landscape(A4),rightMargin=32,leftMargin=32,topMargin=28,bottomMargin=36,title='STARSS23 existing-pipeline evaluation').build(story,onFirstPage=footer,onLaterPages=footer)
print(path)
