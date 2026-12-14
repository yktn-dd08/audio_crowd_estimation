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

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'workspace/starss23_auto_codex/starss23_speed_matched'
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

page('評価速度に合わせた人流・足音の再生成と再評価')
para('2026年12月9日 / モノラル / SimpleCNN2・SimpleCNN2Sigmoid / 学習時拡張なし')
f=json.loads((OUT/'key_findings.json').read_text());m=f['motion']['test'];c=f['motion_common_histogram']['test']
para(f"追加雑音なし・相対／絶対メル・sigmoidの比較用8区間では、旧軌跡からMAEが低下したのは{m['improved_cells']}/4条件、音源・窓長を等重みで平均したMAEは{m['old_mean_mae']:.4f}→{m['new_mean_mae']:.4f}。人数ヒストグラムを揃えた対照では{c['improved_cells']}/4条件で低下し、{c['old_mean_mae']:.4f}→{c['new_mean_mae']:.4f}。これは少数の探索済み録音に対する記述的な比較で、速度だけの因果効果ではない。")

para('旧データは平均速度こそ近かったものの、人物内の速度が一定で、曲がり続ける円弧が多く、人数ラベルの均等化によって軌跡分布が偏っていた。評価15区間の粗い速度統計を使い、速度・角速度が時間変化するランダム人流に置き換えた。実際の軌跡をコピーせず、マイクに対する配置を独立に生成し、人数ラベルによる採択を撤廃した。')
table('motion_summary.csv')
para('実測は100ms座標を11点・2次で平滑化し、1秒変位を0.5秒ごとに評価。直進性は始終点距離／総移動距離。平均だけでなく分布を比較した。追加3区間は今回の速度校正に使っていない。')
page('速度・旋回・直進性の分布')
image('motion_comparison.png',320)
para('評価注釈と生成後の軌跡を同じ推定器で比較。速度の下側・上側の裾は完全には一致せず、旋回分布にも残差があるが、旧データの固定速度・連続円弧による偏りを軽減した。評価15区間の位置注釈からの校正であり、未知データでの一致を保証するものではない。')
page('軌跡の比較')
para('全て同じ座標範囲・縮尺。円は水平1m、黒の＋がマイク、緑が始点、赤が終点。表示例の選定だけを人数で層別化し、生成データ全体には人数による採否選別を行わない。旧／新の同じ番号は同じ軌跡という意味ではない。')
image('trajectories.png',440)
page('学習と評価の条件')
training=list(csv.DictReader((OUT/'training.csv').open()));para(f'合計{len(training)}モデル。基本は学習1536軌跡、検証256軌跡。768件条件は学習半減、混合は両音源の計3072音声。ESC-50／STARSS23、3秒／5秒、通常／sigmoid、従来メル／相対・絶対メル、白色／有色Gaussian、低周波・PCEN・複数解像度、背景、生成時の室内条件変動、損失、音源混合、データ数、人数分布合わせを再評価。中心条件3seed、補助探索1seed、最大60epoch。初回開発スクリーニングで低周波メルを固定し、追加2seedで確認した。確認後に別候補を選び直していない。')
para('全学習でマスク・mixup・オンライン音量変更・Dropoutなし。4ch、別構造、評価ラベルを教師に使う微調整は現在の条件の対象外。シミュレーション条件の違いは音声生成時に一度適用して保存した。')
para('歩幅は学習用STARSS23由来の約0.20～0.47mで人物ごとにランダム化し、弧長が歩幅に達するたびに一歩を置く。人物内のfoot_tagを固定。1mの最大100ms RMS校正、距離1/rの振幅・伝搬遅延は維持。評価録音の一歩を学習素材に混ぜない。雑音の固定期待パワーは開発録音のみから推定した従来値を維持。')
para('平均人数は水平1m以内の注釈された歩行者の時間平均。全区間最大1人なので0～1。足音がない在室者を含む在室人数ではない。人数分布のtest／external条件は評価ラベル分布が既知とする参考値。比較用8区間4録音、開発7区間5録音、追加3区間3録音。元15区間は速度校正にも使ったため、厳密な未参照評価ではない。追加も過去の探索で参照済み。')
table('target_distribution.csv')
page('旧軌跡と新軌跡の比較')
para('MAEは小さいほど良い。macro_gainは旧誤差−新誤差を録音ごとに平均し、正が改善。区間は録音単位bootstrapの95%範囲。速度・旋回・配置・人数均等化の撤廃を同時に変えているため、差を速度だけに帰属できない。')
table('paired_comparison.csv',lambda r:r['control'] in ('old','old_distribution_dev') and r['split']!='dev', ['control','treatment','source','seconds','split','mae_control','mae_treatment','recording_macro_gain','ci_low','ci_high'])
para('old_distribution_dev と distribution_dev は0と0.2刻みの正値5区間の目標ヒストグラムを完全に揃えた復元抽出。区間内の人数値や音響・動作分布は一致しないため、完全な因果分離ではない。特徴量の標準化は各条件の全合成学習集合から別々に推定しており、その差も含む。')
for split,label in [('test','比較用8区間'),('external','追加3区間')]:
    page(label+'：主要条件')
    table('comparison.csv',lambda r:r['split']==split and r['variant'] in ('feature_lowfreq','legacy_linear','legacy_sigmoid','robust_linear','robust_sigmoid','white','colored','distribution_dev'),['variant','source','seconds','n','mae','rmse','recording_macro_mae'])
    para('値はseed平均予測の指標であり、seed別MAEの平均とは異なる。通常出力は切り詰めていない。')
page('定数予測と開発データでの選択')
table('constant_baselines.csv')
s=json.loads((OUT/'development_selection.json').read_text());para('初回開発スクリーニングで固定し、3seedでも確認した候補：'+s['variant']+'。比較用・追加評価の指標を選択に使わない。候補のseed数が異なり、少数録音に対する探索であるため、確定的な優劣は主張しない。')
para('追加3区間は陽性1区間・0が2区間であり、0に偏った予測がMAEで良く見える。定数基準と予測分布を必ず併読する。評価との速度合わせだけで音響伝達・靴・床・歩調の一致を保証できない。録音素材に残響・雑音が含まれ、完全な無響音源ではない。')
for split,label in [('dev','開発'),('test','比較用'),('external','追加')]:
    page(label+'：全条件')
    table('comparison.csv',lambda r:r['split']==split,['variant','source','seconds','n','mae','rmse','recording_macro_mae'])
page('音源アンサンブル')
table('ensemble_comparison.csv',lambda r:r['split']!='dev',['variant','source','seconds','split','mae','rmse'])
page('補助診断：音量・半径・後処理')
para('音量変化は評価時だけに適用し、学習時拡張には使わない。半径は正解ラベルの境界感度。実ラベルによるaffine校正は合成だけの学習とは別条件。録音別音量校正は評価録音の距離注釈を用いた参考上限である。これらを主評価の性能と混同しない。')
para('入力音量への感度','Heading2')
table('gain_stress.csv',columns=['variant','source','seconds','split','gain_db','mae','rmse'])
para('半径0.9／1.0／1.1mの境界感度','Heading2')
table('boundary_sensitivity.csv',columns=['variant','source','seconds','split','radius_m','mae','rmse'])
para('開発実ラベルによるaffine後処理','Heading2')
table('real_label_calibration.csv',columns=['variant','source','seconds','split','slope','intercept','alpha','mae','rmse'])
para('評価の距離情報を使う録音別校正：参考上限','Heading2')
table('record_calibration_diagnostic.csv',columns=['variant','source','seconds','split','mae','rmse'])
para('開発で選んだ768件／1536件モデルの混合','Heading2')
table('data_size_ensemble.csv',columns=['source','seconds','split','small_weight','mae','rmse'])
for w in (5,3):
    page(f'共通色範囲の対数メル：{w}秒')
    para('16kHz、FFT512、hop160、64メル、30～4000Hz、HTK、メル正規化なし、ln(power+1e-10)。全パネル、両窓長で色範囲−23.02585～5.0。音声ごとの最大値基準・RMS正規化・特徴量標準化を用いない。高解像度図と数値配列はHTMLおよびPNG／NPZを参照。')
    for part in range(1,4):
        if part>1:page(f'共通色範囲の対数メル：{w}秒 ({part}/3)')
        image(f'logmel_{w}s_part{part}.png',420)
page('再現資料と制約')
para('workspace/starss23_auto_codex/starss23_speed_matched/report_ja.html に全文と高解像度図、comparison.csv に全評価、predictions_per_seed.csv に全予測、training.csv に全学習、job_catalogue.json に全条件、motion_calibration.json に校正、motion_verification.json に生成後の検証を保存。各音声・軌跡・一歩素材の参照履歴も保存した。')
para('元の結果と今回の結果は別ディレクトリに保存。追加を含めた全評価は探索済みの小規模データであり、録音・部屋・演者を分離した新規データでの確認が今後必要となる。今回の再評価は依頼されたモノラル・学習時拡張なしの条件に限定し、過去の禁止条件を復活させていない。')

def footer(canvas,doc):
    canvas.setFont('Unicode',8);canvas.setFillColor(colors.HexColor('#5f7180'));canvas.drawString(32,20,'STARSS23 motion-matched rerun / 2026-12-09');canvas.drawRightString(width-32,20,str(doc.page))
path=ROOT/'workspace/starss23_auto_codex/reports/pdf/starss23_speed_matched_report.pdf';path.parent.mkdir(exist_ok=True,parents=True)
SimpleDocTemplate(str(path),pagesize=landscape(A4),rightMargin=32,leftMargin=32,topMargin=28,bottomMargin=36).build(story,onFirstPage=footer,onLaterPages=footer)
print(path)
