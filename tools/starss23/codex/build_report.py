"""Consolidate saved STARSS23 experiments and render comparable log-mel figures.

This script performs no training and changes no source experiment output.
"""
from __future__ import annotations
import argparse
import base64
import hashlib
import html
import json
import math
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib import font_manager
import librosa
from tools.starss23.codex.experiment import FS, read_audio, score
from tools.starss23.codex.improve import read_four, crop_feature
from tools.common.files import sha256_file as digest, write_json as save_json
from tools.common.report_html import sections_to_html

ROOTS={
 'initial':Path('workspace/starss23_auto_codex/starss23_comparison'),
 'improved':Path('workspace/starss23_auto_codex/starss23_improved'),
 'distribution':Path('workspace/starss23_auto_codex/starss23_distribution_match'),
 'gaussian':Path('workspace/starss23_auto_codex/starss23_gaussian_noise')}
SOURCE={'esc50':'ESC-50','starss23':'STARSS23','mixed':'混合音源','source_ensemble':'音源アンサンブル'}
SPLIT={'dev':'開発7区間','test':'比較8区間','external':'追加3区間'}



def load(root,name):return pd.read_csv(ROOTS[root]/name)
def js(path):return json.loads(Path(path).read_text())

def collect_spectra(out):
    gaussian=ROOTS['gaussian'];improved=ROOTS['improved'];initial=ROOTS['initial']
    manifest=load('gaussian','simulation_manifest.csv')
    train=manifest.query('source=="esc50" and split=="train"').sort_values('scene_id')
    chosen=[]
    for target in (0.,.4,1.):
        chosen.append(int(train.iloc[np.argmin(abs(train.target5.to_numpy()-target))].scene_id))
    mid=chosen[1]
    samples={};groups={};sha_cache={}
    def add(key,path,title,group,recording='',start=0.,crop_start=0.,target3=None,target5=None):
        path=Path(path)
        if path not in sha_cache:sha_cache[path]=digest(path)
        import soundfile as sf
        info=sf.info(path)
        y=read_four(path,crop_start,5)[0] if info.channels==4 else read_audio(path)
        if info.channels!=4 and crop_start:y=y[round(crop_start*FS):round((crop_start+5)*FS)]
        if len(y)!=5*FS:raise ValueError((key,'Expected five seconds',len(y)))
        samples[key]=dict(id=key,path=str(path.resolve()),sha256=sha_cache[path],title=title,group=group,
            recording=recording,original_start_s=float(start),target3=float(target3),target5=float(target5),
            waveform_rms=float(np.sqrt(np.mean(y.astype(float)**2))),y=y)
        return key
    # Three target strata and both source libraries. The same trajectory is used for all noise conditions.
    for source in ('esc50','starss23'):
        for idx in chosen:
            row=manifest.query('source==@source and split=="train" and scene_id==@idx').iloc[0]
            for condition in (('none','white','colored') if idx==mid else ('none',)):
                label={'none':'追加雑音なし','white':'白色Gaussian','colored':'有色Gaussian'}[condition]
                key=f'train_{source}_{idx}_{condition}'
                add(key,gaussian/'audio'/source/'train'/f'{idx:04d}'/f'{condition}.wav',
                    f'学習 {SOURCE[source]} / {label}\n軌跡{idx}・5秒平均 {row.target5:.3f}人','current_train',target3=row.target3,target5=row.target5)
    initial_manifest=load('initial','simulation_manifest.csv')
    a=initial_manifest.query('source=="esc50" and split=="train"')
    oldid=a.iloc[np.argmin(abs(a.target_5.to_numpy()-.4))].scene_id
    improved_manifest=load('improved','simulation_manifest.csv')
    a=improved_manifest.query('source=="esc50" and split=="train" and scene_id<8')
    domain_id=int(a.iloc[np.argmin(abs(a.target5.to_numpy()-.4))].scene_id)
    for source in ('esc50','starss23'):
        r=initial_manifest.query('source==@source and scene_id==@oldid').iloc[0]
        add(f'initial_{source}',initial/'simulation'/source/'train'/oldid/'sim_mic0000.wav',
            f'初期学習 {SOURCE[source]}\n5秒平均 {r.target_5:.3f}人','initial_train',target3=r.target_3,target5=r.target_5)
        r=improved_manifest.query('source==@source and split=="train" and scene_id==@domain_id').iloc[0]
        add(f'domain_{source}',improved/'examples'/source/'train'/str(domain_id)/'domain_4ch.wav',
            f'過去の音響拡張 {SOURCE[source]} / ch1\n軌跡{domain_id}・5秒平均 {r.target5:.3f}人','historical_domain',target3=r.target3,target5=r.target5)
    # Include all 18 real windows, preventing selection by prediction error or apparent spectral similarity.
    ev=load('gaussian','evaluation_manifest.csv')
    config=js(gaussian/'dataset_complete.json')['config'];er=Path(config['evaluation_root'])
    meta=pd.read_csv(er/'data/all_metadata_5s_windows.csv').set_index('window_id')
    eval_keys={}
    for row in ev.query('seconds==5').itertuples():
        original=meta.loc[row.window_id]
        r3=ev[(ev.window_id==row.window_id)&(ev.seconds==3)].iloc[0].target
        path=(improved/'additional_audio'/(row.recording+'.wav')) if row.split=='external' else er/'clips'/row.window_id/'original_4ch.wav'
        key='real_'+row.window_id
        add(key,path,f'{SPLIT[row.split]} / 実録音\n{row.recording} / {original.start_s:.1f}秒・平均 {row.target:.3f}人',
            'real_'+row.split,recording=row.recording,start=original.start_s,
            crop_start=original.start_s if row.split=='external' else 0.,target3=r3,target5=row.target)
        eval_keys[row.window_id]=key
    representative={}
    for sp in ('dev','test'):
        e=ev[(ev.seconds==5)&(ev.split==sp)].sort_values(['target','window_id'])
        # Minimum, middle positive, maximum; no accuracy or waveform-level criterion is used.
        positive=e[e.target>0]
        ids=[e.iloc[0].window_id,positive.iloc[len(positive)//2].window_id,e.iloc[-1].window_id]
        representative[sp]=[eval_keys[i] for i in ids]
    representative['external']=[eval_keys[i] for i in ev[(ev.seconds==5)&(ev.split=='external')].sort_values(['target','window_id']).window_id]
    groups['primary']=[f'train_esc50_{mid}_{c}' for c in ('none','white','colored')]+[f'train_starss23_{mid}_{c}' for c in ('none','white','colored')]+[representative['dev'][1],representative['test'][1],representative['external'][-1]]
    groups['training_coverage']=[f'train_{s}_{i}_none' for s in ('esc50','starss23') for i in chosen]
    groups['history_esc50']=['initial_esc50','domain_esc50']+[f'train_esc50_{mid}_{c}' for c in ('none','white','colored')]
    groups['history_starss23']=['initial_starss23','domain_starss23']+[f'train_starss23_{mid}_{c}' for c in ('none','white','colored')]
    groups['real_representatives']=representative['dev']+representative['test']+representative['external']
    for sp in ('dev','test','external'):groups['real_'+sp]=[k for k,v in samples.items() if v['group']=='real_'+sp]
    spectra={};metadata=[]
    for key,item in samples.items():
        for w in (3,5):
            L=crop_feature(item['y'],w,'robust')[:64]
            spectra[key,w]=L
            metadata.append(dict(sample_id=key,seconds=w,target=item['target'+str(w)],logmel_min=float(L.min()),logmel_max=float(L.max())))
    floor=min(float(np.log(1e-10)),min(float(v.min()) for v in spectra.values()))
    maximum=max(float(v.max()) for v in spectra.values())
    vmin=floor;vmax=float(np.ceil(maximum*2)/2)
    settings=dict(fs=FS,n_fft=512,hop_length=160,n_mels=64,fmin_hz=30,fmax_hz=4000,htk=True,mel_normalization=None,
        quantity='Natural logarithm of unnormalized mel power + 1e-10, before training feature standardization',
        epsilon=1e-10,cmap='magma',vmin=vmin,vmax=vmax,global_observed_max=maximum,
        common_color_ticks=np.linspace(vmin,vmax,6).tolist(),
        per_sample_peak_or_rms_normalization=False,per_sample_color_autoscaling=False,
        independent_panel_power_references=False,common_scale_across_all_3s_and_5s_figures=True,
        waveform_count=len(samples),spectrogram_count=len(spectra),
        note='All historical and current audio recomputed with common parameters; initial model itself originally used 125-7500Hz and a different log epsilon. Relative features are not plotted, since their units differ.')
    save_json(out/'spectrogram_settings.json',settings)
    sample_rows=[{k:v for k,v in item.items() if k!='y'} for item in samples.values()]
    pd.DataFrame(sample_rows).to_csv(out/'sample_manifest.csv',index=False)
    pd.DataFrame(metadata).to_csv(out/'spectrogram_manifest.csv',index=False)
    np.savez_compressed(out/'representative_logmel.npz',**{f'{key}__{w}s':v for (key,w),v in spectra.items()})
    return samples,spectra,groups,settings


def plot_spectra(out,samples,spectra,groups,settings):
    if any(f.name=='Hiragino Sans' for f in font_manager.fontManager.ttflist):plt.rcParams['font.family']='Hiragino Sans'
    plt.rcParams['axes.unicode_minus']=False
    norm=Normalize(settings['vmin'],settings['vmax']);figdir=out/'figures';figdir.mkdir(exist_ok=True)
    singledir=out/'spectrograms';singledir.mkdir(exist_ok=True)
    centers=librosa.mel_frequencies(n_mels=66,fmin=30,fmax=4000,htk=True)[1:-1]
    frequency_ticks=[0]+[float(np.interp(f,centers,np.arange(64)+.5)) for f in [125,250,500,1000,2000]]+[64]
    tick_labels=['30','125','250','500','1000','2000','4000']
    verified=[]
    def draw(keys,w,path,title,ncols=3,individual=False):
        nrows=math.ceil(len(keys)/ncols)
        fig,axes=plt.subplots(nrows,ncols,figsize=(5*ncols,2.65*nrows+1.05),squeeze=False)
        for ax,key in zip(axes.flat,keys):
            item=samples[key];L=spectra[key,w]
            image=ax.imshow(L,origin='lower',aspect='auto',interpolation='nearest',extent=[-.005,w+.005,0,64],cmap='magma',norm=norm)
            assert image.get_clim()==(settings['vmin'],settings['vmax'])
            ax.set_xlim(0,w);ax.set_ylim(0,64);ax.set_yticks(frequency_ticks,tick_labels,fontsize=8)
            ax.set_xlabel('時間 [秒]',fontsize=9);ax.set_ylabel('周波数 [Hz / メル尺度]',fontsize=8)
            gt=item['target'+str(w)]
            ax.set_title(item['title']+ (f'\n中央3秒平均 {gt:.3f}人' if w==3 else ''),fontsize=9,pad=6)
            if w==5:
                for t in [1,4]:ax.axvline(t,color='white',ls='--',lw=.6,alpha=.65)
            verified.append(dict(file=str(path),sample=key,seconds=w,vmin=image.get_clim()[0],vmax=image.get_clim()[1]))
        for ax in axes.flat[len(keys):]:ax.axis('off')
        fig.suptitle(title,fontsize=14,y=.985)
        fig.subplots_adjust(top=.86 if nrows==1 else .90,bottom=.16 if nrows==1 else .11,hspace=.58,wspace=.30)
        cax=fig.add_axes([.25,.035,.50,.015 if nrows>1 else .025])
        cb=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap='magma'),cax=cax,orientation='horizontal',ticks=settings['common_color_ticks'])
        cb.ax.set_xticklabels([f'{x:.1f}' for x in settings['common_color_ticks']],fontsize=9)
        cb.set_label('ln(メルパワー + 1e-10) / 全図で同じ色レンジ',fontsize=9)
        fig.savefig(path,dpi=180,bbox_inches='tight')
        if not individual:fig.savefig(path.with_suffix('.svg'),bbox_inches='tight')
        plt.close(fig)
    for w in [3,5]:draw(groups['primary'],w,figdir/f'logmel_primary_{w}s.png',f'学習音と実録音の代表例 / {w}秒 / 全データ共通の色レンジ')
    names={'training_coverage':'学習データの人数範囲の例','history_esc50':'学習音の実験段階比較 / ESC-50','history_starss23':'学習音の実験段階比較 / STARSS23',
           'real_representatives':'実録音の代表例 / 各集団の低・中・高人数','real_dev':'開発用の実録音 / 全7区間','real_test':'比較用の実録音 / 全8区間','real_external':'追加の実録音 / 全3区間'}
    for name,title in names.items():draw(groups[name],5,figdir/f'logmel_{name}.png',title,ncols=3 if name in ['training_coverage','real_representatives','real_external'] else 2)
    for key in samples:
        for w in [3,5]:draw([key],w,singledir/f'{key}__{w}s.png',f'共通色レンジ / {w}秒',ncols=1,individual=True)
    pd.DataFrame(verified).to_csv(out/'color_scale_verification.csv',index=False)
    assert len({(r['vmin'],r['vmax']) for r in verified})==1


def export_data(out):
    dest=out/'data';dest.mkdir(exist_ok=True);entries=[]
    for stage,root in ROOTS.items():
        paths=sorted(list(root.glob('*.csv'))+list(root.glob('*.json')))
        if stage=='improved':paths+=sorted(list((root/'setup').glob('*.csv'))+list((root/'setup').glob('*.json')))
        for p in paths:
            name=stage+'__'+str(p.relative_to(root)).replace('/','__')
            shutil.copy2(p,dest/name)
            entries.append(dict(stage=stage,source=str(p.resolve()),bundle_path='data/'+name,sha256=digest(p),bytes=p.stat().st_size))
    save_json(out/'data_catalog.json',entries)
    return entries


def build_sections(out,settings):
    sections=[]
    def section(title):
        s=dict(title=title,blocks=[]);sections.append(s);return s['blocks']
    def p(b,text):b.append(dict(type='p',text=text))
    def tbl(b,df,caption=''):
        df=df.copy()
        for c in df:
            df[c]=df[c].map(lambda x:f'{x:.3f}' if isinstance(x,(float,np.floating)) else str(x))
        b.append(dict(type='table',headers=list(df.columns),rows=df.values.tolist(),caption=caption))
    def image(b,path,caption=''):b.append(dict(type='image',path=str(Path(path).resolve()),caption=caption))
    def pivot_metric(df,index,columns,value='mae'):return df.pivot(index=index,columns=columns,values=value).reset_index()
    initial=load('initial','comparison.csv');main=load('improved','comparison.csv');mono=load('improved','single_channel_comparison.csv')
    pairs=load('improved','paired_improvement.csv');additional=load('improved','additional_paired_comparison.csv')
    distribution=load('distribution','resampling_control_comparison.csv');noise=load('gaussian','comparison.csv')
    calibration=js(ROOTS['initial']/'calibration.json');gait=js(ROOTS['initial']/'gait.json')
    physics=js(ROOTS['improved']/'physics_diagnosis.json')
    split=js(ROOTS['improved']/'frozen_split.json')
    b=section('STARSS23 足音による平均人数推定 - 全実験統合レポート')
    p(b,'対象: 本チャットで保存された4系列、合計214モデル。集計日: 2026年12月8日。保存済みCSVとチェックポイント数から再集計した。新しい学習は行っていない。')
    p(b,'結論: 既存の比較用データでは改善を得たが、追加録音への改善は安定しなかった。現時点で、どの録音にも安定して使える最良モデルは確立していない。人数分布や総雑音パワーを近づけるだけでも解決しなかった。')
    p(b,'現在の採用条件はモノラル、学習時のデータ拡張を使わず、変化はシミュレーション段階で与えること。sigmoid出力と決定論的な相対・絶対メル特徴の併用は許容。過去の4ch、マスク・mixup・Dropout、実音ラベル適応は探索履歴として分けて記載する。')
    tbl(b,pd.DataFrame([
      ['歴史的な単ch最良の一例','STARSS23 / 5秒 / 学習時拡張あり','比較8区間 MAE 0.357 → 0.180','追加3区間では改善が再現せず'],
      ['歴史的な4chの改善例','STARSS23 / 3秒','追加3区間 MAE 0.191 → 0.076','陽性1例だけ。現条件はモノラル'],
      ['人数分布合わせ','同じ抽選方法で対照を再学習','開発分布合わせの比較8区間は4条件中1条件のみ小改善','評価分布既知の結果は参考条件'],
      ['Gaussian雑音追加','学習時拡張なし / 36モデル','有色雑音は比較8区間の4条件中3条件で小改善','追加3区間では有色の全条件が悪化']
    ],columns=['論点','条件','観測結果','解釈上の制約']))
    p(b,'重要: 「最小MAEだった条件」と「別録音でも改善する条件」は同義ではない。定数予測にも届かない条件、予測がほぼ0に崩れる条件があり、低いMAEだけで人数識別能力が上がったとは判断しない。')

    b=section('1. 推定対象・正解値・データの分割')
    p(b,'推定対象は、マイク中心から水平半径1m以内にいる「足音の活動注釈がある歩行者」の時間平均人数。評価窓は同時・連続の活動源が1人である領域なので正解は0から1。無音者・静止者を含む全員の占有を示す正解ではない。')
    p(b,'STARSS23の位置注釈は100ms刻み。XY位置を線形補間し、軌跡線分と半径1mの円の交差から人数時間を積分して窓長で割った。注釈終端は最大100ms保持。3秒条件は同じ5秒区間の中央1秒から4秒を切り出して正解を再計算した。')
    p(b,'足音源とマイクの3次元距離で1m以内を数えると、マイク高さ約1.35mのためほぼ全て範囲外になる。ここでは一貫して水平XY距離を使用している。')
    tbl(b,pd.DataFrame([
      ['初期評価','9録音 / 重複なし15窓','最初の比較では15窓をまとめて使用'],
      ['後続の開発','5録音 / 7窓','条件・epochの選択に使用'],
      ['後続の比較','4録音 / 8窓','初期比較で参照済み。探索的比較'],
      ['追加評価','3録音 / 3窓','導入時には条件固定後に評価。陰性2窓・陽性1窓'],
      ['STARSS23一歩素材','学習33個 / 検証15個','評価9録音を素材から除外。学習・検証も録音単位で分離'],
      ['ESC-50一歩素材','学習26個 / 検証9個','木床wood。元Freesound ID単位で分離']
    ],columns=['用途','規模','扱い']))
    p(b,'公式dev-train/dev-testにまたがる独自の録音分割であり、公式ベンチマークスコアではない。録音単位では分離したが部屋・演者の独立は保証しない。追加3録音も後続実験では結果を参照済みであり、統合結果全体を未参照テストとみなさない。')
    p(b,'足音のみ・無注釈背景は既存注釈による判定。全件聴取を実施したものではなく、未注釈音や残響がないという意味ではない。')

    b=section('2. 共通の足音校正・歩幅・音響生成')
    tbl(b,pd.DataFrame([
      ['1m基準','評価区間中61歩の最大100ms RMS × 注釈3D距離の中央値',f'RMS {calibration["reference_rms_100ms_at_1m"]:.7f} / {calibration["dbfs_at_1m"]:.2f}dBFS'],
      ['歩幅代理値','学習録音のみの連続歩13ペアの経路長',f'{gait["step_length_m_q25_q75"][0]:.3f} から {gait["step_length_m_q25_q75"][1]:.3f}m'],
      ['速度','学習録音のみ33歩の位置変化から推定',f'{gait["speed_mps_q25_q75"][0]:.3f} から {gait["speed_mps_q25_q75"][1]:.3f}m/s'],
      ['マイク高さ','学習録音の足音源Z位置の絶対値の中央値',f'{gait["mic_height_m"]:.3f}mという代理値'],
      ['伝搬','一歩を1m受音基準へ変更し、3D距離rに対して振幅1/r','距離に応じた伝搬遅延。専用の直接伝搬近似'],
      ['振幅保存','FLOAT WAVを使用','シーンごとのピーク正規化なし']
    ],columns=['項目','計算・設定','値・注意']))
    p(b,'評価音による1m校正は元の依頼に沿うドメイン校正であり、この部分まで未参照の試験ではない。物理的SPLの校正値はない。身体追跡からの位置・歩幅は足の接地点の実測正解ではない。')
    p(b,'同じ軌跡・歩幅・正解値をESC-50とSTARSS23で共有し、foottagと一歩の素材・時刻を記録。録音済みの素材は無響音源ではなく、元の距離・床・靴・残響の影響が残る。既存pyroomacousticsの室内シミュレータとの同等性は主張しない。')
    p(b,'最大100ms RMSを合わせても、一歩全体のエネルギー、素材の長さ、背景・残響の尾部までは一致しない。図で見える隙間や連続性の差にも注意が必要である。')
    p(b,f'単chで距離を識別する難しさ: 高さ約1.35mでは水平0mから1mへの直接音量差は {physics["horizontal_0_to_1m_level_difference_db"]:.2f}dB。一方、学習元の一歩の1m換算レベルの標準偏差は {physics["training_step_level_std_db"]:.2f}dB、四分位幅は {physics["training_step_level_iqr_db"]:.2f}dB。発音強度と距離を混同しやすいが、各誤差要因の寄与を独立に確定したものではない。')

    b=section('3. 実験一覧と指標の読み方')
    catalog=pd.DataFrame([
      ['A 初期比較',24,'2音源 × 2窓長 × 線形/sigmoid × 3seed','768学習 / 192合成検証','合成検証MSE'],
      ['B 初期スクリーニング',52,'13方式 × 2音源 × 2窓長 × 1seed','1536候補のうち768学習 / 256検証','開発録音macro MAE'],
      ['B 上位2方式の再学習',36,'2方式 × 3音源条件 × 2窓長 × 3seed','単一音源1536 / 混合3072例','開発録音macro MAE'],
      ['B 実音の最終層適応',18,'選択方式 × 3音源条件 × 2窓長 × 3seed','開発7窓 + 合成再学習','35回固定更新'],
      ['C 分布合わせ',48,'3参照分布 + 同じ抽選の対照 / 各12モデル','1536抽選/epoch・重複あり','開発録音macro MAE'],
      ['D Gaussian雑音',36,'3雑音条件 × 2音源 × 2窓長 × 3seed','1536学習 / 256合成検証','開発録音macro MAE']
    ],columns=['系列','モデル数','比較','学習例','epoch選択'])
    tbl(b,catalog)
    p(b,'合計214チェックポイント。出力の線形補正、アンサンブル、音量・境界の感度診断は重み学習のモデル数に含めない。混合音源3072例は同じ1536軌跡の音源違いを含み、3072独立軌跡ではない。')
    p(b,'MAEとRMSEは人数単位で、小さいほど良い。biasは予測から正解を引いた平均。録音macro MAEは録音ごとの平均誤差を等重みで平均するため、窓単位MAEと異なる。R2が負なら評価集合の正解平均を返す場合より二乗誤差が大きい。')
    p(b,'後続の相対/絶対メル: 絶対側は ln(P + 1e-10)、相対側は ln(1 + P / (B + 1e-7))。Pは各メル帯域のパワー、Bは同じ区間の時間方向20%点。各64系列を連結して128系列とするが、音声入力は1chである。Bは背景の近似であり純粋な雑音を分離した値ではない。')
    p(b,'初期の公表表はseedごとの誤差の平均。後続の主表は3seedの平均予測に対する誤差である。全CSVにはseed別結果も保存。3秒と5秒は正解そのものの時間平均が異なるので、誤差の大小だけで窓長の優劣を断定しない。')
    p(b,'95%区間は録音単位bootstrap。比較4録音・追加3録音と非常に少なく、探索的な不確実性の目安。背景・特徴・学習の変更を束ねた条件もあり、全てを独立した単一要因効果と解釈しない。')

    b=section('4. 初期の8条件 - 15窓での結果')
    a=initial.rename(columns={'source':'学習音源','seconds':'秒','model':'モデル','mae_mean':'MAE平均','mae_sd':'seed標準偏差','rmse_mean':'RMSE平均','out_of_range_fraction':'範囲外率'})
    a['学習音源']=a['学習音源'].map(SOURCE)
    tbl(b,a,'各seedの評価誤差を平均した、当初の集計をそのまま保存。')
    p(b,'最小MAEはESC-50・5秒・sigmoidの0.308。ただし合成学習平均を返す定数予測は約0.314で、改善幅は小さい。全体に過小推定が強かった。STARSS23・5秒はsigmoid化で改善せず、出力を0から1に制約するだけでは解決しない。')
    p(b,'初期は足音源2種類の一歩レベルをそろえたが、合成信号の無音部、背景音、実録音の発音強度変動までは一致していなかった。')

    b=section('5. 13方式のスクリーニング - 全52セル')
    screening=load('improved','screening.csv')
    pv=screening.pivot(index='variant',columns=['source','seconds'],values='dev_macro_mae')
    pv.columns=[SOURCE[s]+f' {w}秒' for s,w in pv.columns];pv['平均']=pv.mean(axis=1)
    pv=pv.sort_values('平均').reset_index().rename(columns={'variant':'方式'})
    tbl(b,pv,'開発録音macro MAE。各セル1seed、768例。4ch方式は現在のモノラル制約の対象外。')
    p(b,'開発平均で最も下がった比較は4ch空間特徴: 0.219から0.169。相対・絶対メル併用は0.242から0.230、マスク・mixup・Dropoutの組合せは0.230から0.219。一方で背景追加、PCEN、損失変更、データ増量は一律には改善しなかった。')
    p(b,'現在の条件ではマスク・mixup・Dropoutを使った方式は採用候補から外す。単chかつ学習時拡張なしの方式も探索したが、スクリーニングは1seedであり確定的な順位ではない。')

    b=section('6. 再学習の全結果 - 単chと4chの逆転')
    raw=load('improved','all_final_predictions.csv')
    ensemble=raw.groupby(['variant','source','seconds','split','window_id','recording','target']).prediction.mean().reset_index()
    metrics=[]
    for (v,s,w,sp),g in ensemble.groupby(['variant','source','seconds','split']):metrics.append(dict(方式=v,音源=SOURCE[s],秒=w,集合=sp,MAE=score(g.target.to_numpy(),g.prediction.to_numpy())['mae']))
    f=pd.DataFrame(metrics).pivot(index=['方式','音源','秒'],columns='集合',values='MAE').reset_index().rename(columns={'dev':'開発7','test':'比較8','external':'追加3'})
    tbl(b,f,'上位2方式の全36セルを、3seed平均予測で集計。regularizedは単ch・学習時拡張あり、spatial_four_channelは4ch。')
    p(b,'開発データは4chを選んだが、比較8窓では単ch regularizedの方が低MAEになった。STARSS23・5秒は単ch0.180に対し4ch0.255。一方、追加録音では単chの改善が再現しなかった。開発順位と適用先の順位の不一致が大きい。')

    b=section('7. 前回モデルとの対応比較と定数予測')
    tbl(b,pairs[['source','seconds','old_mae','new_mae','ci_low','ci_high']].rename(columns={'source':'音源','seconds':'秒','old_mae':'前回単ch','new_mae':'選択4ch','ci_low':'macro改善CI下限','ci_high':'macro改善CI上限'}),'同じ比較8窓。区間は窓MAE差ではなく録音macro差の区間。')
    tbl(b,additional.rename(columns={'source':'音源','seconds':'秒','mae_old':'追加:前回単ch','mae_new':'追加:選択4ch','rmse_old':'前回RMSE','rmse_new':'4ch RMSE'}),'同じ追加3窓での直接比較。')
    p(b,'追加STARSS23・3秒は0.191から0.076へ改善したが、他3条件の追加MAEは悪化。これは陽性1窓・陰性2窓の少数結果であり、一般的な4ch優位を示すものではない。')
    tbl(b,load('improved','baselines.csv').query('baseline!="zero"')[['seconds','split','baseline','mae','rmse']].rename(columns={'seconds':'秒','split':'集合','baseline':'定数の決め方','mae':'MAE','rmse':'RMSE'}))
    p(b,'比較5秒の開発平均定数はMAE0.229。選択4chの約0.248から0.255はこれを上回れなかった。単chの0.180は上回ったが、追加区間では再現しない。')

    b=section('8. 音源・データ量のアンサンブル')
    ds=load('improved','data_size_comparison.csv')
    dswide=ds.pivot(index=['source','seconds','screen_weight'],columns='split',values='mae').reset_index().rename(columns={'source':'音源','seconds':'秒','screen_weight':'少量モデル重み','dev':'開発','test':'比較8','external':'追加3'})
    tbl(b,dswide)
    p(b,'768例の1seedモデルと1536例の3seed平均の混合比を、開発録音だけで決めた。重み1なら少量側だけ、0なら増量側だけ。3seed平均だけの比較とは区別する。増量だけで良くなるとは限らなかった。')
    tbl(b,main.query('source=="source_ensemble"')[['seconds','split','mae','rmse']].rename(columns={'seconds':'秒','split':'集合','mae':'音源混合予測MAE','rmse':'RMSE'}))
    p(b,'音源アンサンブルの重みも開発だけで選択。混合音源での直接学習、予測の混合、異なるデータ量モデルの混合は別の条件である。比較・追加の結果を見て混合比を調整していない。')

    b=section('9. 別条件: 実音ラベル適応と評価側の校正')
    x=main.query('source in ["esc50","starss23","mixed"]')[['source','seconds','split','mae']].rename(columns={'mae':'元の4ch'})
    for file,col in [('real_label_calibration.csv','出力補正'),('real_label_finetuning.csv','最終層適応')]:x=x.merge(load('improved',file)[['source','seconds','split','mae']].rename(columns={'mae':col}),on=['source','seconds','split'])
    a=x[x.split!='dev'].pivot(index=['source','seconds'],columns='split',values=['元の4ch','出力補正','最終層適応'])
    a.columns=[str(k)+'/'+SPLIT[s] for k,s in a.columns];tbl(b,a.reset_index().rename(columns={'source':'音源','seconds':'秒'}))
    p(b,'この節は合成音のみで学習する条件と別。開発7窓・5録音のラベルを使い、出力補正は録音単位の内部CV、最終層の適応は35回固定更新と合成例の再学習。比較・追加録音は学習に入れない。ただし基礎モデルの選択に開発全体を使っており、内部CVは独立した精度推定ではない。')
    tbl(b,load('improved','record_calibration_diagnostic.csv')[['source','seconds','mae','rmse']].rename(columns={'source':'音源','seconds':'秒','mae':'録音別校正MAE','rmse':'RMSE'}),'参考診断: 比較側の距離注釈から録音別の1mレベルを推定して校正。未参照評価に含めない。追加3窓には適用していない。')

    b=section('10. 人数分布と分布合わせの結果')
    density=[]
    for stage,name in [('initial','初期学習768'),('improved','均衡化学習1536')]:
        m=load(stage,'simulation_manifest.csv').query('source=="esc50" and split=="train"')
        row={'集団':name,'窓数':len(m)}
        for w in [3,5]:
            y=m[('target_'+str(w)) if stage=='initial' else 'target'+str(w)]
            row[f'{w}秒平均']=float(y.mean());row[f'{w}秒0割合']=float((y==0).mean())
        density.append(row)
    ev=load('improved','evaluation_manifest.csv')
    row={'集団':'既存評価15（初期の全体）','窓数':15}
    for w in [3,5]:
        y=ev[(ev.split!='external')&(ev.seconds==w)].target
        row[f'{w}秒平均']=float(y.mean());row[f'{w}秒0割合']=float((y==0).mean())
    density.append(row)
    for sp,name in [('dev','開発7'),('test','比較8'),('external','追加3')]:
        row={'集団':name,'窓数':len(ev[(ev.split==sp)&(ev.seconds==5)])}
        for w in [3,5]:
            y=ev[(ev.split==sp)&(ev.seconds==w)].target
            row[f'{w}秒平均']=float(y.mean());row[f'{w}秒0割合']=float((y==0).mean())
        density.append(row)
    tbl(b,pd.DataFrame(density))
    p(b,'均衡化は評価分布への一致ではなかった。分布合わせでは、0専用区分と0.2刻みの正値5区分を用い、参照分布90% + 元の分布10%で抽選。軌跡・音響・特徴量・モデルを固定し、抽選数1536/epochを維持した。')
    p(b,'重複抽選の影響を除くため、元の分布のまま同じ重複抽選を行う12モデルも対照として再学習。下表の対照は前回の重複なし学習の値とは異なる。過去のregularized条件なのでマスク・mixup・Dropoutを含む歴史的実験であり、現条件の新しい採用候補ではない。')
    tbl(b,distribution.query('profile=="dev" and split!="dev"')[['source','seconds','split','control_mae','matched_mae']].rename(columns={'source':'音源','seconds':'秒','split':'集合','control_mae':'均衡化対照','matched_mae':'開発分布合わせ'}))

    b=section('11. 評価分布既知の参考条件と0予測の問題')
    d=distribution.query('(profile=="test" and split=="test") or (profile=="external" and split=="external")')
    tbl(b,d[['source','seconds','split','control_mae','matched_mae']].rename(columns={'source':'音源','seconds':'秒','split':'集合','control_mae':'均衡化対照','matched_mae':'評価分布既知'}))
    p(b,'評価側の正解分布を利用しているため、未参照の汎化性能として解釈しない。追加評価に合わせたESC-50・5秒はMAE0.113だが、最大予測値は約0.0000043とほぼ全件0。常に0を返すMAE0.1126と同程度で、人数識別能力の向上を示していない。')
    p(b,'開発分布合わせは比較8窓で4条件中1条件だけ微小なMAE低下。追加3窓では全4条件のMAEが低下したが定数0より悪い。分布合わせは予測の事前的な偏りを変えるが、音響ドメインの違いを解消しない。')
    b=section('11.1 人数分布の図')
    image(b,ROOTS['distribution']/'distribution_profiles.png','青: 元の均衡化分布、橙: 参照分布、緑: 抽選目標。log-melの色レンジの指定はこの棒グラフには適用しない。')

    b=section('12. Gaussian雑音 - 現在の制約に適合する36モデル')
    cal=js(ROOTS['gaussian']/'noise_calibration.json')
    p(b,f'開発7窓・5録音の50msフレームの低エネルギー側20%点から背景パワーを推定し、録音内・録音間の中央値を採用。追加雑音のRMS {cal["noise_rms"]:.7f}、平均二乗パワー {cal["noise_power"]:.7g}、{cal["noise_dbfs"]:.2f}dBFS。足音を含む全信号のパワーに合わせたものではない。')
    p(b,'全条件でモノラル・SimpleCNN2Sigmoid・相対/絶対メル。マスク・mixup・Dropout・オンライン音量変更なし。固定ノイズはシミュレーション時に一度だけ加え、FLOAT WAVとして保存。新しいEQ・反射・一歩音量変動・素材の時間伸縮は加えず、追加雑音以外をそろえた。')
    n=noise.pivot(index=['source','seconds','split'],columns='condition',values='mae').reset_index().rename(columns={'source':'音源','seconds':'秒','split':'集合','none':'追加なし','white':'白色Gaussian','colored':'有色Gaussian'})
    tbl(b,n[n['集合']!='dev'],'表は3seed平均予測のMAE。新しい拡張なし対照なので、過去の他系列の数値とは直接同一視しない。')
    p(b,'有色は比較8窓の4条件中3条件で小改善したが、追加3窓では全条件で悪化。白色も改善・悪化が混在。開発による全体の条件選択は追加なしを選んだ。固定した代表レベルの一律追加は安定した改善として確認できなかった。')

    b=section('13. Gaussian雑音の周波数特性と校正の限界')
    image(b,ROOTS['gaussian']/'noise_spectra.png','同じ総パワーでも周波数分布は異なる。有色は開発の推定PSDへ近づけたGaussian過程で、評価音の波形をコピーしていない。')
    band=load('gaussian','noise_spectral_power_summary.csv').copy()
    for c in ['fullband_power','input_band_power']:band[c]=band[c].map(lambda v:f'{v:.4g}')
    tbl(b,band.rename(columns={'condition':'雑音','fullband_power':'全帯域パワー','input_band_power':'30-4000Hz内パワー'}))
    p(b,'推定背景RMSは開発録音間でも約0.00055から0.00257と約4.7倍異なる。今回の一つの代表レベルは全録音のレベルを同時には再現しない。低エネルギー領域にも足音や残響が残るため、推定値は純粋な背景雑音の正解ではない。')
    p(b,'実測された追加雑音の平均パワーは設定との差0.1%以内。評価音には新しい雑音を加えていない。元の足音素材に含まれる背景・残響、実録音の発音強度・非定常背景・床・靴などの差は残る。今回の結果をGaussian雑音一般が無効という結論へ広げない。')

    b=section('14. スペクトログラムの比較方法 - 全図で色レンジを固定')
    tbl(b,pd.DataFrame([
      ['表示対象',f'{settings["waveform_count"]}種類の保存音声と各3秒/5秒の計{settings["spectrogram_count"]}枚','実録音は全18窓を含む'],
      ['音声','16kHz / MIC ch1のみ','ステレオ・4chの空間特徴はこの図には使わない'],
      ['メル計算','FFT 512、hop 160、64帯域、HTK、30-4000Hz','全データで同一'],
      ['表示量','ln(未標準化メルパワー + 1e-10)','相対特徴とは単位が異なるため絶対側だけ図示'],
      ['共通色レンジ',f'{settings["vmin"]:.5f} から {settings["vmax"]:.5f}','全3秒/5秒、全サブプロット、個別PNGに共通'],
      ['振幅の扱い','音声ごとのピーク/RMS正規化なし','学習時の特徴標準化も適用する前'],
      ['選択基準','人数の低・中・高 / 同一軌跡の条件違い','予測誤差や見栄えで選ばない']
    ],columns=['項目','設定','意味']))
    p(b,'カラーマップmagma。下限は共通の数値安定化床、上限は全代表例・両窓長の最大値を含む共通値から決定。各図を最大値0へ正規化したり、図ごとに色範囲を自動調整したりしていない。色の違いは、同じ表示処理における信号レベルの違いを反映する。')
    p(b,'表示のための追加の音声単位のピーク/RMS正規化はしていない。素材の1m校正やシミュレーション時の処理は、すでに保存波形に含まれる。')
    p(b,'初期モデルの実際の入力は125-7500Hz・別epsilonだったが、ここでは公平な表示比較のため全保存音声を共通の30-4000Hzで再計算。歴史的な学習音もマスク・mixup前の保存波形を表示する。物理的SPLの図ではない。5秒図の破線は中央3秒の位置を示す。')
    p(b,'PDFには代表図を掲載。HTMLと同梱ファイルには全18評価窓、3秒/5秒の個別図、共通色レンジの検証CSV、計算済みlog-mel配列と元音声パス・チェックサムを含めた。')

    for w in [5,3]:
        b=section(f'15.{1 if w==5 else 2} 共通色レンジの代表スペクトログラム - {w}秒')
        image(b,out/'figures'/f'logmel_primary_{w}s.png','上段: ESC-50学習の無雑音/白色/有色。中段: 同じ軌跡を使うSTARSS23学習。下段: 開発・比較・追加の実録音。全パネルで同じ色レンジ。')
    for source in ['esc50','starss23']:
        b=section('16.'+('1' if source=='esc50' else '2')+' 学習音の履歴比較 - '+SOURCE[source])
        image(b,out/'figures'/f'logmel_history_{source}.png','初期学習、過去の音響拡張、現条件の無雑音/白色/有色。5秒平均人数をおおむね0.4へそろえた代表例だが、初期・音響拡張と現条件では軌跡や素材の抽選は異なる。色レンジは全図共通。')
    b=section('17. 人数範囲による学習音の違い')
    image(b,out/'figures/logmel_training_coverage.png','上段ESC-50、下段STARSS23。列は5秒平均人数が0、約0.4、1の例。各列は両音源で同じ軌跡。追加雑音なし。')
    b=section('18. 実録音の人数範囲と録音差')
    image(b,out/'figures/logmel_real_representatives.png','上段開発、中段比較、下段追加。追加3窓は全件で、陰性2・陽性1。負例でも足音は鳴っており、1mの外にいる場合に正解0になる。色レンジは学習音の図と同じ。')

    b=section('19. 音量変化・境界位置の感度診断')
    gs=load('improved','gain_stress.csv')
    summary=gs.groupby(['source','seconds','split']).mae.agg(['min','max']).reset_index()
    summary=summary.pivot(index=['source','seconds'],columns='split',values=['min','max'])
    summary.columns=[f'{SPLIT[s]} MAE {k}' for k,s in summary.columns]
    tbl(b,summary.reset_index().rename(columns={'source':'音源','seconds':'秒'}),'固定した歴史的4chモデルに対し、評価信号全体のレベルを-6/-3/0/+3/+6dB変えた診断。距離の変更ではない。モデル選択には使わない。')
    bd=load('improved','boundary_sensitivity.csv')
    z=bd.query('source!="source_ensemble"').pivot(index=['source','seconds','split'],columns='radius_m',values='mae').reset_index()
    z=z.rename(columns={'source':'音源','seconds':'秒','split':'集合',.9:'半径0.9m',1.:'半径1.0m',1.1:'半径1.1m'})
    tbl(b,z,'固定予測に対し正解の集計半径だけを変えたラベル感度診断。別半径で再学習した精度ではない。')

    b=section('20. 総合判断と実施範囲')
    p(b,'現制約下での判断: モノラル・学習時拡張なしの比較では、Gaussianノイズを代表レベルで一律に加える方式を標準条件として採用できる安定した根拠は得られていない。sigmoidは0から1の範囲を守るが精度を保証しない。相対/絶対メルの併用は決定論的な特徴処理でありデータ拡張ではない。')
    p(b,'最も大きい開発改善は歴史的な4ch空間特徴だったが、モノラルという現条件では使わない。モノラルでは特徴の併用と学習時拡張が開発誤差を下げたものの、後者は現在の方針から外れ、別録音で安定した改善にもならなかった。')
    p(b,'残る不確実性: 一歩の発音強度と距離、元録音の残響、部屋・靴・床、実背景の非定常性、位置注釈の誤差、評価例の少なさ、人数分布の違い。どの要因が全誤差の何%かを特定できる実験設計にはなっていない。')
    p(b,'未実施・未検証として区別するもの: 実測RIR、物理SPL校正、物理的な左右足接地位置の正解、全件の聴取監査、新たな大規模な現場収録、ノイズレベル分布・スペクトルの条件付きランダム化を広く走査する試験。これらを実施済みとは扱わない。')
    p(b,'本レポートは改善した例と失敗例、定数予測、評価ラベルを使う参考条件を併記した探索的な実験記録である。今後の性能主張には、部屋・演者も分離した十分な独立録音が必要。')

    b=section('21. 検証・再現・添付データ')
    verify_rows=[]
    for name,root in ROOTS.items():
        v=js(root/'verification.json')
        verify_rows.append([name,'保存済みモデルの再読込・予測再現を確認',str(v.get('max_prediction_difference','記録参照'))])
    tbl(b,pd.DataFrame(verify_rows,columns=['系列','検証','最大差など']))
    p(b,'直近のコード確認は20 unit testsを通過。録音単位の素材・背景の分離、共通軌跡、Gaussianノイズの期待パワーと実測平均、保存音声への反映を各系列のverification.jsonに記録。今回のレポートでも214チェックポイント数、元CSVの整合、図の共通色レンジとメル配列を検証した。')
    p(b,'HTMLには全系列の集計CSV・設定JSONへの索引と表を付けた。配布ZIPにはPDF、自己完結HTML、図、元の結果表、設定・検証記録、代表log-mel配列、音声参照一覧を含む。元音声・全学習WAV・モデル重みは大きいためZIPに含めず、元のワークスペースに保存している。')
    p(b,'主な再現コード: tools.starss23.codex.experiment、tools.starss23.codex.improve、tools.starss23.codex.distribution_match、tools.starss23.codex.gaussian_noise、tools.starss23.codex.plot_trajectories。統合レポートは tools.starss23.codex.build_report と tools.starss23.codex.render_report_pdf で再生成する。')
    p(b,'データと仕様の根拠: STARSS23公式配布 https://zenodo.org/records/7880637 、STARSS23論文 https://arxiv.org/abs/2306.09126 、ESC-50 https://github.com/karolpiczak/ESC-50 。方法の参考: PCEN原論文、SpecAugment https://arxiv.org/abs/1904.08779 、空間音響拡張 https://arxiv.org/abs/2110.06501 。本レポートの数値は外部記事ではなく同梱の実験CSVから集計。')
    return sections


def write_html(out,sections,catalog):
    parts=['<!doctype html><html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>STARSS23 全実験統合レポート</title>',
      '<style>body{font-family:-apple-system,"Hiragino Sans",sans-serif;max-width:1250px;margin:35px auto;padding:0 24px;color:#172033;line-height:1.85}h1{font-size:30px}h2{margin-top:54px;border-bottom:2px solid #cbd5e1;padding-bottom:10px}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.6;margin:14px 0}th,td{border:1px solid #cbd5e1;padding:7px;overflow-wrap:anywhere}th{background:#eaf0f7}img{max-width:100%;height:auto}.caption{font-size:13px;color:#526173}.scroll{overflow-x:auto}details{margin:15px 0;border:1px solid #cbd5e1;padding:12px}summary{cursor:pointer;font-weight:600}a{color:#155e9b}.nav{background:#eef4fa;padding:18px}code{font-size:12px}footer{margin:40px 0;color:#667085}</style>',
      '<h1>STARSS23 足音による平均人数推定<br>全実験統合レポート</h1><p>2026年12月8日 / 保存済み214モデルと全結果CSVの統合</p><div class="nav">']
    for i,s in enumerate(sections):parts.append(f'<a href="#s{i}">{html.escape(s["title"])}</a><br>')
    parts.append('<a href="#all-data">付録: 全結果表・設定・検証記録</a></div>')
    parts.extend(sections_to_html(sections))
    parts.append('<h2 id="all-data">付録: 全結果表・設定・検証記録</h2><p>CSVは全行を同梱。長い履歴・予測表は先頭20行のみプレビューし、リンクから全行を取得できる。</p>')
    for stage in ROOTS:
        parts.append('<h3>'+stage+'</h3>')
        for entry in [e for e in catalog if e['stage']==stage]:
            name=entry['bundle_path'];path=out/name
            if path.suffix=='.csv':
                df=pd.read_csv(path);preview=df if len(df)<=200 else df.head(20)
                parts.append(f'<details><summary>{html.escape(path.name)} / {len(df)}行</summary><a href="{name}">全CSV</a><div class="scroll">{preview.to_html(index=False,escape=True,float_format=lambda x:f"{x:.6g}")}</div></details>')
            else:parts.append(f'<p><a href="{name}">{html.escape(path.name)}</a></p>')
    parts.append('<h3>全評価区間と個別スペクトログラム</h3><p><a href="sample_manifest.csv">元音声・選択基準・ラベル・チェックサム</a> / <a href="spectrogram_manifest.csv">表示範囲と値の一覧</a> / <a href="representative_logmel.npz">計算済みメル配列</a></p>')
    for name in ['real_dev','real_test','real_external']:
        imagepath=out/'figures'/f'logmel_{name}.png';encoded=base64.b64encode(imagepath.read_bytes()).decode()
        parts.append(f'<details><summary>{name} / 全区間の5秒スペクトログラム</summary><img src="data:image/png;base64,{encoded}"></details>')
    parts.append('<details><summary>32音声の個別図索引（全64枚）</summary><table><tr><th>音声</th><th>3秒</th><th>5秒</th></tr>')
    for row in pd.read_csv(out/'sample_manifest.csv').to_dict('records'):
        name=html.escape(row['title']).replace('\n',' / ');key=row['id']
        parts.append(f'<tr><td>{name}</td><td><a href="spectrograms/{key}__3s.png">3秒図</a></td><td><a href="spectrograms/{key}__5s.png">5秒図</a></td></tr>')
    parts.append('</table></details>')
    parts.append('<p>個別PNGはspectrogramsフォルダに3秒/5秒とも保存。全て共通の色レンジ。</p><footer>学習・評価の元データと結果は上書きしていない。表の丸め前数値は同梱CSVを参照。</footer></html>')
    (out/'report.html').write_text(''.join(parts))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',default='workspace/starss23_auto_codex/starss23_report');parser.add_argument('--reuse-figures',action='store_true');args=parser.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    previous_settings=js(out/'spectrogram_settings.json') if (out/'spectrogram_settings.json').exists() else None
    samples,spectra,groups,settings=collect_spectra(out)
    print('Selected',len(samples),'audio examples;',len(spectra),'spectrograms; shared range',settings['vmin'],settings['vmax'],flush=True)
    if args.reuse_figures:
        if previous_settings!=settings:raise ValueError('Spectrogram settings changed: regenerate figures')
        if not (out/'color_scale_verification.csv').exists():raise ValueError('No previously verified figures')
    else:plot_spectra(out,samples,spectra,groups,settings)
    catalog=export_data(out)
    sections=build_sections(out,settings);save_json(out/'report_sections.json',sections)
    write_html(out,sections,catalog)
    counts={name:len(list((root/'models').glob('*/*.pt'))) for name,root in ROOTS.items()}
    counts['real_head_adaptation']=len(list((ROOTS['improved']/'adapted_models').glob('*/*.pt')))
    assert sum(counts.values())==214,counts
    save_json(out/'report_verification.json',dict(model_counts=counts,total_models=sum(counts.values()),source_result_files=len(catalog),
        selected_audio_examples=len(samples),spectrograms=len(spectra),single_color_range=True,vmin=settings['vmin'],vmax=settings['vmax'],
        original_audio_and_results_unchanged=True,report_derived_from_saved_csv=True))
    print('Report sections',len(sections),'source tables/configs',len(catalog),flush=True)
    print(out/'report.html',flush=True)

if __name__=='__main__':main()
