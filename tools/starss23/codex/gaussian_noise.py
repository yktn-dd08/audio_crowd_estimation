"""Generate fixed Gaussian background noise at a development-recording noise-floor level.

No training-time augmentation, no dropout, no evaluation waveform as a noise source.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.signal as signal
import soundfile as sf
import torch
from tools.starss23.codex.experiment import FS, dump, read_audio, simulate, occupancy, score
from tools.starss23.codex.improve import balanced_scenes, evaluation_sets, crop_feature, fit_one, model_for, macro_mae
from tools.common.noise import quiet_statistics, gaussian_filter, noise_pair
from tools.common.stats import bootstrap_means

CONDITIONS=['none','white','colored']



def prepare_evaluation(config,base,out):
    # evaluation_sets writes its manifest to the supplied output only.
    link=out/'additional_audio'
    if not link.exists():link.symlink_to((base/'additional_audio').resolve(),target_is_directory=True)
    items=evaluation_sets(config,out)
    for item in items:item['y']=item['y'][0]  # Only MIC channel 1 is used throughout.
    calibration=[];spectra=[]
    for item in items:
        stats,f,psd=quiet_statistics(item['y'])
        calibration.append(dict(window_id=item['id'],recording=item['recording'],split=item['split'],**stats))
        spectra.append(dict(recording=item['recording'],split=item['split'],psd=psd))
    table=pd.DataFrame(calibration)
    table['noise_dbfs']=10*np.log10(table.noise_power)
    table['total_rms']=np.sqrt(table.total_power)
    table.to_csv(out/'noise_estimates_all_windows.csv',index=False)
    # Equal recording weight: one recording with many windows must not dominate the calibration.
    dev=table[table.split=='dev'].groupby('recording').noise_power.median()
    power=float(dev.median())
    per_record=[]
    for rec in sorted(dev.index):
        per_record.append(np.median(np.stack([s['psd'] for s in spectra if s['split']=='dev' and s['recording']==rec]),axis=0))
    target_psd=np.median(np.stack(per_record),axis=0)
    target_psd*=power/np.trapezoid(target_psd,f)
    h=gaussian_filter(f,target_psd,power)
    np.savez(out/'noise_filter.npz',frequency=f,target_psd=target_psd,h=h)
    summary=dict(noise_power=power,noise_rms=float(np.sqrt(power)),noise_dbfs=float(10*np.log10(power)),
        noise_calibration_recordings=sorted(dev.index),noise_calibration_windows=int((table.split=='dev').sum()),
        estimator='20th percentile of 50ms demeaned frame power; median within recording, then median across development recordings',
        color_estimator='Periodograms of lower-energy frames, median within/across development recordings; rescaled to the same integrated power',
        caveat='Low-energy frames may still contain reverberant footsteps or unannotated sound; this is an estimated background floor, not isolated-noise ground truth',
        noise_level_policy='One fixed global representative level; no per-test-recording or additional-recording calibration',
        reference_footstep_rms_100ms_at_1m=json.loads((base/'setup/calibration.json').read_text())['reference_rms_100ms_at_1m'])
    dump(out/'noise_calibration.json',summary)
    variants={c:dict(name='gaussian_'+c,kind=c,feature='robust',model='sigmoid',loss='mse',augment=False) for c in CONDITIONS}
    features=out/'features';features.mkdir(exist_ok=True)
    for split in ('dev','test','external'):
        subset=[i for i in items if i['split']==split]
        for w in (3,5):
            y=np.array([occupancy(i['t'],i['xy'],(5-w)/2,(5+w)/2) for i in subset],np.float32)
            x=np.stack([crop_feature(i['y'],w,'robust') for i in subset])
            np.savez_compressed(features/f'real_{split}_{w}_robust.npz',x=x,y=y,
                recording=np.array([i['recording'] for i in subset]),window_id=np.array([i['id'] for i in subset]))
    return power,h,variants


def generate(config,base,out):
    power,h,variants=prepare_evaluation(config,base,out)
    source_table=pd.read_csv(base/'setup/source_split.csv')
    bank={}
    for (source,split),g in source_table.groupby(['source','split']):
        bank[source,split]=[dict(y=read_audio(r.normalized_path),tag=r.foot_tag,path=r.normalized_path,
                                 original_sha256=r.sha256) for r in g.itertuples()]
    gait=json.loads((base/'setup/gait.json').read_text())
    previous=pd.read_csv(base/'simulation_manifest.csv')
    rows=[];noise_rows=[]
    for split,count in [('train',config['improved_train_scenes']),('valid',config['improved_valid_scenes'])]:
        scenes=balanced_scenes(np.random.default_rng(1800+(split=='valid')),count,gait)
        old=previous[(previous.source=='esc50')&(previous.split==split)].sort_values('scene_id')
        np.testing.assert_allclose([s['target5'] for s in scenes],old.target5,atol=1e-12)
        for source in ('esc50','starss23'):
            rng=np.random.default_rng(31000+(split=='valid'))
            store={(c,w):[] for c in CONDITIONS for w in (3,5)}
            targets={3:[],5:[]};frame_targets={3:[],5:[]}
            for i,scene in enumerate(scenes):
                clean,tag,events=simulate(scene,bank[source,split],gait['mic_height_m'],rng)
                nrng=np.random.default_rng(60000+i+(100000 if split=='valid' else 0))
                white,colored=noise_pair(nrng,5*FS,power,h)
                audio=dict(none=clean,white=clean+white,colored=clean+colored)
                for c,y in audio.items():
                    folder=out/'audio'/source/split/f'{i:04d}';folder.mkdir(parents=True,exist_ok=True)
                    sf.write(folder/f'{c}.wav',y,FS,subtype='FLOAT')
                    for w in (3,5):store[c,w].append(crop_feature(y,w,'robust'))
                for c,n in [('white',white),('colored',colored)]:
                    noise_rows.append(dict(source=source,split=split,scene_id=i,condition=c,
                        expected_noise_power=power,actual_noise_power=float(np.mean(n.astype(float)**2))))
                for w in (3,5):
                    targets[w].append(scene['target'+str(w)])
                    ts=np.arange(w*100+1)/100+(5-w)/2
                    xy=np.c_[np.interp(ts,scene['t'],scene['xy'][:,0]),np.interp(ts,scene['t'],scene['xy'][:,1])]
                    frame_targets[w].append((np.linalg.norm(xy,axis=1)<=1).astype(np.float32))
                rows.append(dict(source=source,split=split,scene_id=i,foot_tag=tag,foot_step=scene['foot_step'],speed=scene['speed'],
                                 target3=scene['target3'],target5=scene['target5']))
                # Save coordinates and per-step provenance for every generated scene.
                folder=out/'audio'/source/split/f'{i:04d}'
                pd.DataFrame(dict(t=scene['t'],x=scene['xy'][:,0],y=scene['xy'][:,1])).to_csv(folder/'trajectory.csv',index=False)
                dump(folder/'footstep_info.json',events)
                if (i+1)%384==0:print('generated',source,split,i+1,'/',count,flush=True)
            for (condition,w),x in store.items():
                np.savez_compressed(out/'features'/f'{source}_{split}_{w}_{condition}_robust.npz',x=np.stack(x),
                    y=np.asarray(targets[w],np.float32),frame_y=np.stack(frame_targets[w]))
            del store
    pd.DataFrame(rows).to_csv(out/'simulation_manifest.csv',index=False)
    pd.DataFrame(noise_rows).to_csv(out/'noise_power_verification.csv',index=False)
    dump(out/'dataset_complete.json',dict(config=config,conditions=CONDITIONS,
         no_online_augmentation=True,no_dropout=True,monochannel=True))
    return variants


def evaluate(base,out,training):
    rows=[]
    for item in training.to_dict('records'):
        c=torch.load(item['checkpoint'],map_location='cpu',weights_only=True)
        model=model_for(c['params'],c['variant']);model.load_state_dict(c['state_dict']);model.eval()
        assert not c['variant']['augment'] and 'gain_db' not in c['variant']
        for split in ('dev','test','external'):
            with np.load(out/'features'/f'real_{split}_{item["seconds"]}_robust.npz') as d:
                x=(torch.from_numpy(d['x'])-c['mean'])/c['std']
                with torch.no_grad():p=model(x).numpy().ravel()
                for wid,rec,y,pred in zip(d['window_id'],d['recording'],d['y'],p):
                    rows.append(dict(condition=item['condition'],source=item['source'],seconds=item['seconds'],seed=item['seed'],split=split,
                        window_id=wid,recording=rec,target=float(y),prediction=float(pred)))
    raw=pd.DataFrame(rows);raw.to_csv(out/'predictions_per_seed.csv',index=False)
    seed_metrics=[]
    for (c,s,w,seed,sp),g in raw.groupby(['condition','source','seconds','seed','split']):
        seed_metrics.append(dict(condition=c,source=s,seconds=w,seed=seed,split=sp,**score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(seed_metrics).to_csv(out/'metrics_per_seed.csv',index=False)
    p=raw.groupby(['condition','source','seconds','split','window_id','recording','target']).prediction.mean().reset_index()
    p.to_csv(out/'predictions.csv',index=False)
    metrics=[]
    for (c,s,w,sp),g in p.groupby(['condition','source','seconds','split']):
        metrics.append(dict(condition=c,source=s,seconds=w,split=sp,n=len(g),prediction_mean=float(g.prediction.mean()),
            recording_macro_mae=macro_mae(g.target,g.prediction,g.recording),**score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(metrics).to_csv(out/'comparison.csv',index=False)
    paired=[];rng=np.random.default_rng(12)
    for (c,s,w,sp),g in p[p.condition!='none'].groupby(['condition','source','seconds','split']):
        control=p[(p.condition=='none')&(p.source==s)&(p.seconds==w)&(p.split==sp)]
        a=g.merge(control,on=['window_id','recording'],suffixes=('_noise','_clean'))
        assert np.allclose(a.target_noise,a.target_clean,atol=1e-7)
        delta=abs(a.prediction_clean-a.target_clean)-abs(a.prediction_noise-a.target_noise)
        values=pd.DataFrame(dict(recording=a.recording,gain=delta)).groupby('recording').gain.mean().to_numpy()
        boot=bootstrap_means(values,2000,rng)
        paired.append(dict(condition=c,source=s,seconds=w,split=sp,
            clean_mae=float(abs(a.prediction_clean-a.target_clean).mean()),noise_mae=float(abs(a.prediction_noise-a.target_noise).mean()),
            macro_gain=float(values.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    pd.DataFrame(paired).to_csv(out/'paired_comparison.csv',index=False)
    # A constant based only on development labels is an essential comparator.
    baselines=[]
    for w in (3,5):
        d=p[(p.condition=='none')&(p.source=='esc50')&(p.seconds==w)&(p.split=='dev')]
        for sp in ('test','external'):
            g=p[(p.condition=='none')&(p.source=='esc50')&(p.seconds==w)&(p.split==sp)]
            for name,value in [('zero',0.),('dev_mean',float(d.target.mean())),('dev_median',float(d.target.median()))]:
                baselines.append(dict(seconds=w,split=sp,baseline=name,value=value,**score(g.target.to_numpy(),np.full(len(g),value))))
    pd.DataFrame(baselines).to_csv(out/'constant_baselines.csv',index=False)
    rank=pd.DataFrame(metrics).query('split=="dev"').groupby('condition').recording_macro_mae.mean().sort_values()
    dump(out/'development_selection.json',dict(condition=rank.index[0],ranking=rank.to_dict(),
        rule='One condition for all sources/durations, development recording-macro MAE only; test/additional scores not used'))


def report(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    calibration=json.loads((out/'noise_calibration.json').read_text())
    with np.load(out/'noise_filter.npz') as d:f,psd,h=d['frequency'],d['target_psd'],d['h']
    wf,H=signal.freqz(h,worN=2048,fs=FS)
    fig,ax=plt.subplots(figsize=(10,4))
    ax.semilogx(f[1:],10*np.log10(psd[1:]+1e-25),label='Estimated development background')
    ax.semilogx(f[1:],np.full(len(f)-1,10*np.log10(2*calibration['noise_power']/FS)),label='White Gaussian, same total power')
    ax.semilogx(wf[1:],10*np.log10(2*abs(H[1:])**2/FS+1e-25),label='Colored Gaussian, same total power')
    ax.set_xlim(20,8000);ax.set_xlabel('Frequency [Hz]');ax.set_ylabel('PSD [digital amplitude squared / Hz, dB]')
    ax.grid(alpha=.3);ax.legend();fig.tight_layout();fig.savefig(out/'noise_spectra.png',dpi=160);plt.close(fig)
    def table(file,query=None):
        d=pd.read_csv(out/file)
        if query:d=d.query(query)
        return d.drop(columns=['checkpoint','name'],errors='ignore').to_html(index=False,float_format=lambda v:f'{v:.5f}')
    spectral_summary=''
    if (out/'noise_spectral_power_summary.csv').exists():
        spectral_summary='<h2>入力帯域内の雑音パワー</h2>'+pd.read_csv(out/'noise_spectral_power_summary.csv').to_html(index=False,float_format=lambda v:f'{v:.4g}')
    prediction_rows=[]
    predictions=pd.read_csv(out/'predictions.csv')
    for (c,s,w,sp),g in predictions.groupby(['condition','source','seconds','split']):
        prediction_rows.append(dict(condition=c,source=s,seconds=w,split=sp,target_mean=float(g.target.mean()),
            prediction_mean=float(g.prediction.mean()),prediction_std=float(g.prediction.std(ddof=0)),
            prediction_max=float(g.prediction.max()),near_zero_fraction=float((g.prediction<.01).mean())))
    diagnostic=pd.DataFrame(prediction_rows);diagnostic.to_csv(out/'prediction_diagnostics.csv',index=False)
    pairs=pd.read_csv(out/'paired_comparison.csv')
    conclusions=[]
    for c in ('white','colored'):
        for sp in ('test','external'):
            q=pairs[(pairs.condition==c)&(pairs.split==sp)]
            conclusions.append(f'{c} / {sp}: {(q.noise_mae<q.clean_mae).sum()}/4条件でMAE低下')
    summary='、'.join(conclusions)
    collapsed=diagnostic[(diagnostic.split!='dev')&(diagnostic.prediction_max<.01)]
    collapse_note=''
    if len(collapsed):
        collapse_note='<h2>ほぼ0予測になった条件</h2><p>以下は最大予測値が0.01未満。MAE低下を人数識別能力の向上と解釈しない。</p>'+collapsed.to_html(index=False,float_format=lambda v:f'{v:.6g}')
    html=f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>ガウシアンノイズの比較</title>
<style>body{{font:16px sans-serif;max-width:1350px;margin:35px auto;line-height:1.7}}table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #bbb;padding:6px}}img{{max-width:100%}}</style>
<h1>評価音に近いパワーのガウシアンノイズを加えた比較</h1>
<p>{summary}。条件数の集計は記述的なもので、優劣や一般化の確定ではない。</p>
<p>モノラル・SimpleCNN2Sigmoid・3秒／5秒・ESC-50／STARSS23。3条件×2音源×2窓長×3seedの36モデル。
全条件で学習時マスク、mixup、Dropout、特徴量上の音量変更なし。相対・絶対メル特徴を固定し、人数分布も同じ1536軌跡で固定。
モデルのepoch選択は開発録音だけ、最大60 epoch。表は3seed平均予測のMAE。</p>
<h2>雑音の推定</h2><p>開発7窓・5録音の50msフレームについて、低エネルギー側20%点を背景パワーと推定。
録音内・録音間の中央値から、RMS {calibration['noise_rms']:.7f}、平均二乗パワー {calibration['noise_power']:.7g}、
{calibration['noise_dbfs']:.2f}dBFSを設定した。比較8窓と追加3窓から雑音条件は決めない。</p>
<p>足音を含む音声全体のパワーには合わせない。弱い足音・残響が低エネルギーフレームにも残るため、純粋な雑音の正解値ではなく推定値。
全体のdBFSは音圧SPLではない。1m足音の校正は、元の依頼に従い既存評価音から算出済みの共通値を維持する。</p>
<img src="noise_spectra.png">
{spectral_summary}
<h2>比較用8区間</h2>{table('comparison.csv','split=="test"')}
<h2>追加3区間</h2>{table('comparison.csv','split=="external"')}
<h2>雑音なしからの変化</h2>{table('paired_comparison.csv','split!="dev"')}
<p>macro_gainは雑音なし誤差−雑音あり誤差で正値が改善。95%区間は録音単位bootstrap。少数の既存データによる探索的結果。</p>
<h2>定数予測</h2>{table('constant_baselines.csv')}
{collapse_note}
<h2>全区間の推定背景レベル</h2>{table('noise_estimates_all_windows.csv')}
<p>比較用・追加評価の背景推定値は診断用に表示するだけで、生成条件には使わない。</p>
<h2>制約</h2><p>白色雑音は総パワーが同じでも、実録音と周波数分布が異なる。
有色ガウシアン雑音は推定PSDに近づけた線形フィルタ出力であり、実録の背景波形は学習へコピーしない。
評価音に追加ノイズを加える処理はしない。学習音声はシミュレーション時に一度生成・保存し、学習中に変更しない。
追加雑音の期待パワーを一致させており、足音を含む合成音全体のパワーを実録音全体へ一致させる条件ではない。
一歩素材に元から含まれる雑音・残響は残る。今回の反射は素材由来のものだけで、新しい室内反射・EQ・歩ごとの音量変動は加えていない。
比較用録音は以前の実験で参照済み。追加評価も3窓・陽性1例だけで、部屋・演者の独立は保証しない。</p>
<h2>学習記録</h2>{table('training.csv')}</html>'''
    (out/'report_ja.html').write_text(html)


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',default='workspace/starss23_auto_codex/starss23_improved');p.add_argument('--out',default='workspace/starss23_auto_codex/starss23_gaussian_noise');p.add_argument('--stage',choices=['all','data','train','report'],default='all')
    a=p.parse_args();base,out=Path(a.base),Path(a.out);out.mkdir(parents=True,exist_ok=True)
    config=json.loads((base/'config.json').read_text());torch.set_num_threads(config.get('cpu_threads',4))
    experiment=dict(base=str(base),conditions=CONDITIONS,model='SimpleCNN2Sigmoid',features='relative_and_absolute_mel',
        train_scenes=config['improved_train_scenes'],valid_scenes=config['improved_valid_scenes'],seeds=[0,1,2],epochs=60,
        online_augmentation=False,dropout=False,noise_estimator='development-only quiet-frame power',feature_normalization='training-only per condition')
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=experiment:raise ValueError('Use a new output directory for different settings')
    dump(out/'config.json',experiment)
    variants={c:dict(name='gaussian_'+c,kind=c,feature='robust',model='sigmoid',loss='mse',augment=False) for c in CONDITIONS}
    if a.stage in ('all','data') and not (out/'dataset_complete.json').exists():generate(config,base,out)
    if a.stage in ('all','train'):
        results=[]
        for condition in CONDITIONS:
            for source in ('esc50','starss23'):
                for w in (3,5):
                    for seed in (0,1,2):
                        row=fit_one(config,out,source,w,variants[condition],seed,'gaussian',60,None)
                        row['condition']=condition;results.append(row)
                        pd.DataFrame(results).to_csv(out/'training.csv',index=False)
        evaluate(base,out,pd.DataFrame(results));report(out)
    if a.stage=='report':report(out)

if __name__=='__main__':main()
