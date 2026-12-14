"""Match the target-count distribution by resampling fixed synthetic training scenes."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tools.starss23.codex.experiment import dump, score
from tools.starss23.codex.improve import fit_one, model_for, macro_mae, VARIANTS

from tools.common.stats import BIN_LABELS, label_bins, make_profile
from tools.common.stats import bootstrap_means



def run(base,out):
    config=json.loads((base/'config.json').read_text())
    torch.set_num_threads(config.get('cpu_threads',4))
    out.mkdir(parents=True,exist_ok=True)
    feature_link=out/'features'
    if not feature_link.exists():feature_link.symlink_to((base/'features').resolve(),target_is_directory=True)
    variant=next(v for v in VARIANTS if v['name']=='regularized')
    experiment=dict(base_root=str(base),method='fixed synthetic scenes, class-stratified sampling with replacement',
        variant=variant,source_conditions=['esc50','starss23'],durations=[3,5],seeds=[0,1,2],
        reference_profiles=['dev','test','external'],smoothing=.1,epochs=60,
        normalizer='Unchanged: fitted to all original balanced synthetic scenes',
        checkpoint_selection='Unchanged: development recording-macro MAE',
        epoch_draws=1536,reference_only=['test','external'],
        label_scope='Average active annotated walkers within horizontal 1m',
        caveat='No evaluation waveform is a training template; reference-only policies use evaluation target histograms. All evaluation audio has already been examined in earlier experiments.')
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=experiment:
        raise ValueError('Configuration changed; choose another output directory')
    dump(out/'config.json',experiment)
    eval_manifest=pd.read_csv(base/'evaluation_manifest.csv')
    profiles={};dist=[]
    for w in (3,5):
        with np.load(base/'features'/f'esc50_train_{w}_domain_robust.npz') as d:train_y=d['y'].copy()
        for sp in ('dev','test','external'):
            real_y=eval_manifest[(eval_manifest.seconds==w)&(eval_manifest.split==sp)].target.to_numpy()
            p=make_profile(train_y,real_y,sp)
            profiles[w,sp]=p
            dump(out/f'profile_{w}s_{sp}.json',{k:v for k,v in p.items() if k!='item_probabilities'})
            for i,name in enumerate(BIN_LABELS):
                dist.append(dict(seconds=w,profile=sp,bin=name,original=p['original_histogram'][i],
                    reference=p['empirical_reference_histogram'][i],sampling_target=p['target_histogram'][i]))
    pd.DataFrame(dist).to_csv(out/'distribution_profiles.csv',index=False)
    results=[]
    for sp in ('dev','test','external'):
        for source in ('esc50','starss23'):
            for w in (3,5):
                for seed in (0,1,2):
                    result=fit_one(config,out,source,w,variant,seed,f'match_{sp}',60,None,profiles[w,sp])
                    result['profile']=sp;results.append(result)
                    pd.DataFrame(results).to_csv(out/'training.csv',index=False)
    evaluate(base,out,pd.DataFrame(results),profiles)
    report(base,out)


def evaluate(base,out,training,profiles):
    rows=[]
    for item in training.to_dict('records'):
        c=torch.load(item['checkpoint'],map_location='cpu',weights_only=True)
        model=model_for(c['params'],c['variant']);model.load_state_dict(c['state_dict']);model.eval()
        for sp in ('dev','test','external'):
            with np.load(base/'features'/f'real_{sp}_{item["seconds"]}_robust.npz') as d:
                x=(torch.from_numpy(d['x'])-c['mean'])/c['std']
                with torch.no_grad():p=model(x).numpy().ravel()
                for wid,rec,y,z in zip(d['window_id'],d['recording'],d['y'],p):
                    rows.append(dict(profile=item['profile'],source=item['source'],seconds=item['seconds'],seed=item['seed'],
                        split=sp,window_id=wid,recording=rec,target=float(y),prediction=float(z)))
    p=pd.DataFrame(rows);p.to_csv(out/'predictions_per_seed.csv',index=False)
    p=p.groupby(['profile','source','seconds','split','window_id','recording','target']).prediction.mean().reset_index()
    balanced=pd.read_csv(base/'all_final_predictions.csv')
    balanced=balanced[(balanced.variant=='regularized')&(balanced.source.isin(['esc50','starss23']))]
    balanced=balanced.groupby(['source','seconds','split','window_id','recording','target']).prediction.mean().reset_index()
    balanced['profile']='balanced'
    p=pd.concat([balanced,p],ignore_index=True);p.to_csv(out/'predictions.csv',index=False)
    metrics=[];constant=[]
    for (prof,src,w,sp),g in p.groupby(['profile','source','seconds','split']):
        metrics.append(dict(profile=prof,source=src,seconds=w,split=sp,n=len(g),
            recording_macro_mae=macro_mae(g.target,g.prediction,g.recording),**score(g.target.to_numpy(),g.prediction.to_numpy())))
        if prof!='balanced':
            pr=profiles[w,prof]
            for name,value in [('sampled_training_mean',pr['expected_target_mean']),('sampled_training_median',pr['weighted_median'])]:
                constant.append(dict(profile=prof,source=src,seconds=w,split=sp,baseline=name,value=value,
                    **score(g.target.to_numpy(),np.full(len(g),value))))
    metric=pd.DataFrame(metrics);metric.to_csv(out/'comparison.csv',index=False)
    pd.DataFrame(constant).to_csv(out/'constant_baselines.csv',index=False)
    compare=[];rng=np.random.default_rng(20261208)
    for (prof,src,w,sp),g in p[p.profile!='balanced'].groupby(['profile','source','seconds','split']):
        b=balanced[(balanced.source==src)&(balanced.seconds==w)&(balanced.split==sp)]
        a=g.merge(b,on=['window_id','recording'],suffixes=('_new','_balanced'))
        assert np.allclose(a.target_new,a.target_balanced,atol=1e-7)
        delta=abs(a.prediction_balanced-a.target_new)-abs(a.prediction_new-a.target_new)
        values=pd.DataFrame(dict(recording=a.recording,gain=delta)).groupby('recording').gain.mean().to_numpy()
        bootstrap=bootstrap_means(values,2000,rng)
        compare.append(dict(profile=prof,source=src,seconds=w,split=sp,balanced_mae=float(abs(a.prediction_balanced-a.target_new).mean()),
            matched_mae=float(abs(a.prediction_new-a.target_new).mean()),macro_gain=float(values.mean()),
            ci_low=float(np.quantile(bootstrap,.025)),ci_high=float(np.quantile(bootstrap,.975))))
    pd.DataFrame(compare).to_csv(out/'paired_comparison.csv',index=False)
    actual=[]
    for r in training.to_dict('records'):
        h=pd.read_csv(Path(r['checkpoint']).parent/'history.csv')
        actual.append(dict(profile=r['profile'],source=r['source'],seconds=r['seconds'],seed=r['seed'],
            sampled_target_mean=float(h.sampled_target_mean.mean()),sampled_zero_fraction=float(h.sampled_zero_fraction.mean()),
            sampled_unique_scenes_per_epoch=float(h.sampled_unique_scenes.mean()),epochs=len(h)))
    pd.DataFrame(actual).to_csv(out/'actual_sampling.csv',index=False)


def report(base,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw=pd.read_csv(out/'predictions_per_seed.csv')
    original=pd.read_csv(base/'all_final_predictions.csv')
    original=original[(original.variant=='regularized') & original.source.isin(['esc50','starss23'])].copy()
    original['profile']='balanced'
    seed_rows=[]
    for (prof,src,w,sp,seed),g in pd.concat([raw,original],ignore_index=True).groupby(['profile','source','seconds','split','seed']):
        seed_rows.append(dict(profile=prof,source=src,seconds=w,split=sp,seed=seed,**score(g.target.to_numpy(),g.prediction.to_numpy())))
    seeds=pd.DataFrame(seed_rows);seeds.to_csv(out/'metrics_per_seed.csv',index=False)
    seeds.groupby(['profile','source','seconds','split']).agg(mae_seed_mean=('mae','mean'),mae_seed_sd=('mae','std')).reset_index().to_csv(out/'seed_variability.csv',index=False)
    dist=pd.read_csv(out/'distribution_profiles.csv')
    fig,axes=plt.subplots(2,3,figsize=(13,6),sharey=True)
    for row,w in enumerate((3,5)):
        for col,sp in enumerate(('dev','test','external')):
            ax=axes[row,col];d=dist[(dist.seconds==w)&(dist.profile==sp)];idx=np.arange(6)
            ax.bar(idx-.24,d.original,width=.24,label='Original balanced')
            ax.bar(idx,d.reference,width=.24,label='Reference labels')
            ax.bar(idx+.24,d.sampling_target,width=.24,label='Resampling target')
            ax.set_xticks(idx,['0','0-.2','.2-.4','.4-.6','.6-.8','.8-1'],rotation=25)
            ax.set_title(f'{w}s / match {sp}');ax.set_ylim(0,.75);ax.grid(axis='y',alpha=.2)
            if col==0:ax.set_ylabel('Fraction of windows')
    axes[0,0].legend(fontsize=8);fig.tight_layout();fig.savefig(out/'distribution_profiles.png',dpi=160);plt.close(fig)
    def table(file,query=None):
        d=pd.read_csv(out/file)
        if query:d=d.query(query)
        return d.drop(columns=['checkpoint','name'],errors='ignore').to_html(index=False,float_format=lambda v:f'{v:.4f}')
    pair_file='resampling_control_comparison.csv' if (out/'resampling_control_comparison.csv').exists() else 'paired_comparison.csv'
    control_note = ('均衡化条件も同じ重複抽選で再学習した12本を対照とし、抽選方法の違いと分布の違いを分ける。主比較はこの対照との比較。' if pair_file.startswith('resampling') else '')
    paired=pd.read_csv(out/pair_file)
    baseline_column='control_mae' if 'control_mae' in paired else 'balanced_mae'
    primary=paired.query('profile=="dev" and split=="test"')
    external=paired.query('profile=="dev" and split=="external"')
    improved_primary=int((primary.matched_mae < primary[baseline_column]).sum())
    improved_external=int((external.matched_mae < external[baseline_column]).sum())
    predictions=pd.read_csv(out/'predictions.csv')
    diagnostic=[]
    for (pr,src,w,sp),g in predictions.groupby(['profile','source','seconds','split']):
        diagnostic.append(dict(profile=pr,source=src,seconds=w,split=sp,target_mean=float(g.target.mean()),
            prediction_mean=float(g.prediction.mean()),prediction_std=float(g.prediction.std(ddof=0)),
            prediction_max=float(g.prediction.max()),near_zero_prediction_fraction=float((g.prediction<.01).mean())))
    pd.DataFrame(diagnostic).to_csv(out/'prediction_diagnostics.csv',index=False)
    collapsed=predictions.query('profile=="external" and source=="esc50" and seconds==5 and split=="external"')
    collapse_note=''
    if len(collapsed) and collapsed.prediction.max()<.01:
        collapse_note=f'''<p>参考条件のESC-50・5秒・追加評価では、最大予測値が{collapsed.prediction.max():.6g}とほぼ全件0になった。
MAEは{abs(collapsed.target-collapsed.prediction).mean():.5f}だが、常に0を返すだけでも{collapsed.target.mean():.5f}。
この低いMAEは人数推定能力の向上を意味しない。</p>'''
    html=f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>人数分布を合わせた比較</title>
<style>body{{font:16px sans-serif;max-width:1300px;margin:35px auto;line-height:1.7}}table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #bbb;padding:6px}}img{{max-width:100%}}</style>
<h1>人数分布を近づけた場合の比較</h1>
<p>開発分布に近づけた条件は、既存比較用では4条件中{improved_primary}条件、追加評価では4条件中{improved_external}条件で対照よりMAEが低下した。
人数分布を近づければ全条件が良くなる、とは言えない。評価分布既知の参考条件は、未参照の汎化性能として解釈しない。</p>{collapse_note}
<p>前回は0〜1を均等化しており、評価分布との一致ではなかった。今回は音響・軌跡の候補集合、モデル構造、特徴正規化、学習率、最大epoch、開発録音によるepoch選択を固定し、学習時の抽選割合だけを変更。
モデルは単chのSimpleCNN2Sigmoid、正則化・相対＋絶対メルを使う前回のregularized条件。各条件3seed。
比較表は3seedの平均予測を評価した値。seed別の誤差とばらつきもCSVに保存。</p>
<p>{control_note}</p>
<p>0専用区分と0.2刻みの正値5区分に分け、参照の人数ヒストグラム90%＋元の学習分布10%で抽選。
稀な人数を完全に捨てずに近づける。1epochの抽選回数は1536で一定だが、重複を含むため実質的な異なる軌跡数は減る。
軌跡・音量・足音源の再生成や評価波形の学習への混入は行っていない。
図と抽選分布の表はmixup前。minibatchのmixupは元の条件と同じように適用し、ラベルの分布はさらに滑らかになるが平均は保つ。</p>
<img src="distribution_profiles.png">
<h2>主比較：開発データから推定した分布に合わせる</h2>{table(pair_file,'profile=="dev" and split!="dev"')}
<p>比較8窓・追加3窓のラベルをこの学習分布設定には使わない。ただし両セットは以前の実験で参照済み。
macro_gainは元の誤差−今回の誤差で正値が改善。区間は録音単位のbootstrapで、少数録音の探索的結果。</p>
<h2>参考：評価分布が既知の場合</h2>{table(pair_file,'(profile=="test" and split=="test") or (profile=="external" and split=="external")')}
<p>この表は評価ラベルのヒストグラムを知っている参考実験。評価波形は学習に入れないが、未参照評価・汎化性能の証拠として扱わない。
少数の評価例の分布に近づけると、音響から人数を識別できなくても、予測平均を寄せるだけでMAEが下がる可能性がある。</p>
<h2>定数予測との比較</h2>{table('constant_baselines.csv','(profile=="dev" and split!="dev") or (profile=="test" and split=="test") or (profile=="external" and split=="external")')}
<h2>全結果</h2>{table('comparison.csv')}
<h2>実際の抽選分布・重複数</h2>{table('actual_sampling.csv')}
<h2>学習履歴の要約</h2>{table('training.csv')}
<p>分布の一致と音響ドメインの一致は別問題。分布合わせだけで実録音の音源強度・残響・背景・マイク応答の違いは消えない。
追加評価は陽性1／陰性2の3窓しかなく、特に分布を知る参考条件の一般化解釈はできない。</p></html>'''
    (out/'report_ja.html').write_text(html)


def balanced_sampling_control(base,out):
    config=json.loads((base/'config.json').read_text())
    torch.set_num_threads(config.get('cpu_threads',4))
    variant=next(v for v in VARIANTS if v['name']=='regularized')
    manifest=pd.read_csv(base/'evaluation_manifest.csv')
    profiles={}
    for w in (3,5):
        with np.load(base/'features'/f'esc50_train_{w}_domain_robust.npz') as d:train_y=d['y'].copy()
        profiles[w,'balanced_control']=make_profile(train_y,train_y,'balanced_control')
        for sp in ('dev','test','external'):
            reference=manifest[(manifest.seconds==w)&(manifest.split==sp)].target.to_numpy()
            profiles[w,sp]=make_profile(train_y,reference,sp)
    existing=pd.read_csv(out/'training.csv')
    results=existing[existing.profile!='balanced_control'].to_dict('records')
    for source in ('esc50','starss23'):
        for w in (3,5):
            for seed in (0,1,2):
                row=fit_one(config,out,source,w,variant,seed,'balanced_control',60,None,profiles[w,'balanced_control'])
                row['profile']='balanced_control';results.append(row)
                pd.DataFrame(results).to_csv(out/'training.csv',index=False)
    dump(out/'control_config.json',dict(purpose='Separate replacement-sampling effects from changes in the label distribution',additional_models=12,
        same_normalization=True,same_optimizer=True,same_draws_per_epoch=1536))
    evaluate(base,out,pd.DataFrame(results),profiles)
    p=pd.read_csv(out/'predictions.csv')
    baseline=p[p.profile=='balanced_control'];rows=[];rng=np.random.default_rng(601)
    for (prof,src,w,sp),g in p[p.profile.isin(['dev','test','external'])].groupby(['profile','source','seconds','split']):
        b=baseline[(baseline.source==src)&(baseline.seconds==w)&(baseline.split==sp)]
        a=g.merge(b,on=['window_id','recording'],suffixes=('_new','_control'))
        assert np.allclose(a.target_new,a.target_control,atol=1e-7)
        delta=abs(a.prediction_control-a.target_new)-abs(a.prediction_new-a.target_new)
        values=pd.DataFrame(dict(recording=a.recording,gain=delta)).groupby('recording').gain.mean().to_numpy()
        bootstrap=bootstrap_means(values,2000,rng)
        rows.append(dict(profile=prof,source=src,seconds=w,split=sp,control_mae=float(abs(a.prediction_control-a.target_new).mean()),
            matched_mae=float(abs(a.prediction_new-a.target_new).mean()),macro_gain=float(values.mean()),
            ci_low=float(np.quantile(bootstrap,.025)),ci_high=float(np.quantile(bootstrap,.975))))
    pd.DataFrame(rows).to_csv(out/'resampling_control_comparison.csv',index=False)
    report(base,out)


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',default='workspace/starss23_auto_codex/starss23_improved');p.add_argument('--out',default='workspace/starss23_auto_codex/starss23_distribution_match')
    args=p.parse_args();base,out=Path(args.base),Path(args.out)
    run(base,out)
    balanced_sampling_control(base,out)

if __name__=='__main__':main()
