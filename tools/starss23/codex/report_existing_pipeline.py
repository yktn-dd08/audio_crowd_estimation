"""Report native-pipeline experiments, loss histories and common-scale spectra."""
import os,sys,json,html
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/starss23-mpl');os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/starss23-cache')
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from shapely import wkt
from tools.starss23.codex.existing_pipeline import OUT,BASE,PREVIOUS,jobs
from tools.starss23.codex.experiment import occupancy,score,read_audio,dump
from tools.starss23.codex.improve import crop_feature,macro_mae
from tools.common.stats import bootstrap_means


def curves(out):
    training=pd.read_csv(out/'training.csv');allrows=[];summaries=[]
    for r in training.to_dict('records'):
        h=pd.read_csv(Path(r['checkpoint']).parent/'history.csv')
        for k in ('name','source','seconds','variant','seed','best_epoch'):h[k]=r[k]
        allrows.append(h);best=h[h.epoch==r['best_epoch']].iloc[0];last=h.iloc[-1]
        summaries.append(dict(source=r['source'],seconds=r['seconds'],variant=r['variant'],seed=r['seed'],best_epoch=r['best_epoch'],epochs=r['epochs_run'],train_loss_first=float(h.train_loss.iloc[0]),train_loss_last=float(last.train_loss),valid_mse_last=float(last.synthetic_valid_mse),dev_mse_last=float(last.dev_mse),dev_mae_selected=float(best.dev_macro_mae),dev_mae_last=float(last.dev_macro_mae)))
    h=pd.concat(allrows,ignore_index=True);h.to_csv(out/'all_epoch_histories.csv',index=False);pd.DataFrame(summaries).to_csv(out/'epoch_summary.csv',index=False)
    family=h[h.variant=='feature_lowfreq']
    cases=[('all',[('esc50',3),('esc50',5),('starss23',3),('starss23',5)]),('esc50',[('esc50',3),('esc50',5)]),('starss23',[('starss23',3),('starss23',5)])]
    for name,conditions in cases:
        fig,axes=plt.subplots(len(conditions),3,figsize=(14,3*len(conditions)),layout='constrained',squeeze=False)
        colors=['#1d5fa7','#df8c35','#358659']
        for row,(source,w) in enumerate(conditions):
            for col,(field,title) in enumerate([('train_loss','Training MSE'),('synthetic_valid_mse','Synthetic validation MSE'),('dev_mse','Real development MSE')]):
                ax=axes[row,col]
                for seed,g in family[(family.source==source)&(family.seconds==w)].groupby('seed'):
                    ax.plot(g.epoch,g[field],label=f'seed {seed}',color=colors[int(seed)])
                    b=g[g.epoch==g.best_epoch.iloc[0]].iloc[0];ax.scatter(b.epoch,b[field],color=colors[int(seed)],edgecolor='white',zorder=3)
                ax.set_title(f'{source} {w}s | {title}',fontsize=10);ax.set_xlabel('Epoch');ax.set_ylabel('MSE');ax.set_ylim(bottom=0);ax.grid(alpha=.25)
                if row==0:ax.legend(fontsize=8)
        fig.suptitle('Existing pipeline | low-frequency mel + sigmoid | selection: development recording-macro MAE')
        path='learning_mse.png' if name=='all' else f'learning_mse_{name}.png'
        fig.savefig(out/'figures'/path,dpi=170);plt.close(fig)



def figures(out):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    stats=json.loads((out/'motion_verification.json').read_text());pd.DataFrame([dict(dataset=k,speed_mean=v['speed_mean'],speed_p10=v['speed_quantiles'][0],speed_median=v['speed_quantiles'][2],speed_p90=v['speed_quantiles'][4],straightness=v['straightness_mean']) for k,v in stats.items()]).to_csv(out/'motion_summary.csv',index=False)
    d=pd.read_csv(out/'train_untagged.csv');meta=pd.read_csv(out/'simulation_manifest.csv');meta=meta[(meta.source=='esc50')&(meta.split=='train')];trajectory_ids=[int(meta.iloc[np.argmin(abs(meta.target5.to_numpy()-q))].scene_id) for q in (0,.05,.2,.3,.4,.5,.7,.95)];fig,axes=plt.subplots(2,4,figsize=(13,7),layout='constrained')
    for ax,i in zip(axes.flat,trajectory_ids):
        xy=np.array(wkt.loads(d.iloc[i].geom).coords)[10:61];ax.plot(xy[:,0],xy[:,1]);ax.scatter(*xy[0],color='green',s=18);ax.scatter(*xy[-1],color='red',s=18);ax.scatter(0,0,marker='+',color='black');ax.add_patch(plt.Circle((0,0),1,fill=False,linestyle='--',color='gray'));ax.set_aspect('equal');ax.set_xlim(-4,4);ax.set_ylim(-4,4);ax.grid(alpha=.2);ax.set_title(f'Native scene {i}, y5={meta.loc[meta.scene_id==i,"target5"].iloc[0]:.2f}');ax.set_xlabel('x [m]');ax.set_ylabel('y [m]')
    fig.savefig(folder/'native_trajectories.png',dpi=160);plt.close(fig)
    samples=[]
    sample_manifest=pd.read_csv(out/'simulation_manifest.csv')
    selection=sample_manifest[(sample_manifest.source=='esc50')&(sample_manifest.split=='train')]
    ids=[int(selection.iloc[np.argmin(abs(selection.target5.to_numpy()-q))].scene_id) for q in (0,.3,.7)]
    for source in ('esc50','starss23'):
        for i in ids:
            for c in ('none','white','colored'):
                p=out/'audio'/source/'train'/f'{i:04d}'/f'{c}.wav';samples.append((f'{source} {c} #{i}',read_audio(p),str(p)))
    config=json.loads((BASE/'config.json').read_text())
    from tools.starss23.codex.improve import evaluation_sets
    items=evaluation_sets(config,out)
    for i in items:samples.append((f'{i["split"]}: {i["id"]}',i['y'][0],i['id']))
    norm=Normalize(vmin=float(np.log(1e-10)),vmax=5);manifest=[];arrays={}
    for w in (3,5):
        for part in range(3):
            fig,axes=plt.subplots(3,4,figsize=(16,9),layout='constrained')
            for j,ax in enumerate(axes.flat):
                i=part*12+j;label,y,path=samples[i];m=crop_feature(y,w,'lowfreq');arrays[f'{w}s_{i:02d}']=m
                im=ax.imshow(m,origin='lower',aspect='auto',extent=[0,w,0,64],cmap='magma',norm=norm);ax.set_title(label,fontsize=8);ax.set_xlabel('Time [s]');ax.set_ylabel('Mel band')
                manifest.append(dict(seconds=w,panel=i,label=label,path=path,vmin=norm.vmin,vmax=norm.vmax))
            fig.colorbar(im,ax=axes,label='ln(mel power + 1e-10)',shrink=.8);fig.savefig(folder/f'logmel_{w}s_part{part+1}.png',dpi=160);plt.close(fig)
    pd.DataFrame(manifest).to_csv(out/'spectrogram_manifest.csv',index=False);np.savez_compressed(out/'representative_logmel.npz',**arrays)


def analysis(out):
    p=pd.read_csv(out/'predictions.csv');previous=pd.read_csv(PREVIOUS/'predictions.csv');pairs=[];rng=np.random.default_rng(16)
    for variant in ('robust_sigmoid','feature_lowfreq','distribution_dev','white','colored'):
        for (source,w,sp),g in p[p.variant==variant].groupby(['source','seconds','split']):
            old=previous[(previous.variant==variant)&(previous.source==source)&(previous.seconds==w)&(previous.split==sp)]
            m=old.merge(g,on=['window_id','recording','target'],suffixes=('_old','_native'));assert len(m)==len(g)
            delta=abs(m.prediction_old-m.target)-abs(m.prediction_native-m.target)
            v=pd.DataFrame(dict(recording=m.recording,delta=delta)).groupby('recording').delta.mean().to_numpy();boot=bootstrap_means(v,3000,rng)
            pairs.append(dict(variant=variant,source=source,seconds=w,split=sp,old_mae=float(abs(m.prediction_old-m.target).mean()),native_mae=float(abs(m.prediction_native-m.target).mean()),macro_gain=float(v.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    pd.DataFrame(pairs).to_csv(out/'previous_pipeline_comparison.csv',index=False)
    diagnostics=p.groupby(['variant','source','seconds','split']).agg(target_mean=('target','mean'),prediction_mean=('prediction','mean'),prediction_std=('prediction','std'),prediction_max=('prediction','max')).reset_index()
    diagnostics.to_csv(out/'prediction_diagnostics.csv',index=False)
    result={}
    q=pd.DataFrame(pairs)
    for variant in ('feature_lowfreq','robust_sigmoid','distribution_dev'):
        result[variant]={}
        for sp in ('test','external'):
            g=q[(q.variant==variant)&(q.split==sp)]
            result[variant][sp]=dict(previous_mean_mae=float(g.old_mae.mean()),native_mean_mae=float(g.native_mae.mean()),improved_cells=int((g.native_mae<g.old_mae).sum()),cells=len(g))
    dump(out/'key_findings.json',result)

    baseline=[]
    for w in (3,5):
        dev=p[(p.variant=='feature_lowfreq')&(p.source=='esc50')&(p.seconds==w)&(p.split=='dev')]
        for sp in ('test','external'):
            q=p[(p.variant=='feature_lowfreq')&(p.source=='esc50')&(p.seconds==w)&(p.split==sp)]
            for name,value in [('zero',0),('development_mean',dev.target.mean()),('development_median',dev.target.median())]:baseline.append(dict(seconds=w,split=sp,baseline=name,value=float(value),**score(q.target.to_numpy(),np.full(len(q),value))))
    pd.DataFrame(baseline).to_csv(out/'constant_baselines.csv',index=False)
    manifest=pd.read_csv(out/'simulation_manifest.csv');dist=[]
    for (src,sp),g in manifest.groupby(['source','split']):
        for w in (3,5):
            y=g['target'+str(w)];dist.append(dict(dataset=src,split=sp,seconds=w,n=len(y),mean=y.mean(),zero_fraction=float((y<=1e-7).mean())))
    for (sp,w),g in pd.read_csv(out/'evaluation_manifest.csv').groupby(['split','seconds']):dist.append(dict(dataset='real',split=sp,seconds=w,n=len(g),mean=g.target.mean(),zero_fraction=float((g.target<=1e-7).mean())))
    pd.DataFrame(dist).to_csv(out/'target_distribution.csv',index=False)
    raw=pd.read_csv(out/'predictions_per_seed.csv');metrics=[]
    for keys,g in raw.groupby(['variant','source','seconds','seed','split']):metrics.append(dict(zip(['variant','source','seconds','seed','split'],keys),**score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(metrics).to_csv(out/'metrics_per_seed.csv',index=False)


def report(out):
    def table(file,query=None,columns=None):
        d=pd.read_csv(out/file)
        if query:d=d.query(query)
        if columns:d=d[columns]
        return d.to_html(index=False,float_format=lambda x:f'{x:.5f}')
    findings=json.loads((out/'key_findings.json').read_text())
    training=pd.read_csv(out/'training.csv');selection=json.loads((out/'development_selection.json').read_text());motion=json.loads((out/'motion_verification.json').read_text())
    text=f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>既存プログラム経由の再学習・評価</title><style>body{{font:15px sans-serif;max-width:1450px;margin:35px auto;line-height:1.7}}table{{border-collapse:collapse;font-size:12px}}td,th{{border:1px solid #bac8d7;padding:5px}}img{{max-width:100%}}</style>
<h1>既存の人流生成・タグ付加・音響シミュレーションによる再評価</h1><p>2026年12月10日 / モノラル / 学習時拡張なし / {len(training)}モデル</p>
<h2>主要な結果</h2><p>通常のsigmoid条件では予測がほぼ0に偏り、固定した低周波メルの比較用4条件平均MAEは前回{findings['feature_lowfreq']['test']['previous_mean_mae']:.4f}から今回{findings['feature_lowfreq']['test']['native_mean_mae']:.4f}に悪化した。0人区間が増えたため、追加3区間でMAEが低く見えても識別能力の改善とは解釈しない。実開発の人数分布を合わせた条件が今回の開発候補となり、同じ分布合わせ条件の比較用平均MAEは前回{findings['distribution_dev']['test']['previous_mean_mae']:.4f}、今回{findings['distribution_dev']['test']['native_mean_mae']:.4f}だった。少数録音での探索的結果であり、明確な一般化改善を示すものではない。</p>
<h2>今回の開発候補：人数分布合わせ</h2>{table('comparison.csv','variant=="distribution_dev" and split!="dev"')}
<h2>使用した既存プログラム</h2><ol><li>simulation.crowd_trajectory.execute_json → CrowdTrajectory / PersonTrajectory：ランダム人流を生成。</li><li>preprocess.footstep_sound.add_foot_tag：idごとにfoot_tag・height・foot_stepをCSVへ付与。</li><li>simulation.crowd_audio.footstep_simulation_task → CrowdSim → pyroomacoustics：伝搬音声・一歩情報・距離別人数を保存。</li></ol>
<p>今回は専用の random_scenes() や simulate() による代替生成は使用しない。新しい実験プログラムは既存入口の設定・呼出し・区間切り出し・特徴量保存を担当する。既存コードに、時間刻み・人物間速度ばらつき・歩幅範囲・音源フォルダ・正規化を設定するオプションを追加した。通常の身長×0.35による歩幅と、素材の標準偏差／出力ピークによる正規化は、この実験では設定で無効にした。</p>
<h2>維持した速度・歩幅・音量</h2>{table('motion_summary.csv')}
<p>評価の平均速度0.63113m/sを校正目標とし、既存生成器への入力平均速度は約0.65665m/s。生成後の平均は学習{motion['train']['speed_mean']:.5f}・検証{motion['valid']['speed_mean']:.5f}m/s。生成器が変わったため軌跡・時間相関は同一ではない。実測の分位点も表で確認する。歩幅は従来と同じ学習由来の0.20119～0.47276mを人物ごとに一様に設定した。</p>
<p>1m受音の最大100ms RMSは従来の0.00708424（約−42.99dBFS）を維持。pyroomacousticsの1m伝達応答を既存CrowdSimの部屋作成で測り、各一歩素材の送出レベルを校正した。エンジンの伝達係数を含むため、入力素材の数値振幅は旧方式と異なる。素材の再標準化も出力のピーク正規化も無効。signal_max／output_scaleは1、元ピークはraw_signal_maxとして保存。SPL校正ではない。</p>
<h2>学習データと分布</h2>{table('target_distribution.csv')}
<p>学習1536軌跡・合成検証256軌跡、各シーン1人。元の既存生成軌跡から7秒の連続区間を取り、1秒の前後余裕を残して中央5秒を入力に使う。3秒はその中央。ESC-50とSTARSS23は同じ軌跡を共有し、一歩素材の録音は学習・検証・評価で分離。新しい形状への座標変形や人数ラベルによる軌跡の採否調整はしない。短すぎる軌跡だけ除外した。</p>
<h3>5秒の基本学習波形の検証</h3>{table('waveform_level_summary.csv')}<p>学習波形3,072本はいずれも非無音。positive=Trueは1m以内の平均人数が0より大きい区間であり、Falseの区間にも外側の足音が含まれる。</p><p>1m以内が0人でも、その外側の足音は含まれる。新しい既存生成器では0人区間が増え、前回の専用生成器と人数分布が異なる。速度・歩幅・1mレベルを保っても、精度差を音響エンジンだけの効果とは解釈できない。人数分布合わせのdev条件も併記し、test／externalの既知ラベル分布を使う条件は参考評価として区別する。</p>
<p>軌跡図のみ平均人数ごとの表示例を選択。学習軌跡の生成・採否判定には人数ラベルを使っていない。</p><img src="figures/native_trajectories.png">
<h2>学習条件</h2><p>SimpleCNN2通常／sigmoid、ESC-50／STARSS23、3秒／5秒、既存の特徴・損失・Gaussian雑音・人数分布合わせ・音源混合・データ数比較を再実行。前回の低周波メル候補も3seedで固定比較。旧専用軌跡対照24モデルは新しい既存経路の条件に該当しないため、再利用せず過去資料として保存し、今回は198モデル。</p>
<p>最大60epoch、batch64、AdamW(lr0.0007)、開発録音別MAEで最良epochを選び、12epoch改善なしで停止。マスク・mixup・オンライン音量変更・Dropoutは全てなし。基本音響は既存エンジンのmax_order=0、domainは同じ足音時刻・素材でmax_order=1。以前の専用の弱反射・EQ・時間伸縮は使わない。白色／有色Gaussianは従来の開発由来固定パワーで一度付加して保存する。</p>
<h2>比較用8区間：固定した低周波メル＋sigmoid</h2>{table('comparison.csv','variant=="feature_lowfreq" and split=="test"')}
<h2>追加3区間：固定した低周波メル＋sigmoid</h2>{table('comparison.csv','variant=="feature_lowfreq" and split=="external"')}
<h2>前回からの変化</h2>{table('previous_pipeline_comparison.csv','variant in ["feature_lowfreq","robust_sigmoid","distribution_dev"] and split!="dev"')}
<p>MAEはseed平均予測の値。macro_gainは録音ごとの旧誤差−新誤差を平均し、正値が改善。95%範囲は録音単位bootstrap。少数の既存録音での探索的比較。</p>
<h2>定数予測</h2>{table('constant_baselines.csv')}
<h2>エポック別の学習・検証MSE</h2><p>今回から合成検証・実開発のMSEと、学習と同じ損失関数による検証損失も保存。学習損失は更新中のミニバッチ平均、検証はepoch末時点。比較用test・追加評価は停止や候補選択に使わず、最良モデルで評価する。</p><img src="figures/learning_mse.png">
<h2>補助診断</h2><p>評価時だけの音量変化とラベル半径の感度、開発実ラベルによるaffine後処理、評価距離情報を用いる録音別音量校正、データ数モデル混合も再計算した。主評価と区別し、実ラベルを使う後処理・参考上限の性能を合成学習だけの結果に混ぜない。</p>
{table('gain_stress.csv')}{table('boundary_sensitivity.csv')}{table('real_label_calibration.csv')}{table('record_calibration_diagnostic.csv')}{table('data_size_ensemble.csv')}
<h2>全条件の結果</h2>{table('comparison.csv')}
<h2>開発による参考順位</h2><p>開発だけによる今回の候補：{html.escape(selection['variant'])}。固定比較の低周波メルとは区別する。参照済みの小規模データで、多数候補の探索を含む。</p>
<h2>共通色範囲の対数メル</h2><p>16kHz、FFT512、hop160、64メル、30～4000Hz、ln(power+1e-10)。全パネル・両窓長・前回図と同じ−23.02585～5.0で固定。クリップごとの最大値合わせやRMS正規化はしない。</p>'''
    for w in (5,3):
        for part in range(1,4):text+=f'<img src="figures/logmel_{w}s_part{part}.png">'
    text+='''<h2>制約</h2><p>評価の位置・音量統計を依頼に基づく校正に使ったため、厳密な未参照の評価ではない。元15区間は開発7・比較8、追加3も過去の実験で参照済み。足音のみは他クラスの注釈がない時間帯という意味で、無雑音・無残響ではない。人数は水平1m以内の活動注釈付き歩行者の平均であり、静かな在室者は含まれない。追加は陽性1・0人2区間なので、0予測基準との比較が必要。</p><h2>出力ファイル</h2><ul>'''
    for p in sorted(out.glob('*.csv'))+sorted(out.glob('*.json')):text+=f'<li><a href="{p.name}">{p.name}</a></li>'
    (out/'report_ja.html').write_text(text+'</ul></html>')


def main():
    analysis(OUT)
    import tools.starss23.codex.speed_diagnostics as diagnostics
    diagnostics.OUT=OUT
    diagnostics.run()
    figures(OUT);curves(OUT);report(OUT)
    print('Native pipeline report complete')
if __name__=='__main__':main()
