"""Inspect the motion-matched rerun, save scientific figures and a Japanese HTML report."""
import argparse,json,html,sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/starss23-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/starss23-cache')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from tools.starss23.codex.speed_matched import OUT,BASE,motion_stats,describe,crop_feature
from tools.starss23.codex.experiment import read_audio,dump,score,occupancy
from tools.starss23.codex.improve import macro_mae
from tools.common.stats import bootstrap_means


def paths(out,label,split):
    return [dict(t=d.t.to_numpy(),xy=d[['x','y']].to_numpy()) for p in sorted((out/'trajectories'/label/split).glob('*.csv')) for d in [pd.read_csv(p)]]


def figures(out):
    folder=out/'figures';folder.mkdir(exist_ok=True)
    config=json.loads((out/'config.json').read_text());evalroot=Path(config['evaluation_root'])
    real=[]
    for wid in pd.read_csv(evalroot/'data/primary_nonoverlap_5s.csv').window_id:
        d=pd.read_csv(evalroot/'clips'/wid/'trajectory.csv');real.append(dict(t=d.clip_time_s.to_numpy(),xy=d[['x_m','y_m']].to_numpy()))
    data={'Evaluation':real,'Old training':paths(out,'old','train'),'Revised training':paths(out,'revised','train')}
    fig,axes=plt.subplots(1,3,figsize=(15,4.2))
    for label,scenes in data.items():
        m=[motion_stats(s['t'],s['xy']) for s in scenes]
        v=np.concatenate([a['speed'] for a in m]);r=np.concatenate([a['turn'] for a in m]);q=np.array([a['straightness'] for a in m])
        for ax,values,bins in zip(axes,[v,r,q],[np.linspace(0,1.6,41),np.linspace(0,3,41),np.linspace(0,1,31)]):
            ax.hist(values,bins=bins,density=True,histtype='step',linewidth=1.8,label=label)
    for ax,name in zip(axes,['1-second chord speed [m/s]','Absolute heading rate [rad/s]','Displacement / path length']):ax.set_xlabel(name);ax.set_ylabel('Density');ax.grid(alpha=.2)
    axes[0].legend();fig.tight_layout();fig.savefig(folder/'motion_comparison.png',dpi=180);plt.close(fig)
    # Stratify displayed examples only, never the generated training pool.
    new=data['Revised training'];targets=np.array([occupancy(s['t'],s['xy'],0,5) for s in new])
    ids=[int(np.argmin(abs(targets-q))) for q in [.0,.1,.3,.5,.75,.95]]
    fig,axes=plt.subplots(3,6,figsize=(17,9))
    for col,i in enumerate(ids):
        for row,(label,scene) in enumerate([('Old',data['Old training'][i]),('Revised',new[i]),('Evaluation',real[col*2])]):
            ax=axes[row,col];t=scene['t'];mask=(t>=0)&(t<=5);xy=scene['xy'][mask]
            ax.add_patch(plt.Circle((0,0),1,fill=False,linestyle='--',color='gray'));ax.plot(xy[:,0],xy[:,1],lw=1.5)
            ax.scatter(*xy[0],c='green',s=15);ax.scatter(*xy[-1],c='red',s=15);ax.scatter(0,0,c='black',marker='+',s=35)
            ax.set_aspect('equal');ax.set_xlim(-5,5);ax.set_ylim(-5,5);ax.grid(alpha=.2)
            ax.set_title(f'{label} #{i if row<2 else col*2}\ny5={occupancy(t,scene["xy"],0,5):.2f}',fontsize=9)
    fig.supxlabel('x [m]');fig.supylabel('y [m]');fig.tight_layout();fig.savefig(folder/'trajectories.png',dpi=180);plt.close(fig)
    # Representative audio: same underlying new paths across source/noise, plus all 18 evaluation clips.
    rows=[];samples=[]
    for source in ('esc50','starss23'):
        for i in ids[1:4]:
            for kind in ('none','white','colored'):
                p=out/'audio'/source/'train'/f'{i:04d}'/f'{kind}.wav'
                samples.append((f'{source} {kind} #{i}',read_audio(p),str(p.resolve()),'train'))
    for r in pd.read_csv(out/'evaluation_manifest.csv').query('seconds==5').itertuples():
        if r.split=='external':
            from tools.starss23.codex.improve import read_four
            table=pd.read_csv(evalroot/'data/all_metadata_5s_windows.csv');start=table.loc[table.window_id==r.window_id,'start_s'].iloc[0]
            p=out/'additional_audio'/f'{r.recording}.wav';y=read_four(p,start,5)[0]
        else:p=evalroot/'clips'/r.window_id/'original_4ch.wav';y=read_audio(p)
        samples.append((f'{r.split}: {r.window_id}',y,str(p.resolve()),r.split))
    arrays={};norm=Normalize(vmin=float(np.log(1e-10)),vmax=5.)
    for w in (3,5):
        fig,axes=plt.subplots(9,4,figsize=(16,24),layout='constrained')
        for k,(label,y,path,split) in enumerate(samples):
            m=crop_feature(y,w,'lowfreq');arrays[f'{w}s_{k:02d}']=m
            im=axes.flat[k].imshow(m,origin='lower',aspect='auto',extent=[0,w,0,64],norm=norm,cmap='magma')
            axes.flat[k].set_title(label,fontsize=8);axes.flat[k].set_xlabel('Time [s]');axes.flat[k].set_ylabel('Mel band')
            rows.append(dict(seconds=w,panel=k,label=label,path=path,split=split,vmin=norm.vmin,vmax=norm.vmax,min=float(m.min()),max=float(m.max())))
        fig.colorbar(im,ax=axes,label='ln(mel power + 1e-10)',shrink=.5)
        fig.savefig(folder/f'logmel_{w}s.png',dpi=150);plt.close(fig)
        for part in range(3):
            fig,axes=plt.subplots(3,4,figsize=(16,9),layout='constrained')
            for offset in range(12):
                k=part*12+offset;label=samples[k][0];m=arrays[f'{w}s_{k:02d}'];ax=axes.flat[offset]
                im=ax.imshow(m,origin='lower',aspect='auto',extent=[0,w,0,64],norm=norm,cmap='magma')
                ax.set_title(label,fontsize=8);ax.set_xlabel('Time [s]');ax.set_ylabel('Mel band')
            fig.colorbar(im,ax=axes,label='ln(mel power + 1e-10)',shrink=.8)
            fig.savefig(folder/f'logmel_{w}s_part{part+1}.png',dpi=170);plt.close(fig)

    np.savez_compressed(out/'representative_logmel.npz',**arrays)
    pd.DataFrame(rows).to_csv(out/'spectrogram_manifest.csv',index=False)
    dump(out/'spectrogram_settings.json',dict(sample_rate=16000,n_fft=512,hop_length=160,n_mels=64,fmin=30,fmax=4000,htk=True,norm=None,log='natural logarithm of power + 1e-10',vmin=norm.vmin,vmax=norm.vmax,per_clip_normalization=False))


def analyse(out):
    p=pd.read_csv(out/'predictions.csv');comp=pd.read_csv(out/'comparison.csv')
    paired=[];rng=np.random.default_rng(917)
    for control,treatment in [('old','robust_sigmoid'),('old_distribution_dev','distribution_dev'),('robust_linear','robust_sigmoid'),('legacy_sigmoid','robust_sigmoid'),('robust_sigmoid','white'),('robust_sigmoid','colored'),('robust_sigmoid','distribution_dev'),('distribution_control','distribution_dev')]:
        for (src,w,sp),g in p[p.variant==treatment].groupby(['source','seconds','split']):
            a=p[(p.variant==control)&(p.source==src)&(p.seconds==w)&(p.split==sp)]
            if len(a)!=len(g):continue
            m=a.merge(g,on=['window_id','recording','target'],suffixes=('_a','_b'))
            delta=abs(m.target-m.prediction_a)-abs(m.target-m.prediction_b)
            values=pd.DataFrame(dict(recording=m.recording,delta=delta)).groupby('recording').delta.mean().to_numpy()
            boots=bootstrap_means(values,3000,rng)
            paired.append(dict(control=control,treatment=treatment,source=src,seconds=w,split=sp,mae_control=float(abs(m.target-m.prediction_a).mean()),mae_treatment=float(abs(m.target-m.prediction_b).mean()),recording_macro_gain=float(values.mean()),ci_low=float(np.quantile(boots,.025)),ci_high=float(np.quantile(boots,.975))))
    pd.DataFrame(paired).to_csv(out/'paired_comparison.csv',index=False)
    results={}
    for name,control,treatment in [('motion','old','robust_sigmoid'),('motion_common_histogram','old_distribution_dev','distribution_dev')]:
        results[name]={}
        q=pd.DataFrame(paired)
        for sp in ('test','external'):
            v=q[(q.control==control)&(q.treatment==treatment)&(q.split==sp)]
            results[name][sp]=dict(improved_cells=int((v.mae_treatment<v.mae_control).sum()),cells=len(v),old_mean_mae=float(v.mae_control.mean()),new_mean_mae=float(v.mae_treatment.mean()))
    dump(out/'key_findings.json',results)

    baselines=[]
    for w in (3,5):
        dev=p[(p.variant=='robust_sigmoid')&(p.source=='esc50')&(p.seconds==w)&(p.split=='dev')]
        for sp in ('test','external'):
            g=p[(p.variant=='robust_sigmoid')&(p.source=='esc50')&(p.seconds==w)&(p.split==sp)]
            for name,value in [('zero',0.),('dev_mean',float(dev.target.mean())),('dev_median',float(dev.target.median()))]:baselines.append(dict(seconds=w,split=sp,baseline=name,value=value,**score(g.target.to_numpy(),np.full(len(g),value))))
    pd.DataFrame(baselines).to_csv(out/'constant_baselines.csv',index=False)
    # Reproduce previous clean mono predictions using regenerated old-path audio/features.
    previous=pd.read_csv('workspace/starss23_auto_codex/starss23_gaussian_noise/predictions_per_seed.csv').query('condition=="none"')
    current=pd.read_csv(out/'predictions_per_seed.csv').query('variant=="old"')
    m=previous.merge(current,on=['source','seconds','seed','split','window_id','recording'],suffixes=('_previous','_rerun'))
    dump(out/'old_reproduction_check.json',dict(rows=len(m),maximum_target_difference=float(abs(m.target_previous-m.target_rerun).max()),maximum_prediction_difference=float(abs(m.prediction_previous-m.prediction_rerun).max())))
    diag=p.groupby(['variant','source','seconds','split']).agg(target_mean=('target','mean'),prediction_mean=('prediction','mean'),prediction_std=('prediction','std'),prediction_max=('prediction','max')).reset_index();diag.to_csv(out/'prediction_diagnostics.csv',index=False)
    # Per-seed metrics kept separate from metrics of the averaged predictions.
    raw=pd.read_csv(out/'predictions_per_seed.csv');seed_metrics=[]
    for key,g in raw.groupby(['variant','source','seconds','seed','split']):seed_metrics.append(dict(zip(['variant','source','seconds','seed','split'],key),**score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(seed_metrics).to_csv(out/'metrics_per_seed.csv',index=False)
    # Predefined source average and development-chosen source mixture, no additional fits.
    ensembles=[];weights=[]
    for name in ('robust_sigmoid','white','colored'):
        for w in (3,5):
            sub=p[(p.variant==name)&(p.seconds==w)&(p.source.isin(['esc50','starss23']))]
            d=sub.pivot(index=['split','window_id','recording','target'],columns='source',values='prediction').reset_index()
            dev=d[d.split=='dev'];weight=min(np.linspace(0,1,11),key=lambda a:macro_mae(dev.target,a*dev.esc50+(1-a)*dev.starss23,dev.recording))
            weights.append(dict(variant=name,seconds=w,esc50_weight=weight))
            for en,a in [('source_average',.5),('dev_source_weight',weight)]:
                for r in d.to_dict('records'):ensembles.append(dict(variant=name,source=en,seconds=w,**{k:r[k] for k in ('split','window_id','recording','target')},prediction=a*r['esc50']+(1-a)*r['starss23']))
    ens=pd.DataFrame(ensembles);ens.to_csv(out/'ensemble_predictions.csv',index=False);dump(out/'ensemble_weights.json',weights)
    em=[]
    for key,g in ens.groupby(['variant','source','seconds','split']):em.append(dict(zip(['variant','source','seconds','split'],key),**score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(em).to_csv(out/'ensemble_comparison.csv',index=False)
    # Training distribution changed as a consequence of removing label rejection, disclose it.
    dist=[]
    for label in ('old','revised'):
        for sp in ('train','valid'):
            ss=paths(out,label,sp)
            for w in (3,5):
                y=np.array([occupancy(s['t'],s['xy'],(5-w)/2,(5+w)/2) for s in ss]);dist.append(dict(dataset=label,split=sp,seconds=w,n=len(y),mean=float(y.mean()),zero_fraction=float((y<=1e-7).mean())))
    for (sp,w),g in pd.read_csv(out/'evaluation_manifest.csv').groupby(['split','seconds']):dist.append(dict(dataset='evaluation',split=sp,seconds=w,n=len(g),mean=g.target.mean(),zero_fraction=(g.target<=1e-7).mean()))
    pd.DataFrame(dist).to_csv(out/'target_distribution.csv',index=False)


def report(out):
    findings=json.loads((out/'key_findings.json').read_text());main=findings['motion']['test'];matched=findings['motion_common_histogram']['test']
    train=pd.read_csv(out/'training.csv');c=json.loads((out/'motion_verification.json').read_text());selected=json.loads((out/'development_selection.json').read_text())
    def tab(file,query=None,cols=None):
        d=pd.read_csv(out/file)
        if query:d=d.query(query)
        if cols:d=d[cols]
        return d.to_html(index=False,float_format=lambda x:f'{x:.5f}')
    def img(name):return f'<img src="figures/{name}">' 
    motion=pd.DataFrame([dict(dataset=k,mean_speed=v['speed_mean'],q10=v['speed_quantiles'][0],median=v['speed_quantiles'][2],q90=v['speed_quantiles'][4],mean_turn=v['turn_mean'],straightness=v['straightness_mean']) for k,v in c.items()])
    motion.to_csv(out/'motion_summary.csv',index=False)
    text=f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>評価速度に合わせた人流・足音の再生成と再評価</title>
<style>body{{font:15px sans-serif;max-width:1500px;margin:35px auto;line-height:1.7;color:#162334}}table{{border-collapse:collapse;font-size:12px}}td,th{{border:1px solid #ccd2db;padding:5px}}img{{max-width:100%}}h2{{margin-top:2.5em}}.note{{background:#eef3f9;padding:16px}}</style>
<h1>評価速度に合わせた人流・足音の再生成と再評価</h1><p>2026年12月9日 / モノラル / SimpleCNN2・SimpleCNN2Sigmoid / 学習時拡張なし</p>
<h2>主要な結果</h2><p>追加雑音なし・相対／絶対メル・sigmoidの比較用8区間では、旧軌跡からのMAE低下は{main['improved_cells']}/4条件。音源・窓長を等重みで平均したMAEは{main['old_mean_mae']:.4f}→{main['new_mean_mae']:.4f}。人数ヒストグラムを揃えた対照では{matched['improved_cells']}/4条件で低下し、{matched['old_mean_mae']:.4f}→{matched['new_mean_mae']:.4f}。この4条件は独立な統計標本ではなく、集計は記述的な比較である。各条件・追加評価・定数予測・不確実性は下表に掲載する。</p>
<h2>変更点と実測</h2><p>旧軌跡の平均速度は評価と大きく違わなかったが、歩行速度が一人ごとに一定で、固定した旋回速度による円弧が多かった。さらに5秒の人数ラベルを均等化する採択処理が、軌跡分布を歪めていた。</p>
<p>新方式は評価15区間の粗い速度統計から人物ごとの速度中心と区間内変動幅を設定し、速度と角速度を独立の滑らかな確率過程で変化させる。マイクとの相対配置は独立にランダム化する。実軌跡そのものの再生や、人数ラベルによる軌跡の採否判定は行わない。生成に使用しない独立乱数で速度・旋回・直進性を事前調整し、学習用・検証用の実生成データで再確認した。</p>
{motion.to_html(index=False,float_format=lambda x:f'{x:.4f}')}
<p>速度は100ms座標を11点・2次Savitzky-Golayで平滑化し、1秒間の変位を0.5秒ごとに測定。角速度は速度0.15m/s超で評価。直進性は始終点距離／総移動距離。平均が近くても分位点は完全一致しない。評価の位置注釈は量子化されており、物理的な接地足の正解速度ではない。</p>
{img('motion_comparison.png')}{img('trajectories.png')}
<h2>再実行した範囲</h2><p>学習したモデルは{len(train)}本。ESC-50／STARSS23、3秒／5秒、通常出力／sigmoid、従来メル／相対・絶対メル、白色／有色ガウシアン雑音、低周波・PCEN・複数解像度特徴、録音分離した背景音、シミュレーション時の残響・周波数応答・歩ごとの変動、MSE／Huber／MAE、音源混合、768件／1536件、人数分布合わせを再評価した。旧軌跡対照も素材・特徴量・モデル・学習方法を揃えて再生成・再学習した。</p>
<p>基本のデータ数は学習1536軌跡・検証256軌跡。768件条件は学習を半減し、音源混合は両音源の各1536件、計3072音声を使う。中心条件は3seed、補助的な特徴・損失・室内条件の比較は1seed。開発スクリーニングで選んだ低周波メルは候補を固定した後に追加2seedも実行し、計3seedで確認した。確認後に別候補を選び直していない。全て最大60epoch、開発録音のMAEで早期停止。4ch、学習時のマスク・mixup・音量変更・Dropout、実評価ラベルを教師とする微調整は現在の制約に従い対象外とした。実行条件の全件は job_catalogue.json、学習記録は training.csv と各 history.csv に保存。</p>
<p>歩幅は従来と同じ学習用STARSS23由来の約0.20～0.47mから人物ごとに選び、移動距離が歩幅に達するごとに足音を置く。人物内のfoot_tagを固定。1mでの最大100ms RMS校正、素材の録音単位分離、距離1/rの振幅と伝搬遅延は維持した。評価録音の足音は学習素材に含めていない。ガウシアン雑音は従来同様、開発録音だけから推定した固定パワーを使用した。</p>
<h2>条件名の読み方</h2><p>legacy：従来の125～7500Hz対数メル、lowfreq：30～4000Hz、robust：絶対メル＋背景基準の相対メル、PCEN：絶対メル＋時間適応正規化、multires：FFT512／1024の組合せ。linear／sigmoidは最終出力だけの違い。robust_sigmoidは追加雑音なしの直接伝搬、white／coloredはそこに固定パワーの白色／有色Gaussianを加えた条件。domainは生成時だけの音量・時間幅・周波数応答・弱い反射・背景の変動。oldは旧軌跡を同じ学習方針で再実行した対照。</p>
<h2>旧軌跡からの変化</h2>{tab('paired_comparison.csv','control in ["old","old_distribution_dev"] and split!="dev"')}
<p>MAEは小さいほど良い。macro_gainは録音ごとの旧誤差−新誤差を平均し、正が改善。95%区間は録音単位bootstrap。軌跡修正には速度変動・旋回・配置・均等化の撤廃が含まれるため、差を速度だけの効果とは解釈できない。人数分布も変化するため、old_distribution_dev と distribution_dev の比較も追加した。この対照は0と0.2幅の正値5区間について同一の目標分布で復元抽出し、人数分布の違いを抑える。ただし区間内のラベル分布は完全には一致しない。特徴量の標準化も各条件の全合成学習集合から別々に推定しており、その差を含む。</p>
<h2>人数分布</h2>{tab('target_distribution.csv')}
<p>分布合わせは固定音声に対する復元抽出。devは開発ラベルで決定、testとexternalは評価ラベル分布が既知という参考上限で独立評価ではない。controlは同じ復元抽出方式で元の分布を保つ対照。音響の学習時拡張は使わない。</p>
<h2>主要条件：比較用8区間</h2>{tab('comparison.csv','split=="test" and variant in ["old","legacy_linear","legacy_sigmoid","robust_linear","robust_sigmoid","white","colored","distribution_dev","feature_lowfreq"]')}
<h2>主要条件：追加3区間</h2>{tab('comparison.csv','split=="external" and variant in ["old","legacy_linear","legacy_sigmoid","robust_linear","robust_sigmoid","white","colored","distribution_dev","feature_lowfreq"]')}
<h2>定数予測</h2>{tab('constant_baselines.csv')}
<p>追加評価は3区間中2区間が0であるため、0に偏ったモデルのMAEが低く見える。0予測などの定数基準、予測の散らばりと併せて確認する。accuracyという分類率ではなく、平均人数の回帰MAE・RMSE等を報告する。</p>
<h2>開発データでの選択</h2><p>初回スクリーニングの開発録音別MAEで固定し、追加seedでも確認した候補：{html.escape(selected['variant'])}。この選択には比較用・追加評価のスコアを使用しない。候補によってseed数が異なり、少数録音に対する探索なので確定的な優劣は主張しない。</p>
<h2>全条件の評価</h2>{tab('comparison.csv')}
<h2>音源アンサンブル</h2>{tab('ensemble_comparison.csv')}
<h2>補助診断</h2><p>以下は主評価と分離した感度分析。入力の音量変更は評価時だけで、学習時拡張ではない。半径変更はラベルの境界感度、録音別校正は評価録音の距離注釈を使う参考上限。affineは開発の実ラベルを使う後処理で、合成データだけのモデルとは区別する。ハイパーパラメータは開発録音を一つずつ外す検証で選ぶ。</p>
{tab('gain_stress.csv')}{tab('boundary_sensitivity.csv')}{tab('real_label_calibration.csv')}{tab('record_calibration_diagnostic.csv')}{tab('data_size_ensemble.csv')}
<h2>対数メルスペクトログラム：全パネル共通の色範囲</h2><p>16kHz、FFT512、hop160、64メル、30～4000Hz、HTK・メル正規化なし、ln(power+1e-10)。全データ・3秒／5秒とも色範囲は−23.02585～5.0で固定。音声ごとの最大値基準・RMS合わせ・特徴量標準化は描画に用いない。生成音は同じ軌跡の音源・雑音違い、評価音は全18区間を掲載。</p>
{img('logmel_5s.png')}{img('logmel_3s.png')}
<h2>解釈と制約</h2><p>速度・足音レベルの校正には依頼に従って評価情報を利用している。元15区間は9録音、比較用は8区間4録音、追加は3区間3録音に限られ、いずれも過去の実験で参照済み。未知データでの独立した性能保証ではない。追加3区間は今回の速度校正に含めていない。人数の定義は水平1m以内にいる注釈対象の歩行者の時間平均。歩いていない人の在室人数を測る実験ではない。</p>
<p>足音素材に元から入っている残響・雑音は完全には除去できない。背景や室内条件は実験条件として明示し、シミュレーション時に一度生成して保存した。速度の一致は音響伝達・靴・床・歩調の一致を保証しない。原結果は元の出力ディレクトリにそのまま保存した。</p>
<h2>全データと再現用ファイル</h2><ul>'''
    for p in sorted(out.glob('*.csv'))+sorted(out.glob('*.json')):text+=f'<li><a href="{p.name}">{p.name}</a></li>'
    text+='</ul></html>';(out/'report_ja.html').write_text(text)


def main():
    p=argparse.ArgumentParser();p.add_argument('--figures-only',action='store_true');a=p.parse_args()
    figures(OUT)
    if not a.figures_only:
        analyse(OUT)
        from tools.starss23.codex.speed_diagnostics import run
        run()
        report(OUT)
if __name__=='__main__':main()
