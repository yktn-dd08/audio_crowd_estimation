"""Summarize saved epoch histories without retraining or inventing missing losses."""
import os,json,html
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/starss23-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/starss23-cache')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('workspace/starss23_auto_codex/starss23_speed_matched');OUT=ROOT/'learning_curves'

def main():
    OUT.mkdir(exist_ok=True);train=pd.read_csv(ROOT/'training.csv');rows=[];summary=[]
    for r in train.to_dict('records'):
        h=pd.read_csv(Path(r['checkpoint']).parent/'history.csv');checkpoint=json.loads((Path(r['checkpoint']).parent/'done.json').read_text())
        loss='huber_delta_0.15' if r['variant']=='loss_huber' else 'mae' if r['variant']=='loss_mae' else 'mse'
        for k in ('name','variant','source','seconds','seed','train_scenes','best_epoch'):h[k]=r[k]
        h['loss_function']=loss;rows.append(h)
        first=h.iloc[0];last=h.iloc[-1];best=h[h.epoch==r['best_epoch']].iloc[0]
        summary.append({**{k:r[k] for k in ('name','variant','source','seconds','seed','train_scenes','best_epoch','epochs_run')},'loss_function':loss,
          **{f'{key}_{position}':float(row[key]) for key in ('train_loss','synthetic_valid_mae','dev_macro_mae') for position,row in [('first',first),('selected',best),('last',last)]},
          'mean_unique_scenes_per_epoch':float(h.sampled_unique_scenes.mean())})
    history=pd.concat(rows,ignore_index=True);summary=pd.DataFrame(summary)
    history.to_csv(OUT/'all_epoch_histories.csv',index=False);summary.to_csv(OUT/'model_history_summary.csv',index=False)
    final=pd.read_csv(ROOT/'metrics_per_seed.csv');final['mse']=final.rmse**2;final.to_csv(OUT/'best_checkpoint_real_metrics.csv',index=False)
    colors=['#2364aa','#e68a2e','#2e8b57'];images=[]
    for family,g in history.groupby('variant',sort=True):
        conditions=list(g[['source','seconds']].drop_duplicates().sort_values(['source','seconds']).itertuples(index=False,name=None))
        fig,axes=plt.subplots(len(conditions),3,figsize=(14,3.0*len(conditions)),squeeze=False,layout='constrained')
        loss=g.loss_function.iloc[0]
        for row,(source,seconds) in enumerate(conditions):
            sub=g[(g.source==source)&(g.seconds==seconds)]
            for col,(field,title) in enumerate([('train_loss',f'Training objective ({loss.upper()})'),('synthetic_valid_mae','Synthetic validation MAE'),('dev_macro_mae','Real development recording-macro MAE')]):
                ax=axes[row,col]
                for seed,h in sub.groupby('seed'):
                    ax.plot(h.epoch,h[field],color=colors[int(seed)],label=f'seed {seed}',lw=1.5)
                    b=h[h.epoch==h.best_epoch.iloc[0]].iloc[0];ax.scatter(b.epoch,b[field],color=colors[int(seed)],s=28,marker='o',edgecolor='white',zorder=4)
                ax.set_title(f'{source}, {seconds}s | {title}',fontsize=9)
                ax.set_xlabel('Epoch');ax.set_ylabel(loss.upper() if col==0 else 'MAE [people]');ax.grid(alpha=.25);ax.set_ylim(bottom=0)
                if row==0:ax.legend(fontsize=8)
        fig.suptitle(f'{family}: saved histories; markers = checkpoint chosen on real development MAE',fontsize=13)
        path=OUT/f'{family}.png';fig.savefig(path,dpi=160);plt.close(fig);images.append((family,path))
    example=history[(history.variant=='feature_lowfreq')&(history.source=='esc50')&(history.seconds==5)]
    fig,axes=plt.subplots(1,3,figsize=(14,3.8),layout='constrained')
    for ax,field,title in zip(axes,['train_loss','synthetic_valid_mae','dev_macro_mae'],['Training MSE','Synthetic validation MAE','Real development recording-macro MAE']):
        for seed,h in example.groupby('seed'):
            ax.plot(h.epoch,h[field],label=f'seed {seed}',color=colors[int(seed)])
            b=h[h.epoch==h.best_epoch.iloc[0]].iloc[0];ax.scatter(b.epoch,b[field],color=colors[int(seed)],edgecolor='white',zorder=3)
        ax.set_title(title,fontsize=10);ax.set_xlabel('Epoch');ax.set_ylabel('MSE' if field=='train_loss' else 'MAE [people]');ax.set_ylim(bottom=0);ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('ESC-50, 5s, low-frequency mel + sigmoid | markers = selected epoch',fontsize=12)
    fig.savefig(OUT/'example_esc50_5s.png',dpi=170);plt.close(fig)
    d=summary[summary.variant=='feature_lowfreq']
    stats=dict(models=len(train),epoch_rows=len(history),actual_epochs_min=int(train.epochs_run.min()),actual_epochs_median=float(train.epochs_run.median()),actual_epochs_max=int(train.epochs_run.max()),best_epoch_median=float(train.best_epoch.median()),best_epoch_one_models=int((train.best_epoch==1).sum()),best_epoch_at_most_three_models=int((train.best_epoch<=3).sum()),selected_family=dict(train_loss_first_mean=float(d.train_loss_first.mean()),train_loss_last_mean=float(d.train_loss_last.mean()),synthetic_valid_mae_first_mean=float(d.synthetic_valid_mae_first.mean()),synthetic_valid_mae_last_mean=float(d.synthetic_valid_mae_last.mean()),dev_macro_mae_first_mean=float(d.dev_macro_mae_first.mean()),dev_macro_mae_selected_mean=float(d.dev_macro_mae_selected.mean()),dev_macro_mae_last_mean=float(d.dev_macro_mae_last.mean())),missing='No per-epoch synthetic-validation MSE, real-development MSE, final test or additional-evaluation histories were saved. Only best checkpoints were retained. Training objective is averaged over minibatches while parameters change; validation MAEs are evaluated at epoch end.')
    (OUT/'summary.json').write_text(json.dumps(stats,indent=2,ensure_ascii=False))
    text='''<!doctype html><html lang="ja"><meta charset="utf-8"><title>学習サンプル数とエポック別履歴</title><style>body{font:15px sans-serif;margin:32px auto;max-width:1400px;line-height:1.7}img{max-width:100%}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #bbb;padding:5px}</style><h1>学習サンプル数とエポック別履歴</h1><p>2026年12月10日。再学習せず、保存済み222モデルの履歴を集計。</p><h2>サンプル数</h2><p>基本は音源ごとに学習1536件・合成検証256件。学習768件の比較条件、両音源を混ぜる学習3072件・合成検証512件の条件もある。3秒は5秒音声の中央切り出しで、独立に生成した別軌跡ではない。音源間も同じ1536軌跡を共有し、乱数3種類は同じ学習データを用いる。人数分布合わせも新規データ生成ではなく、1536件から毎epoch1536回復元抽出する。</p><p>各窓長の実録音は開発7区間・5録音、比較用8区間・4録音、追加3区間・3録音。合計18区間。3秒と5秒は同じ元区間であり、独立な36区間ではない。</p><h2>記録した指標と制約</h2><p>学習は基本MSE、loss_huber条件はHuber(delta=0.15)、loss_mae条件はMAE。学習損失は更新中のミニバッチ値の平均。合成検証と実開発はepoch終了時のMAEであり、学習MSEと直接大小比較できない。実開発は録音ごとのMAEを等重みで平均した値。マーカーはこの実開発MAEで選んだepoch。</p><p>エポック別の検証MSE、比較用testと追加評価の損失は保存していない。最良checkpointだけが保存されているため、後から全epochの値を復元することはできない。testと追加評価はepoch選択に使わず、最良checkpointで評価した。</p><p>最大60epoch、開発指標の改善が12epochないと停止。今回のモデル数は222であり、これは学習サンプル数ではない。</p><p><a href="all_epoch_histories.csv">全エポックの履歴CSV</a> / <a href="model_history_summary.csv">各モデルの初回・採用・最終epoch</a> / <a href="best_checkpoint_real_metrics.csv">最良checkpointの実録音MSE・MAE</a></p><h2>開発で選んだ低周波メル条件</h2>'''
    text+=d[['source','seconds','seed','best_epoch','epochs_run','train_loss_first','train_loss_last','dev_macro_mae_selected','dev_macro_mae_last']].to_html(index=False,float_format=lambda x:f'{x:.5f}')
    for family,path in images:text+=f'<h2>{html.escape(family)}</h2><img src="{path.name}">'
    (OUT/'index.html').write_text(text+'</html>')
    print(json.dumps(stats,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
