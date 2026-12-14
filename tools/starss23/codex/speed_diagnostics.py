"""Supplementary rerun diagnostics, kept separate from synthetic-only model scores."""
import json
import numpy as np
import pandas as pd
import torch
from tools.starss23.codex.speed_matched import OUT,BASE
from tools.starss23.codex.improve import evaluation_sets,crop_feature,model_for,macro_mae
from tools.starss23.codex.experiment import occupancy,score


def run():
    torch.set_num_threads(4);config=json.loads((BASE/'config.json').read_text())
    items=evaluation_sets(config,OUT)
    for i in items:i['y']=i['y'][0]
    by_id={i['id']:i for i in items};p=pd.read_csv(OUT/'predictions.csv');training=pd.read_csv(OUT/'training.csv')
    chosen=json.loads((OUT/'development_selection.json').read_text())['variant']
    families=list(dict.fromkeys(['robust_sigmoid',chosen]));gain=[];radius=[];cal=[];record=[]
    steps=pd.read_csv(Path(config['baseline_root'])/'calibration_steps.csv')
    levels=steps.groupby('recording').rms_at_1m.median().to_dict()
    reference=json.loads((BASE/'setup/calibration.json').read_text())['reference_rms_100ms_at_1m']
    for family in families:
        for (source,w),models in training[(training.variant==family)&(training.source.isin(['esc50','starss23']))].groupby(['source','seconds']):
            group=p[(p.variant==family)&(p.source==source)&(p.seconds==w)]
            dev=group[group.split=='dev']
            def fit(d,alpha):
                x,y=d.prediction.to_numpy(),d.target.to_numpy();a=float(np.clip((np.sum((x-x.mean())*(y-y.mean()))+alpha)/(np.sum((x-x.mean())**2)+alpha),0,3));return a,float(y.mean()-a*x.mean())
            def cv(alpha):
                errors=[]
                for rec in dev.recording.unique():
                    a,b=fit(dev[dev.recording!=rec],alpha);hold=dev[dev.recording==rec];errors.append(np.mean((np.clip(a*hold.prediction+b,0,1)-hold.target)**2))
                return float(np.mean(errors))
            alpha=min([.0001,.001,.01,.1,1,10],key=cv);a,b=fit(dev,alpha)
            for sp,g in group.groupby('split'):
                cal.append(dict(variant=family,source=source,seconds=w,split=sp,slope=a,intercept=b,alpha=alpha,method='Development-label affine calibration; separate from synthetic-only model',**score(g.target.to_numpy(),np.clip(a*g.prediction.to_numpy()+b,0,1))))
                if sp=='dev':continue
                for r in (.9,1,1.1):
                    y=np.array([occupancy(by_id[z.window_id]['t'],by_id[z.window_id]['xy']/r,(5-w)/2,(5+w)/2) for z in g.itertuples()]);radius.append(dict(variant=family,source=source,seconds=w,split=sp,radius_m=r,**score(y,g.prediction.to_numpy())))
            for sp in ('test','external'):
                sub=[i for i in items if i['split']==sp];y=np.array([occupancy(i['t'],i['xy'],(5-w)/2,(5+w)/2) for i in sub])
                predictions={db:[] for db in (-6,-3,0,3,6)};oracle=[]
                for ck in models.checkpoint:
                    c=torch.load(ck,map_location='cpu',weights_only=True);model=model_for(c['params'],c['variant']);model.load_state_dict(c['state_dict']);model.eval()
                    for db in predictions:
                        x=torch.from_numpy(np.stack([crop_feature(i['y']*10**(db/20),w,c['variant']['feature']) for i in sub]))
                        with torch.no_grad():predictions[db].append(model((x-c['mean'])/c['std']).numpy().ravel())
                    if sp=='test':
                        x=torch.from_numpy(np.stack([crop_feature(i['y']*(reference/levels[i['recording']]),w,c['variant']['feature']) for i in sub]))
                        with torch.no_grad():oracle.append(model((x-c['mean'])/c['std']).numpy().ravel())
                for db,pp in predictions.items():gain.append(dict(variant=family,source=source,seconds=w,split=sp,gain_db=db,**score(y,np.mean(pp,axis=0))))
                if oracle:record.append(dict(variant=family,source=source,seconds=w,split=sp,method='REFERENCE ONLY: per-evaluation-recording level using evaluation distance labels',**score(y,np.mean(oracle,axis=0))))
    for name,rows in [('gain_stress',gain),('boundary_sensitivity',radius),('real_label_calibration',cal),('record_calibration_diagnostic',record)]:pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)
    size=[];weights=[]
    for (source,w),g in p[p.variant.isin(['small_768','robust_sigmoid'])].groupby(['source','seconds']):
        d=g.pivot(index=['split','window_id','recording','target'],columns='variant',values='prediction').reset_index();dev=d[d.split=='dev']
        alpha=min(np.linspace(0,1,11),key=lambda a:macro_mae(dev.target,a*dev.small_768+(1-a)*dev.robust_sigmoid,dev.recording));weights.append(dict(source=source,seconds=w,small_weight=alpha))
        for sp,q in d.groupby('split'):size.append(dict(source=source,seconds=w,split=sp,small_weight=alpha,**score(q.target.to_numpy(),alpha*q.small_768.to_numpy()+(1-alpha)*q.robust_sigmoid.to_numpy())))
    pd.DataFrame(size).to_csv(OUT/'data_size_ensemble.csv',index=False)
    print('Supplementary gain, radius, level, affine and data-size diagnostics complete',flush=True)

from pathlib import Path
if __name__=='__main__':run()
