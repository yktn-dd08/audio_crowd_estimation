"""Motion-calibrated mono simulation and a reproducible, augmentation-free rerun."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.signal as sig
from scipy.optimize import least_squares
import soundfile as sf
import torch
from tools.starss23.codex.experiment import FS,dump,read_audio,simulate,occupancy,score,reference_rms
from tools.starss23.codex.improve import (balanced_scenes,evaluation_sets,crop_feature,fit_one,model_for,macro_mae,
                                      denoise_step,backgrounds,augmented_audio)
from tools.starss23.codex.gaussian_noise import noise_pair
from tools.starss23.codex.distribution_match import make_profile
from tools.common.trajectory import motion_stats

BASE=Path('workspace/starss23_auto_codex/starss23_improved')
OUT=Path('workspace/starss23_auto_codex/starss23_speed_matched')
METHODS=['legacy','lowfreq','robust','pcen','multires']



def describe(scenes):
    stats=[motion_stats(s['t'],s['xy']) for s in scenes]
    v=np.concatenate([s['speed'] for s in stats]);r=np.concatenate([s['turn'] for s in stats])
    straight=np.array([s['straightness'] for s in stats])
    return dict(speed_mean=float(v.mean()),speed_quantiles=np.quantile(v,[.1,.25,.5,.75,.9]).tolist(),
                turn_mean=float(r.mean()),turn_quantiles=np.quantile(r,[.1,.25,.5,.75,.9]).tolist(),
                straightness_mean=float(straight.mean()),straightness_quantiles=np.quantile(straight,[.1,.25,.5,.75,.9]).tolist())


def random_scenes(rng,count,gait,calibration,parameters):
    """Independent smooth speed/heading processes, no copied paths or label rejection."""
    scale,turn_scale,turn_tau=parameters
    t=np.arange(-1,6.00001,.1);n=len(t);dt=.1
    centers=np.array(calibration['window_speed_means'])
    speed_sd=calibration['within_window_speed_sd']
    scenes=[]
    for _ in range(count):
        center=max(.03,float(rng.choice(centers)+rng.normal(0,.035)))
        # Reflected OU speed permits slowdown/stops without negative velocity.
        rho=np.exp(-dt/.8);z=np.zeros(n);z[0]=rng.normal()
        for k in range(1,n):z[k]=rho*z[k-1]+np.sqrt(1-rho*rho)*rng.normal()
        speed=scale*np.maximum(0,center+speed_sd*z)
        # Curvature changes sign; no fixed endless circle and no occupancy rejection.
        rho=np.exp(-dt/turn_tau);omega=np.zeros(n);omega[0]=rng.normal()
        for k in range(1,n):omega[k]=rho*omega[k-1]+np.sqrt(1-rho*rho)*rng.normal()
        omega*=turn_scale
        heading=rng.uniform(-np.pi,np.pi)+np.cumsum(omega)*dt
        xy=np.cumsum(np.stack([np.cos(heading),np.sin(heading)],1)*speed[:,None]*dt,axis=0)
        anchor=rng.uniform(0,5);xy-=np.array([np.interp(anchor,t,xy[:,j]) for j in range(2)])
        radius=rng.uniform(0,2.0) if rng.random()<.8 else rng.uniform(2.5,4)
        angle=rng.uniform(-np.pi,np.pi);xy+=radius*np.array([np.cos(angle),np.sin(angle)])
        step=float(rng.uniform(*gait['step_length_m_q25_q75']))
        arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        step_t=np.interp(np.arange(rng.uniform(0,step),arc[-1],step),arc,t)
        scenes.append(dict(t=t.copy(),xy=xy,steps_t=step_t,foot_step=step,speed=float(speed.mean()),
                           target3=occupancy(t,xy,1,4),target5=occupancy(t,xy,0,5)))
    return scenes


def calibration(config,out):
    real=[];rows=[]
    table=pd.read_csv(Path(config['evaluation_root'])/'data/primary_nonoverlap_5s.csv')
    for wid in table.window_id:
        d=pd.read_csv(Path(config['evaluation_root'])/'clips'/wid/'trajectory.csv')
        s=dict(t=d.clip_time_s.to_numpy(),xy=d[['x_m','y_m']].to_numpy());real.append(s)
        m=motion_stats(**s);rows.append(dict(window_id=wid,speed_mean=float(m['speed'].mean()),speed_sd=float(m['speed'].std()),straightness=m['straightness']))
    stats=describe(real);r=pd.DataFrame(rows);r.to_csv(out/'evaluation_motion_per_window.csv',index=False)
    c=dict(window_speed_means=r.speed_mean.tolist(),within_window_speed_sd=float(np.sqrt(np.mean(r.speed_sd**2))),
           calibration_window_ids=table.window_id.tolist(),reference_statistics=stats,
           policy='Coarse kinematic statistics of the 15 original evaluation position annotations, explicitly requested by user. Additional 3 windows excluded. No recorded paths replayed; no audio used in motion fitting.',
           estimator='100ms grid, 11-point quadratic Savitzky-Golay, 1s chord at 0.5s spacing; turns exclude speed<0.15m/s')
    gait=json.loads((BASE/'setup/gait.json').read_text())
    # Fit motion only, before audio/training; fixed independent calibration seeds.
    def residual(p):
        d=describe(random_scenes(np.random.default_rng(90210),384,gait,c,p))
        return np.array([(d['speed_mean']-stats['speed_mean'])/.08,
                         (d['turn_mean']-stats['turn_mean'])/.15,
                         (d['straightness_mean']-stats['straightness_mean'])/.08])
    opt=least_squares(residual,[1.08,1.05,.35],bounds=([.7,.1,.1],[1.5,3,3]),diff_step=.02,max_nfev=35)
    c['parameters']=opt.x.tolist();c['calibration_residual']=residual(opt.x).tolist()
    dump(out/'motion_calibration.json',c)
    return c


def generate(config,out):
    out.mkdir(exist_ok=True,parents=True);(out/'features').mkdir(exist_ok=True)
    if not (out/'additional_audio').exists():(out/'additional_audio').symlink_to((BASE/'additional_audio').resolve(),target_is_directory=True)
    items=evaluation_sets(config,out)
    for i in items:i['y']=i['y'][0]
    for split in ('dev','test','external'):
        sub=[i for i in items if i['split']==split]
        for w in (3,5):
            for method in METHODS:
                np.savez_compressed(out/'features'/f'real_{split}_{w}_{method}.npz',
                    x=np.stack([crop_feature(i['y'],w,method) for i in sub]),
                    y=np.array([occupancy(i['t'],i['xy'],(5-w)/2,(5+w)/2) for i in sub],np.float32),
                    recording=np.array([i['recording'] for i in sub]),window_id=np.array([i['id'] for i in sub]))
    c=json.loads((out/'motion_calibration.json').read_text()) if (out/'motion_calibration.json').exists() else calibration(config,out);gait=json.loads((BASE/'setup/gait.json').read_text())
    table=pd.read_csv(BASE/'setup/source_split.csv');bank={}
    for (src,sp),g in table.groupby(['source','split']):
        bank[src,sp]=[dict(y=read_audio(r.normalized_path),clean=denoise_step(read_audio(r.normalized_path)),tag=r.foot_tag,
                           path=r.normalized_path,original_sha256=r.sha256) for r in g.itertuples()]
    for entries in bank.values():
        for e in entries:e['clean']*=reference_rms(e['y'])/max(reference_rms(e['clean']),1e-9)
    audit=json.loads((BASE/'setup/split_audit.json').read_text())
    bg=backgrounds(config,audit,out)
    noise=json.loads(Path('workspace/starss23_auto_codex/starss23_gaussian_noise/noise_calibration.json').read_text())
    with np.load('workspace/starss23_auto_codex/starss23_gaussian_noise/noise_filter.npz') as d:h=d['h']
    checks={'evaluation':c['reference_statistics']};manifest=[];noise_rows=[]
    for sp,count in [('train',1536),('valid',256)]:
        scenes=random_scenes(np.random.default_rng(20261209+(sp=='valid')),count,gait,c,c['parameters'])
        checks[sp]=describe(scenes)
        # Same old algorithm / source templates: current-policy ablation, not a historical augmented model.
        old=balanced_scenes(np.random.default_rng(1800+(sp=='valid')),count,gait)
        checks['old_'+sp]=describe(old)
        for label,ss in [('revised',scenes),('old',old)]:
            for i,s in enumerate(ss):
                folder=out/'trajectories'/label/sp;folder.mkdir(parents=True,exist_ok=True)
                pd.DataFrame(dict(t=s['t'],x=s['xy'][:,0],y=s['xy'][:,1])).to_csv(folder/f'{i:04d}.csv',index=False)
        for source in ('esc50','starss23'):
            rng=np.random.default_rng(31000+(sp=='valid'));old_rng=np.random.default_rng(31000+(sp=='valid'));drng=np.random.default_rng(73100+(sp=='valid'))
            combos=[('none',m) for m in METHODS]+[('white','robust'),('colored','robust'),('background','legacy')]+[('domain',m) for m in METHODS if m!='legacy']+[('old','robust')]
            store={(k,w,m):[] for k,m in combos for w in (3,5)};targets={3:[],5:[]};fy={3:[],5:[]};old_fy={3:[],5:[]};old_y={3:[],5:[]}
            for i,s in enumerate(scenes):
                y,tag,events=simulate(s,bank[source,sp],gait['mic_height_m'],rng)
                oy,_,oe=simulate(old[i],bank[source,sp],gait['mic_height_m'],old_rng)
                white,colored=noise_pair(np.random.default_rng(60000+i+100000*(sp=='valid')),5*FS,noise['noise_power'],h)
                background=bg[sp][drng.integers(len(bg[sp]))]
                domain,_,de=augmented_audio(s,bank[source,sp],gait['mic_height_m'],background,drng)
                audio=dict(none=y,white=y+white,colored=y+colored,background=y+background[0],domain=domain[0],old=oy)
                folder=out/'audio'/source/sp/f'{i:04d}';folder.mkdir(parents=True,exist_ok=True)
                for k,a in audio.items():sf.write(folder/f'{k}.wav',a,FS,subtype='FLOAT')
                dump(folder/'footstep_info.json',dict(direct=events,domain=de,old=oe))
                for k,n in [('white',white),('colored',colored)]:noise_rows.append(dict(source=source,split=sp,scene_id=i,condition=k,power=float(np.mean(n.astype(float)**2)),expected=noise['noise_power']))
                for w in (3,5):
                    targets[w].append(s['target'+str(w)]);old_y[w].append(old[i]['target'+str(w)])
                    ts=np.arange(w*100+1)/100+(5-w)/2
                    xy=np.stack([np.interp(ts,s['t'],s['xy'][:,j]) for j in range(2)],1)
                    fy[w].append((np.linalg.norm(xy,axis=1)<=1).astype(np.float32))
                    oxy=np.stack([np.interp(ts,old[i]['t'],old[i]['xy'][:,j]) for j in range(2)],1)
                    old_fy[w].append((np.linalg.norm(oxy,axis=1)<=1).astype(np.float32))
                    for k,m in combos:store[k,w,m].append(crop_feature(audio[k],w,m))
                manifest.append(dict(source=source,split=sp,scene_id=i,foot_tag=tag,foot_step=s['foot_step'],speed=s['speed'],target3=s['target3'],target5=s['target5']))
                if (i+1)%256==0:print('generated',source,sp,i+1,flush=True)
            for (k,w,m),x in store.items():
                np.savez_compressed(out/'features'/f'{source}_{sp}_{w}_{k}_{m}.npz',x=np.stack(x),y=np.array(old_y[w] if k=='old' else targets[w],np.float32),frame_y=np.stack(old_fy[w] if k=='old' else fy[w]))
            del store
    dump(out/'motion_verification.json',checks)
    pd.DataFrame(manifest).to_csv(out/'simulation_manifest.csv',index=False)
    pd.DataFrame(noise_rows).to_csv(out/'noise_power_verification.csv',index=False)
    dump(out/'dataset_complete.json',dict(train=1536,valid=256,mono=True,augmentation_at_training=False,dropout=False,calibration=c))


def variant(name,kind='none',feature='robust',model='sigmoid',loss='mse'):
    return dict(name=name,kind=kind,feature=feature,model=model,loss=loss,augment=False)


def catalogue():
    jobs=[]
    def add(v,seeds=(0,1,2),sources=('esc50','starss23'),limit=None,profile=None):
        for s in sources:
            for w in (3,5):
                for seed in seeds:jobs.append(dict(variant=v,source=s,w=w,seed=seed,limit=limit,profile=profile))
    # Full multi-seed factorial for original output/feature and Gaussian comparisons.
    for f in ('legacy','robust'):
        for m in ('linear','sigmoid'):add(variant(f+'_'+m,feature=f,model=m))
    for k in ('white','colored','old'):add(variant(k,kind=k))
    for f in ('lowfreq','pcen','multires'):add(variant('feature_'+f,feature=f),seeds=(0,))
    add(variant('background',kind='background',feature='legacy'),seeds=(0,))
    for f in ('lowfreq','robust','pcen','multires'):add(variant('domain_'+f,kind='domain',feature=f),seeds=(0,))
    for loss in ('huber','mae'):add(variant('loss_'+loss,loss=loss),seeds=(0,))
    for p in ('control','dev','test','external'):add(variant('distribution_'+p),profile=p)
    for k in ('none','white','colored'):add(variant('mixed_'+k,kind=k),sources=('mixed',))
    add(variant('small_768'),limit=768)
    return jobs


def train(config,out):
    jobs=catalogue();dump(out/'job_catalogue.json',jobs)
    results=[]
    for j in jobs:
        profile=None
        if j['profile']:
            with np.load(out/'features'/f'esc50_train_{j["w"]}_none_robust.npz') as d:ty=d['y']
            if j['profile']=='control':ref=ty;name='balanced_control'
            else:
                with np.load(out/'features'/f'real_{j["profile"]}_{j["w"]}_robust.npz') as d:ref=d['y']
                name=j['profile']
            profile=make_profile(ty,ref,name)
            dump(out/f'profile_{j["w"]}_{j["profile"]}.json',profile)
        r=fit_one(config,out,j['source'],j['w'],j['variant'],j['seed'],'rerun',60,j['limit'],profile)
        results.append(r);pd.DataFrame(results).to_csv(out/'training.csv',index=False)
    evaluate(out,pd.DataFrame(results))


def evaluate(out,training):
    rows=[]
    for r in training.to_dict('records'):
        c=torch.load(r['checkpoint'],map_location='cpu',weights_only=True)
        assert not c['variant']['augment'] and 'gain_db' not in c['variant']
        model=model_for(c['params'],c['variant']);model.load_state_dict(c['state_dict']);model.eval()
        for sp in ('dev','test','external'):
            with np.load(out/'features'/f'real_{sp}_{r["seconds"]}_{c["variant"]["feature"]}.npz') as d:
                with torch.no_grad():p=model((torch.from_numpy(d['x'])-c['mean'])/c['std']).numpy().ravel()
                for wid,rec,y,pred in zip(d['window_id'],d['recording'],d['y'],p):rows.append(dict(variant=r['variant'],source=r['source'],seconds=r['seconds'],seed=r['seed'],split=sp,window_id=wid,recording=rec,target=float(y),prediction=float(pred)))
    raw=pd.DataFrame(rows);raw.to_csv(out/'predictions_per_seed.csv',index=False)
    p=raw.groupby(['variant','source','seconds','split','window_id','recording','target']).prediction.mean().reset_index()
    p.to_csv(out/'predictions.csv',index=False)
    metrics=[]
    for key,g in p.groupby(['variant','source','seconds','split']):metrics.append(dict(zip(['variant','source','seconds','split'],key),n=len(g),recording_macro_mae=macro_mae(g.target,g.prediction,g.recording),**score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(metrics).to_csv(out/'comparison.csv',index=False)
    # Development-only selection; test/external label-oracle resampling is never eligible.
    eligible=pd.DataFrame(metrics).query('split=="dev" and source!="mixed" and variant not in ["distribution_test","distribution_external","old","old_distribution_dev"]')
    rank=eligible.groupby('variant').recording_macro_mae.mean().sort_values()
    dump(out/'development_selection.json',dict(variant=rank.index[0],ranking=rank.to_dict(),rule='Development recording-macro MAE, equal source/duration weight; screening families have 1 seed, main families 3. Exploratory comparison, not nested validation.'))


def main():
    a=argparse.ArgumentParser();a.add_argument('--stage',default='all',choices=['all','data','train','evaluate']);args=a.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);config=json.loads((BASE/'config.json').read_text());torch.set_num_threads(4)
    dump(OUT/'config.json',dict(config,data_seed=20261209,validation_data_seed=20261210,motion_calibration_seed=90210,source_setup_root=str(BASE),output_root=str(OUT),motion_policy='matched stochastic speed and turning; independent placement; no occupancy rejection',online_augmentation=False,dropout=False))
    if args.stage in ('all','data') and not (OUT/'dataset_complete.json').exists():generate(config,OUT)
    if args.stage in ('all','train'):train(config,OUT)
    if args.stage=='evaluate':evaluate(OUT,pd.read_csv(OUT/'training.csv'))

if __name__=='__main__':main()
