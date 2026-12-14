"""STARSS23 comparison through the repository's existing three generation programs.

This orchestrates native entry points and adapts their saved outputs to CNN features.
It does not generate substitute random paths or synthesize substitute footsteps.
"""
from __future__ import annotations
import argparse,os,json,hashlib,logging,shutil
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/starss23-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/starss23-cache')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np,pandas as pd,soundfile as sf,scipy.signal as signal,torch
import geopandas as gpd
from shapely.geometry import Polygon,Point,LineString
from shapely import wkt
from simulation.crowd_trajectory import execute_json
from preprocess.footstep_sound import add_foot_tag
from simulation.crowd_audio import footstep_simulation_task
from simulation.util import CrowdSim,FootstepSound
from tools.starss23.codex.experiment import FS,dump,read_audio,reference_rms,occupancy
from tools.starss23.codex.improve import crop_feature,evaluation_sets,backgrounds,fit_one
from tools.starss23.codex.gaussian_noise import noise_pair
from tools.starss23.codex.distribution_match import make_profile
from tools.starss23.codex.speed_matched import describe,catalogue,evaluate

BASE=Path('workspace/starss23_auto_codex/starss23_improved');PREVIOUS=Path('workspace/starss23_auto_codex/starss23_speed_matched')
OUT=Path('workspace/starss23_auto_codex/starss23_existing_pipeline')
METHODS=['legacy','lowfreq','robust','pcen','multires']


def geometry(out):
    folder=out/'geometry';folder.mkdir(parents=True,exist_ok=True)
    room=Polygon([(-4,-4),(4,-4),(4,4),(-4,4)])
    gpd.GeoDataFrame({'id':[0]},geometry=[room],crs=3857).to_file(folder/'room.shp')
    height=json.loads((BASE/'setup/gait.json').read_text())['mic_height_m']
    gpd.GeoDataFrame({'id':[0],'height':[height]},geometry=[Point(0,0)],crs=3857).to_file(folder/'mic.shp')
    return room


def native_paths(out,count,seed,speed=.67,split='train'):
    raw=out/'native_trajectory'/split;raw.mkdir(parents=True,exist_ok=True)
    tasks={f'{i:04d}':dict(output_csv=str(raw/f'{i:04d}.csv'),random_seed=seed+i) for i in range(count)}
    cfg=dict(option='random',overwrite=False,param=dict(roi_shp=str(out/'geometry/room.shp'),person_num=120,start_time=0,end_time=30,
             v=speed,v_sigma=.1608210128198959,person_speed_sigma=.1882339731413595,dir_division=12,time_step=.1,
             datetime_str='2026-12-10 00:00:00'),task_list=tasks)
    p=out/f'trajectory_{split}.json';dump(p,cfg);execute_json(p)
    return sorted(raw.glob('*.csv'))


def crop_paths(files,count,seed,room):
    rng=np.random.default_rng(seed);rows=[];scenes=[];origins=[]
    for p in files:
        d=pd.read_csv(p)
        for r in d.itertuples():
            coords=np.asarray(wkt.loads(r.geom).coords)
            if not room.contains(Point(coords[-1])):coords=coords[:-1]
            if len(coords)<71:continue
            start=int(rng.integers(0,len(coords)-70));xy=coords[start:start+71]
            i=len(rows);t=np.arange(71)/10
            rows.append(dict(id=i,start_time='2026-12-10 00:00:00',geom=LineString(xy).wkt,time_step=.1))
            scenes.append(dict(t=t-1,xy=xy))
            origins.append(dict(scene_id=i,native_csv=str(p),native_id=r.id,crop_start_s=start*.1))
            if len(rows)==count:return pd.DataFrame(rows),scenes,pd.DataFrame(origins)
    raise RuntimeError(f'Only {len(rows)} usable native trajectories, need {count}')


def calibrate_bank(out):
    table=pd.read_csv(BASE/'setup/source_split.csv');folder=out/'step_library';folder.mkdir(exist_ok=True)
    # Native renderer's 1m direct-path transfer, including its fractional-delay filter.
    fixture=CrowdSim(Polygon([(-4,-4),(4,-4),(4,4),(-4,4)]),footstep_folder=str(folder),normalize_footsteps=False,n_jobs=1)
    fixture.set_microphone(np.array([[0.,0.,.05]]));room=fixture.create_room();room.add_source([1.,0.,.05],signal=np.array([1.]))
    room.compute_rir();h=np.asarray(room.rir[0][0]);np.save(out/'native_1m_rir.npy',h)
    reference=json.loads((BASE/'setup/calibration.json').read_text())['reference_rms_100ms_at_1m']
    audit=[]
    for r in table.itertuples():
        y=read_audio(r.normalized_path);received=signal.fftconvolve(y,h);gain=reference/reference_rms(received)
        path=folder/r.source/r.split/r.foot_tag/Path(r.normalized_path).name;path.parent.mkdir(parents=True,exist_ok=True)
        sf.write(path,y*gain,FS,subtype='FLOAT');z=read_audio(path)
        actual=reference_rms(signal.fftconvolve(z,h))
        assert abs(actual/reference-1)<1e-5
        audit.append(dict(source=r.source,split=r.split,foot_tag=r.foot_tag,path=str(path),input_path=r.normalized_path,
                          original_sha256=r.sha256,recording=r.recording,native_source_gain=float(gain),received_rms_at_1m=actual,reference=reference))
    pd.DataFrame(audit).to_csv(out/'source_split.csv',index=False)
    return pd.DataFrame(audit)


def prepare(out,counts=(1536,256)):
    out.mkdir(exist_ok=True,parents=True);room=geometry(out)
    old=json.loads((PREVIOUS/'motion_calibration.json').read_text())
    # The native random generator is calibrated before any audio/model evaluation.
    motion_path=out/'motion_settings.json'
    if motion_path.exists():motion=json.loads(motion_path.read_text())
    else:
        trial=[];speed=.67
        for trial_id in range(2):
            files=native_paths(out,384,741000, speed,split=f'calibration{trial_id}')
            _,scenes,_=crop_paths(files,192,90210,room);stats=describe(scenes)
            trial.append(dict(input_speed=speed,statistics=stats));speed*=old['reference_statistics']['speed_mean']/stats['speed_mean']
        motion=dict(v=speed,v_sigma=.1608210128198959,person_speed_sigma=.1882339731413595,dir_division=12,time_step=.1,
                    reference_statistics=old['reference_statistics'],calibration=trial,
                    policy='Same evaluation-based speed target and training-only stride/amplitude calibration; native random walk, no substituted or geometrically warped paths')
        dump(motion_path,motion)
    bank=calibrate_bank(out);gait=json.loads((BASE/'setup/gait.json').read_text());checks={}
    for sp,count,seed in [('train',counts[0],840000),('valid',counts[1],940000)]:
        n=int(np.ceil(count*2.0));files=native_paths(out,n,seed,motion['v'],split=sp)
        df,scenes,origins=crop_paths(files,count,seed+1000000,room)
        df.to_csv(out/f'{sp}_untagged.csv',index=False);origins.to_csv(out/f'{sp}_trajectory_origins.csv',index=False)
        checks[sp]=describe(scenes)
        for source in ('esc50','starss23'):
            entries=bank[(bank.source==source)&(bank.split==sp)]
            config={'config':{tag:dict(file=tag+'.wav',segment=[0,1],category='footsteps',type=('wood' if source=='esc50' else 'unknown'),flag=True) for tag in entries.foot_tag.unique()}}
            config_path=out/f'sound_{source}_{sp}.json';dump(config_path,config)
            tag_path=out/f'foottag_{source}_{sp}.json';dump(tag_path,dict(random_state=8100+(sp=='valid'),height=[170,170],foot_step=gait['step_length_m_q25_q75']))
            tagged=out/f'{source}_{sp}_tagged.csv';add_foot_tag(str(out/f'{sp}_untagged.csv'),str(tagged),str(config_path),str(tag_path))
            tags=pd.read_csv(tagged);native=out/'native_inputs'/source/sp;native.mkdir(parents=True,exist_ok=True)
            for r in tags.to_dict('records'):pd.DataFrame([r]).to_csv(native/f'{int(r["id"]):04d}.csv',index=False)
            assert tags.foot_step.between(*gait['step_length_m_q25_q75']).all()
            for condition,order in [('none',0),('domain',1)]:
                tasks={f'{i:04d}':dict(crowd_csv=str(native/f'{i:04d}.csv'),output_folder=str(out/'native_audio'/source/sp/f'{i:04d}'/condition),params=dict(random_seed=31000+i+(100000 if sp=='valid' else 0))) for i in range(count)}
                dump(out/f'audio_{source}_{sp}_{condition}.json',dict(roi_shp=str(out/'geometry/room.shp'),mic_shp=str(out/'geometry/mic.shp'),height=3.,max_order=order,snr=None,distance_list=[1],footstep_folder=str(out/'step_library'/source/sp),normalize_footsteps=False,normalize_output=False,n_jobs=1,output_duration=7,task_list=tasks))
    dump(out/'motion_verification.json',dict(evaluation=old['reference_statistics'],**checks))
    assert abs(checks['train']['speed_mean']/old['reference_statistics']['speed_mean']-1)<.1
    dump(out/'prepare_complete.json',dict(train=counts[0],valid=counts[1],entry_points=['simulation.crowd_trajectory.execute_json','preprocess.footstep_sound.add_foot_tag','simulation.crowd_audio.footstep_simulation_task']))


def simulate_native(out):
    for sp in ('train','valid'):
        for source in ('esc50','starss23'):
            for condition in ('none','domain'):
                p=out/f'audio_{source}_{sp}_{condition}.json';print('NATIVE AUDIO',p,flush=True);footstep_simulation_task(p)


def features(config,out):
    (out/'features').mkdir(exist_ok=True)
    if not (out/'additional_audio').exists():(out/'additional_audio').symlink_to((BASE/'additional_audio').resolve(),target_is_directory=True)
    items=evaluation_sets(config,out)
    for i in items:i['y']=i['y'][0]
    for sp in ('dev','test','external'):
        sub=[i for i in items if i['split']==sp]
        for w in (3,5):
            for method in METHODS:
                # Keep identical real evaluation inputs and labels to the previous experiment.
                path=PREVIOUS/'features'/f'real_{sp}_{w}_{method}.npz';shutil.copy2(path,out/'features'/path.name)
    bg=backgrounds(config,json.loads((BASE/'setup/split_audit.json').read_text()),out)
    nc=json.loads(Path('workspace/starss23_auto_codex/starss23_gaussian_noise/noise_calibration.json').read_text())
    with np.load('workspace/starss23_auto_codex/starss23_gaussian_noise/noise_filter.npz') as d:h=d['h']
    rows=[];noise_stats=[]
    for sp in ('valid','train'):
        df=pd.read_csv(out/f'{sp}_untagged.csv');count=len(df)
        for source in ('esc50','starss23'):
            tags=pd.read_csv(out/f'{source}_{sp}_tagged.csv')
            combos=[('none',m) for m in METHODS]+[('white','robust'),('colored','robust'),('background','legacy')]+[('domain',m) for m in METHODS if m!='legacy']
            store={(k,w,m):[] for k,m in combos for w in (3,5)};ys={3:[],5:[]};fy={3:[],5:[]}
            for i in range(count):
                folder=out/'native_audio'/source/sp/f'{i:04d}'
                y=read_audio(folder/'none/sim_mic0000.wav')[FS:6*FS]
                domain=read_audio(folder/'domain/sim_mic0000.wav')[FS:6*FS]
                assert len(y)==len(domain)==5*FS
                white,colored=noise_pair(np.random.default_rng(60000+i+100000*(sp=='valid')),5*FS,nc['noise_power'],h)
                audio=dict(none=y,white=y+white,colored=y+colored,background=y+bg[sp][i%len(bg[sp])][0],domain=domain)
                dst=out/'audio'/source/sp/f'{i:04d}';dst.mkdir(parents=True,exist_ok=True)
                for k,z in audio.items():sf.write(dst/f'{k}.wav',z,FS,subtype='FLOAT')
                d=pd.read_csv(folder/'none/crowd_mic0000.csv');xy=np.asarray(wkt.loads(df.iloc[i].geom).coords);t=np.arange(len(xy))*.1-1
                targets={}
                for w in (3,5):
                    start=1+(5-w)/2;target=float(d[(d.t>=start)&(d.t<start+w)].distance_1.sum()/w)
                    np.testing.assert_allclose(target,occupancy(t,xy,(5-w)/2,(5+w)/2),atol=1e-8)
                    targets[w]=target;ys[w].append(target)
                    ts=np.arange(w*100+1)/100+(5-w)/2
                    pos=np.stack([np.interp(ts,t,xy[:,j]) for j in range(2)],1);fy[w].append((np.linalg.norm(pos,axis=1)<=1).astype(np.float32))
                    for k,m in combos:store[k,w,m].append(crop_feature(audio[k],w,m))
                rows.append(dict(source=source,split=sp,scene_id=i,foot_tag=tags.iloc[i].foot_tag,foot_step=tags.iloc[i].foot_step,
                                 target3=targets[3],target5=targets[5]))
                for k,n in [('white',white),('colored',colored)]:noise_stats.append(dict(source=source,split=sp,scene_id=i,condition=k,power=float(np.mean(n.astype(float)**2)),expected=nc['noise_power']))
                if (i+1)%256==0:print('FEATURES',source,sp,i+1,flush=True)
            for (k,w,m),x in store.items():
                dest=out/'features'/f'{source}_{sp}_{w}_{k}_{m}.npz';temporary=dest.with_suffix('.writing.npz')
                np.savez_compressed(temporary,x=np.stack(x),y=np.asarray(ys[w],np.float32),frame_y=np.stack(fy[w]))
                temporary.replace(dest)
            del store
    pd.DataFrame(rows).to_csv(out/'simulation_manifest.csv',index=False);pd.DataFrame(noise_stats).to_csv(out/'noise_power_verification.csv',index=False)
    dump(out/'dataset_complete.json',dict(mono=True,online_augmentation=False,dropout=False,native_engine='pyroomacoustics through simulation.crowd_audio',domain_condition='Native max_order=1, same source steps and event seed. No custom reflection/EQ/time-stretch renderer.',source_split=str(out/'source_split.csv')))


def jobs():
    # Prior custom-renderer old-path controls remain archived, not recycled as native data.
    result=[j for j in catalogue() if j['variant']['kind']!='old']
    for source in ('esc50','starss23'):
        for w in (3,5):
            for seed in (1,2):result.append(dict(variant=dict(name='feature_lowfreq',kind='none',feature='lowfreq',model='sigmoid',loss='mse',augment=False),source=source,w=w,seed=seed,limit=None,profile=None))
    return result


def train(config,out,start=0,end=None):
    catalogue_jobs=jobs();dump(out/'job_catalogue.json',catalogue_jobs)
    for j in catalogue_jobs[start:end]:
        import time
        sources=('esc50','starss23') if j['source']=='mixed' else (j['source'],)
        needed=[out/'features'/f'{source}_{sp}_{j["w"]}_{j["variant"]["kind"]}_{j["variant"]["feature"]}.npz' for source in sources for sp in ('train','valid')]
        if j['profile']:needed.append(out/'features'/f'esc50_train_{j["w"]}_none_robust.npz')
        while not all(p.exists() for p in needed):
            if Path('/Users/ykitano/Desktop/work/git/audio_crowd_estimation/workspace/starss23_auto_codex/logs/starss23_native_features.log').exists() and 'Traceback' in Path('/Users/ykitano/Desktop/work/git/audio_crowd_estimation/workspace/starss23_auto_codex/logs/starss23_native_features.log').read_text():raise RuntimeError('Feature generation failed')
            time.sleep(2)
        profile=None
        if j['profile']:
            with np.load(out/'features'/f'esc50_train_{j["w"]}_none_robust.npz') as d:ty=d['y']
            if j['profile']=='control':ref=ty;name='balanced_control'
            else:
                with np.load(out/'features'/f'real_{j["profile"]}_{j["w"]}_robust.npz') as d:ref=d['y']
                name=j['profile']
            profile=make_profile(ty,ref,name);dump(out/f'profile_{j["source"]}_{j["w"]}_{j["profile"]}.json',profile)
        fit_one(config,out,j['source'],j['w'],j['variant'],j['seed'],'native',60,j['limit'],profile)


def collect(out):
    rows=[]
    for j in jobs():
        name=f'native_{j["source"]}_{j["w"]}_{j["variant"]["name"]}_{j["seed"]}'
        p=out/'models'/name/'done.json'
        if not p.exists():raise RuntimeError('Missing model '+name)
        rows.append(json.loads(p.read_text()))
    tr=pd.DataFrame(rows);tr.to_csv(out/'training.csv',index=False);evaluate(out,tr)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','audio','features','train','evaluate','all'],default='all');parser.add_argument('--start',type=int,default=0);parser.add_argument('--end',type=int);a=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True);config=json.loads((BASE/'config.json').read_text());torch.set_num_threads(4)
    dump(OUT/'config.json',dict(config,epochs=60,learning_rate=.0007,batch_size=64,train_scenes=1536,valid_scenes=256,data_seed=840000,valid_data_seed=940000,foot_tag_train_seed=8100,foot_tag_valid_seed=8101,output_root=str(OUT),existing_pipeline=True,mono=True,online_augmentation=False,
        frozen_confirmed_family='feature_lowfreq',native_basic_max_order=0,native_domain_max_order=1,model_jobs=len(jobs()),
        excluded_conditions=['old custom random trajectories and custom-renderer controls'],amplitude_policy='Native 1m transfer calibrated; both input std and output peak normalization disabled'))
    if a.stage in ('all','prepare') and not (OUT/'prepare_complete.json').exists():prepare(OUT)
    if a.stage in ('all','audio'):simulate_native(OUT)
    if a.stage in ('all','features') and not (OUT/'dataset_complete.json').exists():features(config,OUT)
    if a.stage in ('all','train'):train(config,OUT,a.start,a.end)
    if a.stage in ('all','evaluate'):collect(OUT)

if __name__=='__main__':main()
