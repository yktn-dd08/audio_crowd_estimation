"""Audit motion/audio provenance, finite mono WAVs and aligned training labels."""
import json,sys,hashlib,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np
import pandas as pd
import soundfile as sf
from tools.starss23.codex.speed_matched import OUT,BASE
from tools.starss23.codex.experiment import occupancy,dump


def main():
    if not (OUT/'dataset_complete.json').exists():raise RuntimeError('Generation still running')
    records=pd.read_csv(OUT/'evaluation_manifest.csv').recording.unique()
    split=json.loads((BASE/'setup/split_audit.json').read_text())
    used=split['starss_train_recordings']+split['starss_valid_recordings']
    assert not set(records)&set(used)
    bg=pd.read_csv(OUT/'background_provenance.csv');assert not set(records)&set(bg.recording)
    source=pd.read_csv(BASE/'setup/source_split.csv')
    assert not set(source.query('split=="train"').sha256)&set(source.query('split=="valid"').sha256)
    peak=0.;finite=0;wav_count=0
    for p in sorted((OUT/'audio').glob('*/*/*/*.wav')):
        y,fs=sf.read(p,dtype='float32');assert y.ndim==1 and len(y)==80000 and fs==16000
        assert np.isfinite(y).all();peak=max(peak,float(abs(y).max()));wav_count+=1;finite+=len(y)
    features=[];repairs=[]
    for sp,count in [('train',1536),('valid',256)]:
        labels={};frames={}
        for kind in ('old','revised'):
            tt=[];ff={3:[],5:[]}
            for p in sorted((OUT/'trajectories'/kind/sp).glob('*.csv')):
                d=pd.read_csv(p);t=d.t.to_numpy();xy=d[['x','y']].to_numpy()
                tt.append([occupancy(t,xy,1,4),occupancy(t,xy,0,5)])
                for w in (3,5):
                    a=np.arange(w*100+1)/100+(5-w)/2
                    pos=np.stack([np.interp(a,t,xy[:,j]) for j in range(2)],1)
                    ff[w].append((np.linalg.norm(pos,axis=1)<=1).astype(np.float32))
            assert len(tt)==count;labels[kind]=np.array(tt);frames[kind]={w:np.stack(v) for w,v in ff.items()}
        for p in sorted((OUT/'features').glob(f'*_{sp}_*.npz')):
            kind='old' if '_old_' in p.name else 'revised';w=int(p.name.split('_')[2])
            with np.load(p) as d:x=d['x'];y=d['y'];fy=d['frame_y']
            assert len(x)==count and np.isfinite(x).all() and np.isfinite(y).all()
            np.testing.assert_allclose(y,labels[kind][:,int(w==5)],atol=1e-7)
            expected=frames[kind][w]
            if not np.array_equal(fy,expected):
                # Correct an unused auxiliary field in the first generated old-path caches.
                # SimpleCNN2 and its sigmoid version never read this field in the loss.
                assert kind=='old'
                np.savez_compressed(p,x=x,y=y,frame_y=expected);repairs.append(str(p))
            features.append(dict(path=str(p),shape=list(x.shape),target_min=float(y.min()),target_max=float(y.max())))
    f=OUT/'audit';f.mkdir(exist_ok=True)
    for name in ['source_split.csv','split_audit.json','gait.json','calibration.json','input_provenance.json']:
        shutil.copy2(BASE/'setup'/name,f/name)
    code=OUT/'reproduction_code';code.mkdir(exist_ok=True)
    for p in [p for p in Path('tools/starss23').rglob('*.py') if p.name != '__init__.py']:shutil.copy2(p,code/p.name)
    hashes=[]
    for p in [BASE/'setup/source_split.csv',BASE/'setup/gait.json',BASE/'setup/calibration.json',Path('workspace/starss23_auto_codex/starss23_gaussian_noise/noise_filter.npz'),Path('workspace/starss23_auto_codex/starss23_gaussian_noise/noise_calibration.json')]:hashes.append(dict(path=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    n=pd.read_csv(OUT/'noise_power_verification.csv').groupby('condition')[['power','expected']].mean()
    dump(OUT/'audit_verification.json',dict(evaluation_template_recording_overlap=[],evaluation_background_overlap=[],train_valid_template_hash_overlap=[],mono_wav_files=wav_count,finite_audio_samples=finite,maximum_absolute_sample=peak,features=features,input_hashes=hashes,noise_mean_power=n.to_dict(),auxiliary_old_frame_target_repairs=repairs,repair_effect='Only unused frame_y metadata; all trained models are mean-target CNN2, loss is unchanged. No waveform, mean target or input feature changed.'))
    print('Audited',wav_count,'mono WAVs and',len(features),'synthetic feature caches',flush=True)

if __name__=='__main__':main()
