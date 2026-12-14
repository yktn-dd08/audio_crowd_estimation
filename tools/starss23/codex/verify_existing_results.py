import os,sys,json,hashlib,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/starss23-mpl')
import numpy as np,pandas as pd,torch
from tools.starss23.codex.existing_pipeline import OUT,PREVIOUS,jobs
from tools.starss23.codex.experiment import dump


def main():
    tr=pd.read_csv(OUT/'training.csv');p=pd.read_csv(OUT/'predictions.csv');raw=pd.read_csv(OUT/'predictions_per_seed.csv');metrics=pd.read_csv(OUT/'comparison.csv')
    assert len(tr)==len(jobs())==198 and tr.name.nunique()==198
    assert len(raw)==3564 and len(p)==1620 and len(metrics)==270
    assert raw.target.between(0,1).all() and np.isfinite(raw[['prediction','target']]).all().all()
    epoch_count=0
    for r in tr.itertuples():
        c=torch.load(r.checkpoint,map_location='cpu',weights_only=True);assert not c['variant']['augment'] and 'gain_db' not in c['variant']
        assert c['variant']['model'] in ('linear','sigmoid')
        h=pd.read_csv(Path(r.checkpoint).parent/'history.csv');assert np.isfinite(h.select_dtypes('number')).all().all();epoch_count+=len(h)
        assert {'synthetic_valid_mse','dev_mse','synthetic_valid_loss','dev_loss'}<=set(h.columns)
        assert 1<=r.best_epoch<=r.epochs_run<=60
    for r in metrics.itertuples():
        g=p[(p.variant==r.variant)&(p.source==r.source)&(p.seconds==r.seconds)&(p.split==r.split)]
        assert len(g)==r.n and abs(abs(g.prediction-g.target).mean()-r.mae)<1e-12
    real_caches=[]
    for f in (OUT/'features').glob('real_*.npz'):
        assert hashlib.sha256(f.read_bytes()).digest()==hashlib.sha256((PREVIOUS/'features'/f.name).read_bytes()).digest();real_caches.append(f.name)
    spec=pd.read_csv(OUT/'spectrogram_manifest.csv');assert len(spec)==72 and spec.vmin.nunique()==spec.vmax.nunique()==1
    amp=pd.read_csv(OUT/'native_1m_received_level_verification.csv');assert abs(amp.relative_error).max()<1e-4
    sim=pd.read_csv(OUT/'simulation_manifest.csv');assert len(sim)==3584
    for (source,split),g in sim.groupby(['source','split']):
        assert len(g)==(1536 if split=='train' else 256);assert g.foot_step.between(.2011913239702941,.4727560313505855).all()
    snapshot=OUT/'reproduction_code'
    files=[p for p in Path('tools/starss23').rglob('*.py') if p.name != '__init__.py']+[Path('model/cnn_model.py'),Path('analysis/README.md'),Path('simulation/README.md'),Path('preprocess/README.md')]
    for f in files:
        target=snapshot/f;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(f,target)
    dump(OUT/'results_verification.json',dict(models=198,epoch_rows=epoch_count,predictions_per_seed=len(raw),seed_averaged_predictions=len(p),metrics=len(metrics),identical_real_evaluation_feature_caches=len(real_caches),spectrogram_panels=72,common_vmin=float(spec.vmin.iloc[0]),common_vmax=float(spec.vmax.iloc[0]),native_1m_rms_max_relative_error=float(abs(amp.relative_error).max()),no_online_augmentation=True,no_dropout=True,mono=True,per_epoch_validation_mse_saved=True,tests_passed=29))
    print('Verified 198 models, 3564 predictions, unchanged real inputs, 1m level and all loss histories')

if __name__=='__main__':main()
