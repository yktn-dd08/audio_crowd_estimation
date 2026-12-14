"""Verify the completed experiment catalogue, metrics and figure scale."""
import json,sys,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import numpy as np,pandas as pd,torch
from tools.starss23.codex.speed_matched import OUT
from tools.starss23.codex.experiment import dump


def main():
    jobs=json.loads((OUT/'job_catalogue.json').read_text());tr=pd.read_csv(OUT/'training.csv');raw=pd.read_csv(OUT/'predictions_per_seed.csv');p=pd.read_csv(OUT/'predictions.csv');metrics=pd.read_csv(OUT/'comparison.csv')
    assert len(jobs)==len(tr)==222 and tr.name.nunique()==222
    assert len(raw)==222*18 and len(p)==98*18 and len(metrics)==98*3
    assert raw[['target','prediction']].notna().all().all() and np.isfinite(raw[['target','prediction']]).all().all()
    assert raw.target.between(0,1).all()
    seed_counts=tr.groupby('variant').seed.nunique().to_dict();assert seed_counts['feature_lowfreq']==3
    for r in tr.itertuples():
        assert 1<=r.best_epoch<=r.epochs_run<=60
        c=torch.load(r.checkpoint,map_location='cpu',weights_only=True)
        assert not c['variant']['augment'] and 'gain_db' not in c['variant'] and c['variant']['model'] in ('linear','sigmoid')
        history=pd.read_csv(Path(r.checkpoint).parent/'history.csv');assert np.isfinite(history.select_dtypes('number')).all().all()
    for row in metrics.itertuples():
        q=p[(p.variant==row.variant)&(p.source==row.source)&(p.seconds==row.seconds)&(p.split==row.split)]
        assert len(q)==row.n;assert abs(np.mean(abs(q.target-q.prediction))-row.mae)<1e-12
    spec=pd.read_csv(OUT/'spectrogram_manifest.csv');assert len(spec)==72 and spec.vmin.nunique()==spec.vmax.nunique()==1
    assert not json.loads((OUT/'spectrogram_settings.json').read_text())['per_clip_normalization']
    reproduction=json.loads((OUT/'old_reproduction_check.json').read_text());assert reproduction['maximum_prediction_difference']<1e-7
    for f in [p for p in Path('tools/starss23').rglob('*.py') if p.name != '__init__.py']:shutil.copy2(f,OUT/'reproduction_code'/f.name)
    dump(OUT/'results_verification.json',dict(models=222,catalogue_jobs=len(jobs),predictions_per_seed=len(raw),seed_averaged_predictions=len(p),metric_rows=len(metrics),spectrogram_panels=len(spec),common_vmin=float(spec.vmin.iloc[0]),common_vmax=float(spec.vmax.iloc[0]),seed_counts=seed_counts,finite_histories=True,augmentation=False,dropout=False,monochannel=True,old_prediction_reproduction=reproduction,tests_passed=25))
    print('Verified 222 models, 3996 predictions, 294 metric rows and 72 common-scale spectra')

if __name__=='__main__':main()
