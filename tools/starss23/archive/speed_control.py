"""Control the target histogram when comparing old and motion-matched trajectories."""
import argparse,json
import numpy as np
import pandas as pd
import torch
from tools.starss23.codex.speed_matched import OUT,BASE,variant,evaluate
from tools.starss23.codex.distribution_match import make_profile,label_bins
from tools.starss23.codex.improve import fit_one
from tools.starss23.codex.experiment import dump


def main(prefit=False):
    torch.set_num_threads(4)
    config=json.loads((BASE/'config.json').read_text());results=pd.read_csv(OUT/'training.csv').to_dict('records')
    results=[r for r in results if r['variant']!='old_distribution_dev']
    extra=[]
    for w in (3,5):
        with np.load(OUT/'features'/f'esc50_train_{w}_none_robust.npz') as d:new=d['y']
        with np.load(OUT/'features'/f'esc50_train_{w}_old_robust.npz') as d:old=d['y']
        with np.load(OUT/'features'/f'real_dev_{w}_robust.npz') as d:ref=d['y']
        target=make_profile(new,ref,'dev')['target_histogram']
        profile=make_profile(old,ref,'dev')
        bins=label_bins(old);counts=np.bincount(bins,minlength=6)
        weights=np.asarray(target)[bins]/counts[bins];weights/=weights.sum()
        profile.update(item_probabilities=weights.tolist(),target_histogram=target,
                       expected_target_mean=float(np.sum(weights*old)),weighted_median=float(old[np.argsort(old)[np.searchsorted(np.cumsum(weights[np.argsort(old)]),.5)]]),effective_sample_size=float(1/np.sum(weights*weights)),
                       expected_zero_fraction=float(target[0]),
                       interpretation='Old trajectory control, exactly the same six-bin target histogram as revised distribution_dev. Within-bin target and motion/spectral distributions can still differ.')
        dump(OUT/f'profile_old_{w}_dev_common.json',profile)
        for source in ('esc50','starss23'):
            for seed in (0,1,2):
                v=variant('old_distribution_dev',kind='old')
                r=fit_one(config,OUT,source,w,v,seed,'rerun',60,None,profile)
                results.append(r)
                if not prefit:pd.DataFrame(results).to_csv(OUT/'training.csv',index=False)
                extra.append(dict(variant=v,source=source,w=w,seed=seed,limit=None,profile='old_dev_shared_histogram'))
    if prefit:return
    jobs=json.loads((OUT/'job_catalogue.json').read_text());jobs=[j for j in jobs if j['variant']['name']!='old_distribution_dev']+extra;dump(OUT/'job_catalogue.json',jobs)
    evaluate(OUT,pd.DataFrame(results))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prefit',action='store_true');args=parser.parse_args();main(args.prefit)
