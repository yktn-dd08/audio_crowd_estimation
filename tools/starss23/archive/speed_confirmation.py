"""Confirm the development-screened family without selecting another family on test results."""
import json
import pandas as pd
import torch
from tools.starss23.codex.speed_matched import OUT,BASE,variant,evaluate
from tools.starss23.codex.improve import fit_one
from tools.starss23.codex.experiment import dump


def main():
    torch.set_num_threads(4);config=json.loads((BASE/'config.json').read_text())
    frozen=OUT/'frozen_confirmation_selection.json'
    if not frozen.exists():
        selection=json.loads((OUT/'development_selection.json').read_text());dump(frozen,dict(selection,family='feature_lowfreq',policy='Confirm the first development-screened family with seeds1/2; freeze this family; no search for a replacement after confirmation or test results'))
    chosen=json.loads(frozen.read_text())['family'];assert chosen=='feature_lowfreq'
    rows=pd.read_csv(OUT/'training.csv').to_dict('records');rows=[r for r in rows if not(r['variant']==chosen and r['seed'] in (1,2))]
    jobs=json.loads((OUT/'job_catalogue.json').read_text());jobs=[j for j in jobs if not(j['variant']['name']==chosen and j['seed'] in (1,2))]
    for source in ('esc50','starss23'):
        for w in (3,5):
            for seed in (1,2):
                v=variant(chosen,feature='lowfreq');rows.append(fit_one(config,OUT,source,w,v,seed,'rerun',60,None));pd.DataFrame(rows).to_csv(OUT/'training.csv',index=False)
                jobs.append(dict(variant=v,source=source,w=w,seed=seed,limit=None,profile=None,stage='development_screen_confirmation'))
    dump(OUT/'job_catalogue.json',jobs);evaluate(OUT,pd.DataFrame(rows))
    ranking=json.loads((OUT/'development_selection.json').read_text());dump(OUT/'development_selection.json',dict(ranking,variant=chosen,confirmed_seeds=[0,1,2],rule='Family frozen from initial development-only screening; no reselection after seed confirmation. Current ranking is diagnostic.'))

if __name__=='__main__':main()
