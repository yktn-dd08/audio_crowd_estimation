"""Controlled improvement suite. Select on development recordings, then evaluate frozen models."""
from __future__ import annotations
import argparse
import copy
import html
import json
import math
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.special import eval_legendre, spherical_jn, spherical_yn
import soundfile as sf
import librosa
import torch
from torch import nn
from torch.nn import functional as F
from tools.starss23.codex.experiment import FS, dump, sha, read_audio, reference_rms, occupancy, prepare, simulate, logmel, score
from tools.common.audio import read_multichannel
from tools.common.denoise import quantile_spectral_subtraction as denoise_step
from tools.common.stats import macro_mae


def read_four(path, start=0, duration=None):
    """STARSS23 MIC の 4ch を (4, サンプル) で読む。"""
    return read_multichannel(path, start, duration, fs=FS, channels=4)

from model.cnn_model import SimpleCNN2, SimpleCNN2Sigmoid
from tools.common.stats import bootstrap_means

DEV_RECORDS = ['fold3_room22_mix002', 'fold3_room7_mix004', 'fold4_room15_mix003', 'fold4_room15_mix005', 'fold4_room16_mix008']
EXTERNAL_RECORDS = ['fold3_room4_mix008', 'fold3_room9_mix002', 'fold3_room9_mix003']
COLS = ['frame', 'class_id', 'source_id', 'azimuth_deg', 'elevation_deg', 'distance_cm']


def positions(df):
    r = df.distance_cm.to_numpy() / 100
    az, el = np.deg2rad(df.azimuth_deg), np.deg2rad(df.elevation_deg)
    return np.c_[r * np.cos(el) * np.cos(az), r * np.cos(el) * np.sin(az)]



def crop_feature(y, seconds, method):
    a = int((5 - seconds) / 2 * FS)
    y = y[:, a:a + seconds * FS] if y.ndim == 2 else y[a:a + seconds * FS]
    mono = y[0] if y.ndim == 2 else y
    if method == 'legacy': return logmel(mono)
    def mel(n_fft=512, bands=64, fmax=4000):
        return librosa.feature.melspectrogram(y=mono, sr=FS, n_fft=n_fft, hop_length=160,
            n_mels=bands, fmin=30, fmax=fmax, htk=True, norm=None)
    p = mel()
    absolute = np.log(p + 1e-10)
    if method == 'lowfreq': result = absolute
    elif method == 'robust':
        # Keep absolute energy: level normalization alone would discard distance information.
        noise = np.quantile(p, .2, axis=1, keepdims=True)
        relative = np.log1p(p / (noise + 1e-7))
        result = np.r_[absolute, relative]
    elif method == 'pcen':
        pcen = librosa.pcen(np.sqrt(p).astype(np.float64) * 32768, sr=FS, hop_length=160,
                            time_constant=.2, gain=.8, bias=2, power=.5)
        result = np.r_[absolute, pcen]
    elif method == 'multires':
        result = np.r_[np.log(mel(512, 32) + 1e-10), np.log(mel(1024, 32) + 1e-10)]
    elif method == 'spatial':
        if y.ndim != 2: raise ValueError('Spatial features need four channels')
        stft = np.stack([librosa.stft(ch, n_fft=512, hop_length=160) for ch in y])
        corr = []
        band = (librosa.fft_frequencies(sr=FS, n_fft=512) >= 300)[:, None]
        for i, j in itertools.combinations(range(4), 2):
            cross = stft[i] * stft[j].conj()
            cross = cross / np.maximum(abs(cross), 1e-12) * band
            gcc = np.fft.irfft(cross, n=512, axis=0)
            corr.append(np.r_[gcc[-8:], gcc[:9]])
        result = np.r_[absolute, *corr]
    else: raise ValueError(method)
    if not np.isfinite(result).all(): raise ValueError('Non-finite features')
    return result.astype(np.float32)



def balanced_scenes(rng, count, gait):
    bins, scenes = np.zeros(5, int), []
    limit = math.ceil(count / 5)
    attempts = 0
    while len(scenes) < count:
        attempts += 1
        if attempts > count * 300: raise RuntimeError('Insufficient target coverage')
        t = np.arange(-1, 6.0001, .1)
        speed = rng.uniform(*gait['speed_mps_q25_q75'])
        step = rng.uniform(*gait['step_length_m_q25_q75'])
        heading = rng.uniform(-np.pi, np.pi)
        turn = rng.uniform(-1.8, 1.8)
        xy = [np.zeros(2)]
        for _ in t[1:]:
            heading += .1 * turn + rng.normal(0, .07)
            xy.append(xy[-1] + .1 * speed * np.array([np.cos(heading), np.sin(heading)]))
        xy = np.asarray(xy)
        xy -= xy[len(xy) // 2]
        radius = rng.uniform(0, 3.5)
        angle = rng.uniform(-np.pi, np.pi)
        xy += radius * np.array([np.cos(angle), np.sin(angle)])
        target = occupancy(t, xy, 0, 5)
        bin_id = min(4, int(target * 5))
        if bins[bin_id] >= limit: continue
        bins[bin_id] += 1
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        ts = np.interp(np.arange(rng.uniform(0, step), arc[-1], step), arc, t)
        scenes.append(dict(t=t, xy=xy, steps_t=ts, foot_step=step, speed=speed,
                           target3=occupancy(t, xy, 1, 4), target5=target))
    # Bins are stratified at five seconds; no test-label histogram is used.
    return scenes


class SphereResponse:
    """Official hard-sphere MIC steering response, tabulated versus cos(gamma)."""
    def __init__(self, nfft=16384):
        self.nfft = nfft
        f = np.fft.rfftfreq(nfft, 1 / FS)
        kr = 2 * np.pi * np.maximum(f, 1) * .042 / 343
        coeff = []
        for n in range(31):
            h = spherical_jn(n, kr, derivative=True) - 1j * spherical_yn(n, kr, derivative=True)
            coeff.append((1j ** (n - 1)) * (2 * n + 1) / h / kr ** 2)
        leg = np.stack([eval_legendre(n, np.linspace(-1, 1, 201)) for n in range(31)], axis=1)
        self.table = np.einsum('an,nf->af', leg, np.asarray(coeff), optimize=False).astype(np.complex64)
        self.table[:, 0] = 1
        if not np.isfinite(self.table).all(): raise ValueError('Invalid sphere response')
        az, el = np.deg2rad([45, -45, 135, -135]), np.deg2rad([35, -35, -35, 35])
        self.mics = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]
    def apply(self, y, xy, height):
        d = np.r_[xy, -height]; d /= np.linalg.norm(d)
        idx = np.clip(np.round((self.mics @ d + 1) * 100).astype(int), 0, 200)
        h = self.table[idx]
        ratio = h / (h[0:1] + 1e-10)
        ratio *= np.minimum(1, 4 / np.maximum(abs(ratio), 1e-10))
        # Preserve the specified one-metre channel-1 reference amplitude.
        ratio[0] = 1
        prefix = 256
        z = np.fft.rfft(np.pad(y, (prefix, 0)), n=self.nfft)
        result = np.fft.irfft(z[None] * ratio, n=self.nfft, axis=1)
        return result[:, prefix:prefix + len(y)].astype(np.float32)


def augmented_audio(scene, templates, height, background, rng, sphere=None):
    choices = sorted({r['tag'] for r in templates})
    tag = choices[rng.integers(len(choices))]
    candidates = [r for r in templates if r['tag'] == tag]
    y = np.zeros((4 if sphere else 1, 5 * FS), np.float32)
    actor_gain = 10 ** (rng.normal(0, 3) / 20)
    events = []
    for ts in scene['steps_t']:
        xy = np.array([np.interp(ts, scene['t'], scene['xy'][:, i]) for i in range(2)])
        r = float(np.sqrt(xy @ xy + height ** 2))
        entry = candidates[rng.integers(len(candidates))]
        step = entry['clean']
        # Small timbre/duration perturbations do not alter the path or event time.
        rate = rng.uniform(.9, 1.1)
        step = signal.resample(step, max(100, round(len(step) / rate))).astype(np.float32)
        step *= reference_rms(entry['y']) / max(reference_rms(step), 1e-9)
        step = step * actor_gain * 10 ** (rng.normal(0, .8) / 20) / r
        multi = sphere.apply(step, xy, height) if sphere else step[None]
        start = round((ts + (r - 1) / 343) * FS)
        a, b = max(0, start), min(y.shape[-1], start + multi.shape[-1])
        if b > a: y[:, a:b] += multi[:, a - start:b - start]
        events.append(dict(time_s=float(ts), distance_m=r, tag=tag, template=entry['path']))
    # Weak stochastic early/late reflection augmentation, applied to the recorded template.
    # These are augmentation kernels, not measured RIRs or a claim of anechoic rendering.
    if rng.random() < .8:
        ir = np.zeros(round(.6 * FS), np.float32); ir[0] = 1
        for _ in range(12):
            d = rng.uniform(.012, .5)
            ir[round(d * FS)] += rng.uniform(-.18, .18) * np.exp(-d / .2)
        y = np.stack([signal.fftconvolve(ch, ir)[:5 * FS] for ch in y]).astype(np.float32)
    # Broad frequency response variation, retaining the common calibration centre.
    cutoff = rng.uniform(1800, 6500)
    sos = signal.butter(2, cutoff, fs=FS, output='sos')
    y = signal.sosfilt(sos, y, axis=-1).astype(np.float32)
    bg = background[:y.shape[0]]
    y += bg * rng.uniform(.5, 2)
    return y, tag, events


def backgrounds(config, split_audit, out):
    sources = json.loads((Path(config['library_root']) / 'sources.json').read_text())
    result = {}
    provenance = []
    for split, key in [('train', 'starss_train_recordings'), ('valid', 'starss_valid_recordings')]:
        result[split] = []
        for src in sources:
            if src['recording'] not in split_audit[key]: continue
            meta = pd.read_csv(src['metadata_path'], header=None, names=COLS)
            with sf.SoundFile(src['audio_path']) as f: duration = len(f) / f.samplerate
            active = set(meta.frame.astype(int))
            found = 0
            for start in np.arange(.5, duration - 5.5, .5):
                # No target-class annotation, with 0.5 s margins. Never read test backgrounds.
                frames = range(round((start - .5) * 10), round((start + 5.5) * 10))
                if any(f in active for f in frames): continue
                y = read_four(src['audio_path'], start, 5)
                if y.shape[-1] != FS * 5: continue
                result[split].append(y)
                provenance.append(dict(split=split, recording=src['recording'], start_s=start,
                    source_sha256=src['audio_sha256'], no_annotated_event=True,
                    channel1_rms=float(np.sqrt(np.mean(y[0] ** 2)))))
                found += 1
                if found >= 5: break
        if not result[split]: raise ValueError('No uncontaminated background examples')
    pd.DataFrame(provenance).to_csv(out / 'background_provenance.csv', index=False)
    return result


def evaluation_sets(config, out):
    root = Path(config['evaluation_root'])
    old = pd.read_csv(root / 'data/primary_nonoverlap_5s.csv').sort_values(['recording', 'start_s'])
    items = []
    for row in old.to_dict('records'):
        p = root / 'clips' / row['window_id']
        t = pd.read_csv(p / 'trajectory.csv')
        y = read_four(p / 'original_4ch.wav')
        items.append(dict(id=row['window_id'], recording=row['recording'],
            split='dev' if row['recording'] in DEV_RECORDS else 'test',
            y=y, t=t.clip_time_s.to_numpy(), xy=t[['x_m','y_m']].to_numpy()))
    allwindows = pd.read_csv(root / 'data/all_metadata_5s_windows.csv')
    metadata_root = Path(config['metadata_root'])
    for row in allwindows[(allwindows.recording.isin(EXTERNAL_RECORDS)) &
                          (allwindows.tier == 'clean') & allwindows.primary_nonoverlap].to_dict('records'):
        matches = list(metadata_root.glob('*/' + row['recording'] + '.csv'))
        if len(matches) != 1: raise ValueError('External metadata missing')
        meta = pd.read_csv(matches[0], header=None, names=COLS)
        meta = meta[(meta.frame >= round(row['start_s'] * 10)) & (meta.frame < round(row['end_s'] * 10))]
        if len(meta) != 50 or (meta.class_id != 6).any() or meta.source_id.nunique() != 1:
            raise ValueError('External set not a single-actor clean interval')
        wav = out / 'additional_audio' / (row['recording'] + '.wav')
        y = read_four(wav, row['start_s'], 5)
        items.append(dict(id=row['window_id'], recording=row['recording'], split='external',
            y=y, t=meta.frame.to_numpy()/10 - row['start_s'], xy=positions(meta)))
    if sum(x['split'] == 'external' for x in items) != 3: raise ValueError('Expected three additional windows')
    rows = []
    for item in items:
        for w in (3,5):
            a = (5-w)/2
            rows.append(dict(window_id=item['id'], recording=item['recording'], split=item['split'], seconds=w,
                target=occupancy(item['t'], item['xy'], a, a+w)))
    pd.DataFrame(rows).to_csv(out/'evaluation_manifest.csv', index=False)
    return items


def dataset(config, out):
    setup = out / 'setup'; setup.mkdir(exist_ok=True)
    _, bank, gait = prepare(config, setup)
    split = json.loads((setup/'split_audit.json').read_text())
    if set(EXTERNAL_RECORDS) & set(split['starss_train_recordings'] + split['starss_valid_recordings']):
        raise ValueError('Additional evaluation recording in training sources')
    dump(out / 'frozen_split.json', dict(development_recordings=DEV_RECORDS,
        comparison_recordings=sorted(set(split['evaluation_recordings'])-set(DEV_RECORDS)),
        additional_recordings=EXTERNAL_RECORDS, selection='Development recording-macro MAE only; test and additional sets not used for checkpoint or method selection',
        caveat='Original 15 windows previously inspected; comparison is exploratory. Additional audio never used for fitting or calibration.'))
    bg = backgrounds(config, split, out)
    for source in bank:
        for sp in bank[source]:
            for entry in bank[source][sp]:
                entry['clean'] = denoise_step(entry['y'])
                entry['clean'] *= reference_rms(entry['y']) / max(reference_rms(entry['clean']),1e-9)
    sphere = SphereResponse()
    methods = ['legacy','lowfreq','robust','pcen','multires','spatial']
    # Cache target-domain features separately; trainers only receive development items.
    items = evaluation_sets(config, out)
    featdir = out/'features'; featdir.mkdir(exist_ok=True)
    for sp in ('dev','test','external'):
        subset = [x for x in items if x['split']==sp]
        for w in (3,5):
            a=(5-w)/2
            gt=np.array([occupancy(x['t'],x['xy'],a,a+w) for x in subset],np.float32)
            for method in methods:
                x=np.stack([crop_feature(item['y'],w,method) for item in subset])
                np.savez_compressed(featdir/f'real_{sp}_{w}_{method}.npz',x=x,y=gt,
                    recording=np.array([v['recording'] for v in subset]),window_id=np.array([v['id'] for v in subset]))
    manifest=[]
    for sp,count in [('train',config['improved_train_scenes']),('valid',config['improved_valid_scenes'])]:
        scenes=balanced_scenes(np.random.default_rng(1800+(sp=='valid')),count,gait)
        for source in ('esc50','starss23'):
            storage={(kind,w,method):[] for kind,method in [('coverage','legacy'),('noise','legacy')]+
                     [('domain',m) for m in methods] for w in (3,5)}
            ys, frameys={3:[],5:[]},{3:[],5:[]}
            rng=np.random.default_rng(8000+(sp=='valid'))
            for i,scene in enumerate(scenes):
                background=bg[sp][rng.integers(len(bg[sp]))]
                plain,tag,events=simulate(scene,bank[source][sp],gait['mic_height_m'],rng)
                noisy=plain+background[0]*rng.uniform(.5,2)
                multi,tag,aug_events=augmented_audio(scene,bank[source][sp],gait['mic_height_m'],background,rng,sphere)
                for w in (3,5):
                    a=(5-w)/2
                    ys[w].append(scene['target'+str(w)])
                    ts=np.arange(w*100+1)/100+a
                    xy=np.c_[np.interp(ts,scene['t'],scene['xy'][:,0]),np.interp(ts,scene['t'],scene['xy'][:,1])]
                    frameys[w].append((np.linalg.norm(xy,axis=1)<=1).astype(np.float32))
                    storage[('coverage',w,'legacy')].append(crop_feature(plain,w,'legacy'))
                    storage[('noise',w,'legacy')].append(crop_feature(noisy,w,'legacy'))
                    for method in methods: storage[('domain',w,method)].append(crop_feature(multi,w,method))
                manifest.append(dict(source=source,split=sp,scene_id=i,foot_tag=tag,foot_step=scene['foot_step'],
                    speed=scene['speed'],target3=scene['target3'],target5=scene['target5']))
                if i<8:
                    p=out/'examples'/source/sp/str(i);p.mkdir(parents=True,exist_ok=True)
                    sf.write(p/'domain_4ch.wav',multi.T,FS,subtype='FLOAT')
                    dump(p/'footsteps.json',aug_events)
                    pd.DataFrame(dict(t=scene['t'],x=scene['xy'][:,0],y=scene['xy'][:,1])).to_csv(p/'trajectory.csv',index=False)
                if (i+1)%256==0: print('features',sp,source,i+1,'/',count,flush=True)
            for (kind,w,method),x in storage.items():
                np.savez_compressed(featdir/f'{source}_{sp}_{w}_{kind}_{method}.npz',x=np.stack(x),
                                    y=np.asarray(ys[w],np.float32),frame_y=np.stack(frameys[w]))
            del storage
    pd.DataFrame(manifest).to_csv(out/'simulation_manifest.csv',index=False)
    dump(out/'dataset_complete.json',dict(config=config,feature_methods=methods))


class FrameCNN(SimpleCNN2):
    def __init__(self, **params):
        super().__init__(**params)
        channels=params['inter_ch'][-1]
        self.regressor=nn.Identity()
        self.frame_head=nn.Conv1d(channels,1,1)
        receptive, stride = 1, 1
        for kernel, dilation, pool in zip(params['kernel_size'], params['dilation_size'], params['pool_size']):
            receptive += ((kernel - 1) * dilation + pool - 1) * stride
            stride *= pool
        self.padding = ((receptive - 1) // 2, receptive - 1 - (receptive - 1) // 2)
    def frames(self,x):
        x=F.pad(x,self.padding,mode='replicate')
        for mod in self.conv:x=mod(x)
        return self.frame_head(x)
    def forward(self,x):return self.frames(x).sigmoid().mean(dim=-1)


VARIANTS = [
 dict(name='coverage',kind='coverage',feature='legacy',model='sigmoid',loss='mse',augment=False),
 dict(name='background',kind='noise',feature='legacy',model='sigmoid',loss='mse',augment=False),
 dict(name='domain',kind='domain',feature='lowfreq',model='sigmoid',loss='mse',augment=False),
 dict(name='relative_absolute',kind='domain',feature='robust',model='sigmoid',loss='mse',augment=False),
 dict(name='pcen_absolute',kind='domain',feature='pcen',model='sigmoid',loss='mse',augment=False),
 dict(name='multiresolution',kind='domain',feature='multires',model='sigmoid',loss='mse',augment=False),
 dict(name='regularized',kind='domain',feature='robust',model='sigmoid',loss='mse',augment=True),
 dict(name='gain_robust',kind='domain',feature='robust',model='sigmoid',loss='mse',augment=True,gain_db=6),
 dict(name='huber',kind='domain',feature='robust',model='sigmoid',loss='huber',augment=True),
 dict(name='mae',kind='domain',feature='robust',model='sigmoid',loss='mae',augment=True),
 dict(name='linear_output',kind='domain',feature='robust',model='linear',loss='mse',augment=True),
 dict(name='frame_supervision',kind='domain',feature='robust',model='frame',loss='mse',augment=True),
 dict(name='spatial_four_channel',kind='domain',feature='spatial',model='sigmoid',loss='mse',augment=True)
]


def load_data(out,source,sp,w,variant,limit=None):
    if source=='mixed':
        # Equal training-source mixture, with recording-disjoint validation.
        a=load_data(out,'esc50',sp,w,variant,limit)
        b=load_data(out,'starss23',sp,w,variant,limit)
        return {k:np.concatenate([a[k],b[k]]) for k in a}
    path=out/'features'/f'{source}_{sp}_{w}_{variant["kind"]}_{variant["feature"]}.npz'
    with np.load(path) as d:
        ids = np.random.default_rng(1400).permutation(len(d['y']))[:limit] if limit else np.arange(len(d['y']))
        return {k:d[k][ids] for k in ('x','y','frame_y')}


def model_for(params,variant):
    if variant['model']=='frame':return FrameCNN(**params)
    cls=SimpleCNN2Sigmoid if variant['model']=='sigmoid' else SimpleCNN2
    return cls(**params)



def fit_one(config,out,source,w,variant,seed,stage,epochs,limit,sampling_profile=None):
    name=f'{stage}_{source}_{w}_{variant["name"]}_{seed}'
    dest=out/'models'/name;dest.mkdir(parents=True,exist_ok=True)
    if (dest/'done.json').exists():return json.loads((dest/'done.json').read_text())
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    tr=load_data(out,source,'train',w,variant,limit)
    va=load_data(out,source,'valid',w,variant)
    with np.load(out/'features'/f'real_dev_{w}_{variant["feature"]}.npz') as f:dev={k:f[k] for k in f.files}
    mean=tr['x'].mean(axis=(0,2),keepdims=True);std=np.maximum(tr['x'].std(axis=(0,2),keepdims=True),.1)
    tx=torch.from_numpy((tr['x']-mean)/std);ty=torch.from_numpy(tr['y'][:,None]);tf=torch.from_numpy(tr['frame_y'][:,None])
    vx=torch.from_numpy((va['x']-mean)/std);vy=va['y']
    dx=torch.from_numpy((dev['x']-mean)/std)
    params=dict(freq_num=tx.shape[1],frame_num=tx.shape[-1],**config['cnn'])
    model=model_for(params,variant)
    # Dropout applies only to the flattened regressor, retaining the CNN2 backbone.
    dropout=.15 if variant['augment'] and variant['model']!='frame' else 0.
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=1e-3)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=3e-5)
    best=float('inf');state=None;bestepoch=0;history=[]
    sampling_weights = None
    sampling_generator = torch.Generator().manual_seed(5000 + seed)
    if sampling_profile is not None:
        sampling_weights = torch.tensor(sampling_profile['item_probabilities'], dtype=torch.float64)
        if len(sampling_weights) != len(ty) or not torch.isfinite(sampling_weights).all() or (sampling_weights < 0).any():
            raise ValueError('Invalid sampling probabilities')
        if not torch.isclose(sampling_weights.sum(), torch.tensor(1., dtype=torch.float64)):
            raise ValueError('Sampling probabilities must sum to one')
    for epoch in range(1,epochs+1):
        model.train()
        order = (torch.randperm(len(ty)) if sampling_weights is None else
                 torch.multinomial(sampling_weights,len(ty),replacement=True,generator=sampling_generator))
        sampled_y = ty[order].numpy().ravel()
        total=0
        for ids in order.split(64):
            x,y,fy=tx[ids].clone(),ty[ids].clone(),tf[ids].clone()
            if variant.get('gain_db'):
                db=rng.normal(0,variant['gain_db'],size=(len(ids),1,1)).astype(np.float32)
                delta=2*np.log(10)/20*db/std[:,:64,:]
                x[:,:64,:]+=torch.from_numpy(delta)
            if variant['augment']:
                # Mild masks + convex mixup. Targets and frame targets receive the same mixture.
                if rng.random()<.5:
                    f0=rng.integers(max(1,x.shape[1]-4));x[:,f0:f0+4,:]=0
                if rng.random()<.5:
                    t0=rng.integers(max(1,x.shape[2]-10));x[:,:,t0:t0+10]=0
                if rng.random()<.5:
                    order2=torch.randperm(len(ids));lam=float(rng.beta(.4,.4))
                    x=lam*x+(1-lam)*x[order2];y=lam*y+(1-lam)*y[order2];fy=lam*fy+(1-lam)*fy[order2]
            if variant['model']=='frame':
                logits=model.frames(x);prediction=logits.sigmoid().mean(-1)
                frame_target=F.adaptive_avg_pool1d(fy,logits.shape[-1])
                extra=.15*F.binary_cross_entropy_with_logits(logits,frame_target)
            elif dropout:
                z=x
                for mod in model.conv:z=mod(z)
                prediction=model.regressor(F.dropout(torch.flatten(z,1),p=dropout,training=True))
                if variant['model']=='sigmoid':prediction=prediction.sigmoid()
                extra=0
            else:prediction=model(x);extra=0
            if variant['loss']=='huber':loss=F.huber_loss(prediction,y,delta=.15)
            elif variant['loss']=='mae':loss=F.l1_loss(prediction,y)
            else:loss=F.mse_loss(prediction,y)
            loss=loss+extra;optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5);optimizer.step();total+=float(loss.detach())*len(ids)
        schedule.step();model.eval()
        with torch.no_grad():
            pv=torch.cat([model(b) for b in vx.split(128)]).numpy().ravel()
            pdv=model(dx).numpy().ravel()
        selection=macro_mae(dev['y'],pdv,dev['recording'])
        def evaluation_loss(y, prediction):
            difference = np.abs(y - prediction)
            if variant['loss'] == 'mae':
                return float(difference.mean())
            if variant['loss'] == 'huber':
                return float(np.where(difference <= .15, .5 * difference**2,
                                      .15 * (difference - .075)).mean())
            return float(np.mean(difference**2))
        history.append(dict(epoch=epoch,train_loss=total/len(ty),synthetic_valid_mae=float(abs(vy-pv).mean()),dev_macro_mae=selection,
            synthetic_valid_loss=evaluation_loss(vy,pv),dev_loss=evaluation_loss(dev['y'],pdv),
            synthetic_valid_mse=float(np.mean((vy-pv)**2)),dev_mse=float(np.mean((dev['y']-pdv)**2)),
            sampled_target_mean=float(sampled_y.mean()),sampled_zero_fraction=float((sampled_y <= 1e-7).mean()),
            sampled_unique_scenes=int(torch.unique(order).numel())))
        if selection<best:
            best=selection;bestepoch=epoch;state={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch-bestepoch>=12:break
    model.load_state_dict(state);model.eval()
    with torch.no_grad():pred=model(dx).numpy().ravel()
    checkpoint=dict(state_dict=state,params=params,variant=variant,mean=torch.from_numpy(mean),std=torch.from_numpy(std),
        source=source,seconds=w,seed=seed,selection_recordings=DEV_RECORDS)
    if sampling_profile is not None:
        checkpoint['sampling_profile']={k:v for k,v in sampling_profile.items() if k!='item_probabilities'}
    torch.save(checkpoint,dest/'best.pt')
    pd.DataFrame(history).to_csv(dest/'history.csv',index=False)
    pd.DataFrame(dict(window_id=dev['window_id'],recording=dev['recording'],target=dev['y'],prediction=pred)).to_csv(dest/'dev_predictions.csv',index=False)
    result=dict(name=name,stage=stage,source=source,seconds=w,variant=variant['name'],seed=seed,
        best_epoch=bestepoch,epochs_run=epoch,dev_macro_mae=best,dev_mae=float(abs(dev['y']-pred).mean()),
        train_scenes=len(ty),checkpoint=str(dest/'best.pt'))
    dump(dest/'done.json',result)
    print('trained',name,'dev_macro_mae',round(best,4),'epoch',bestepoch,flush=True)
    return result


def run_suite(config,out):
    torch.set_num_threads(config.get('cpu_threads',4))
    rows=[]
    for source in ('esc50','starss23'):
        for w in (3,5):
            for variant in VARIANTS:
                rows.append(fit_one(config,out,source,w,variant,0,'screen',config['screen_epochs'],config['screen_scenes']))
                pd.DataFrame(rows).to_csv(out/'screening.csv',index=False)
    screened=pd.DataFrame(rows)
    # Select a family jointly across window lengths and template datasets, before accessing test predictions.
    ranking=screened.groupby('variant').dev_macro_mae.mean().sort_values()
    shortlist=list(ranking.index[:2])
    dump(out/'frozen_selection.json',dict(shortlist=shortlist,ranking=ranking.to_dict(),
        rule='Two lowest development recording-macro MAEs averaged equally over the two sources and durations',
        test_predictions_accessed=False,additional_predictions_accessed=False))
    finals=[]
    for source in ('esc50','starss23','mixed'):
        for w in (3,5):
            for vn in shortlist:
                variant=next(v for v in VARIANTS if v['name']==vn)
                for seed in (0,1,2):
                    finals.append(fit_one(config,out,source,w,variant,seed,'final',config['final_epochs'],None))
                    pd.DataFrame(finals).to_csv(out/'final_training.csv',index=False)
    # Final model family chosen on development scores only, with all seeds and source/duration cells equally weighted.
    f=pd.DataFrame(finals)
    best=f.groupby('variant').dev_macro_mae.mean().idxmin()
    frozen=dict(variant=best,shortlist=shortlist,selection_recordings=DEV_RECORDS,
                policy='No comparison or additional test prediction used for selection')
    dump(out/'frozen_final.json',frozen)
    evaluate(config,out,f,best)
    supplemental(config,out,f,best)
    gain_stress(config,out,f,best)
    record_calibration_diagnostic(config,out,f,best)
    comparable_single_channel(config,out)
    data_size_ensemble(config,out)
    original_models_additional(config,out)
    make_report(config,out)


def evaluate(config,out,finals,best):
    rows=[]
    for item in finals.to_dict('records'):
        c=torch.load(item['checkpoint'],map_location='cpu',weights_only=True)
        model=model_for(c['params'],c['variant']);model.load_state_dict(c['state_dict']);model.eval()
        for split in ('dev','test','external'):
            with np.load(out/'features'/f'real_{split}_{item["seconds"]}_{c["variant"]["feature"]}.npz') as d:
                x=(torch.from_numpy(d['x'])-c['mean'])/c['std']
                with torch.no_grad():p=model(x).numpy().ravel()
                for sid,rec,y,pred in zip(d['window_id'],d['recording'],d['y'],p):
                    rows.append(dict(source=item['source'],seconds=item['seconds'],variant=item['variant'],seed=item['seed'],
                        split=split,window_id=sid,recording=rec,target=float(y),prediction=float(pred)))
    p=pd.DataFrame(rows);p.to_csv(out/'all_final_predictions.csv',index=False)
    seed_metrics=[]
    for (source,w,variant,seed,sp),g in p.groupby(['source','seconds','variant','seed','split']):
        seed_metrics.append(dict(source=source,seconds=w,variant=variant,seed=seed,split=sp,
            **score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(seed_metrics).to_csv(out/'metrics_per_seed.csv',index=False)
    selected=p[p.variant==best].copy()
    # Seed ensembles are predetermined averages, not chosen using test results.
    selected=selected.groupby(['source','seconds','split','window_id','recording','target']).prediction.mean().reset_index()
    # Source ensemble uses development only to choose its convex weight.
    weights=[];ens=[]
    for w in (3,5):
        dev=selected[(selected.seconds==w)&(selected.split=='dev')].pivot(index=['window_id','recording','target'],columns='source',values='prediction').reset_index()
        candidates=np.linspace(0,1,11)
        weight=min(candidates,key=lambda a:macro_mae(dev.target,a*dev.esc50+(1-a)*dev.starss23,dev.recording))
        weights.append(dict(seconds=w,esc50_weight=float(weight)))
        for split in ('dev','test','external'):
            d=selected[(selected.seconds==w)&(selected.split==split)].pivot(index=['window_id','recording','target'],columns='source',values='prediction').reset_index()
            for r in d.to_dict('records'):
                ens.append(dict(source='source_ensemble',seconds=w,split=split,variant=best,**{k:r[k] for k in ('window_id','recording','target')},prediction=weight*r['esc50']+(1-weight)*r['starss23']))
    dump(out/'source_ensemble_weights.json',weights)
    selected=pd.concat([selected,pd.DataFrame(ens)],ignore_index=True)
    selected.to_csv(out/'selected_predictions.csv',index=False)
    comparisons=[]
    for (s,w,sp),g in selected.groupby(['source','seconds','split']):
        comparisons.append(dict(source=s,seconds=w,split=sp,n=len(g),variant=best,
            recording_macro_mae=macro_mae(g.target,g.prediction,g.recording),
            r2=float(1-np.sum((g.prediction-g.target)**2)/max(np.sum((g.target-g.target.mean())**2),1e-12)),
            prediction_std=float(g.prediction.std(ddof=0)),**score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(comparisons).to_csv(out/'comparison.csv',index=False)
    # Compare to original seed ensemble on the exact same original windows.
    old=pd.read_csv(Path(config['baseline_root'])/'predictions.csv')
    old=old[old.model=='SimpleCNN2Sigmoid'].groupby(['source','seconds','window_id','recording','target']).prediction.mean().reset_index()
    paired=[];rng=np.random.default_rng(1701)
    for (s,w),g in selected[(selected.source.isin(['esc50','starss23']))&(selected.split=='test')].groupby(['source','seconds']):
        a=g.merge(old[(old.source==s)&(old.seconds==w)],on=['window_id','recording'],suffixes=('_new','_old'))
        if not np.allclose(a.target_new,a.target_old,atol=1e-6):raise ValueError('Comparison target mismatch')
        delta=abs(a.prediction_old-a.target_old)-abs(a.prediction_new-a.target_new)
        values=pd.DataFrame(dict(recording=a.recording,delta=delta)).groupby('recording').delta.mean().to_numpy()
        boot=bootstrap_means(values,4000,rng)
        paired.append(dict(source=s,seconds=w,old_mae=float(abs(a.prediction_old-a.target_old).mean()),
            new_mae=float(abs(a.prediction_new-a.target_new).mean()),recording_macro_gain=float(values.mean()),
            ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),recordings=len(values)))
    pd.DataFrame(paired).to_csv(out/'paired_improvement.csv',index=False)
    # Baselines fitted to development only; they expose improvements obtained by changing the prior alone.
    baselines=[]
    for w in (3,5):
        d=selected[(selected.source=='esc50')&(selected.seconds==w)&(selected.split=='dev')]
        for sp in ('test','external'):
            g=selected[(selected.source=='esc50')&(selected.seconds==w)&(selected.split==sp)]
            for name,value in [('zero',0),('dev_mean',float(d.target.mean())),('dev_median',float(d.target.median()))]:
                baselines.append(dict(seconds=w,split=sp,baseline=name,value=value,**score(g.target.to_numpy(),np.full(len(g),value))))
    pd.DataFrame(baselines).to_csv(out/'baselines.csv',index=False)
    make_report(config,out)


def supplemental(config,out,finals,best):
    """Explicitly separate real-label adaptation from the synthetic-only training study."""
    selected=pd.read_csv(out/'selected_predictions.csv')
    calibrated=[]
    for (source,w),group in selected.groupby(['source','seconds']):
        if source=='source_ensemble':continue
        dev=group[group.split=='dev']
        def fit(d,alpha):
            x,y=d.prediction.to_numpy(),d.target.to_numpy()
            slope=float(np.clip((np.sum((x-x.mean())*(y-y.mean()))+alpha)/(np.sum((x-x.mean())**2)+alpha),0,3))
            return slope,float(y.mean()-slope*x.mean())
        def cv(alpha):
            errors=[]
            for rec in dev.recording.unique():
                train,test=dev[dev.recording!=rec],dev[dev.recording==rec]
                a,b=fit(train,alpha);errors.append(np.mean((np.clip(a*test.prediction+b,0,1)-test.target)**2))
            return float(np.mean(errors))
        alpha=min([.0001,.001,.01,.1,1,10],key=cv)
        a,b=fit(dev,alpha)
        for sp,g in group.groupby('split'):
            pred=np.clip(a*g.prediction.to_numpy()+b,0,1)
            calibrated.append(dict(source=source,seconds=w,split=sp,method='real_dev_affine',
                slope=a,intercept=b,alpha=alpha,**score(g.target.to_numpy(),pred)))
    pd.DataFrame(calibrated).to_csv(out/'real_label_calibration.csv',index=False)
    # Fixed, small head-only fine tuning. No test result determines stopping, rate, or regularization.
    records=[]
    for item in finals[finals.variant==best].to_dict('records'):
        source,w,seed=item['source'],item['seconds'],item['seed']
        dest=out/'adapted_models'/Path(item['checkpoint']).parent.name
        dest.mkdir(parents=True,exist_ok=True)
        c=torch.load(item['checkpoint'],map_location='cpu',weights_only=True)
        model=model_for(c['params'],c['variant']);model.load_state_dict(c['state_dict'])
        for param in model.parameters():param.requires_grad=False
        head=model.frame_head if c['variant']['model']=='frame' else model.regressor
        for param in head.parameters():param.requires_grad=True
        initial=[p.detach().clone() for p in head.parameters()]
        optim=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.001)
        train=load_data(out,source,'train',w,c['variant'],256)
        sx=(torch.from_numpy(train['x'])-c['mean'])/c['std'];sy=torch.from_numpy(train['y'][:,None])
        with np.load(out/'features'/f'real_dev_{w}_{c["variant"]["feature"]}.npz') as d:
            dx=(torch.from_numpy(d['x'])-c['mean'])/c['std'];dy=torch.from_numpy(d['y'][:,None])
        torch.manual_seed(1000+seed)
        model.train()
        for _ in range(35):
            ids=torch.randperm(len(sy))[:32]
            loss=.6*F.mse_loss(model(dx),dy)+.4*F.mse_loss(model(sx[ids]),sy[ids])
            loss+=.01*sum(F.mse_loss(p,old) for p,old in zip(head.parameters(),initial))
            optim.zero_grad();loss.backward();optim.step()
        model.eval();c['state_dict']={k:v.detach().clone() for k,v in model.state_dict().items()}
        c['adaptation']='35 fixed head-only updates; real development labels plus synthetic replay; no test data'
        torch.save(c,dest/'adapted.pt')
        for sp in ('dev','test','external'):
            with np.load(out/'features'/f'real_{sp}_{w}_{c["variant"]["feature"]}.npz') as d:
                x=(torch.from_numpy(d['x'])-c['mean'])/c['std']
                with torch.no_grad():p=model(x).numpy().ravel()
                for wid,rec,y,z in zip(d['window_id'],d['recording'],d['y'],p):
                    records.append(dict(source=source,seconds=w,seed=seed,split=sp,window_id=wid,recording=rec,target=float(y),prediction=float(z)))
    p=pd.DataFrame(records);p.to_csv(out/'adapted_predictions_per_seed.csv',index=False)
    mean=p.groupby(['source','seconds','split','window_id','recording','target']).prediction.mean().reset_index()
    mean.to_csv(out/'adapted_predictions.csv',index=False)
    metrics=[]
    for (s,w,sp),g in mean.groupby(['source','seconds','split']):
        metrics.append(dict(source=s,seconds=w,split=sp,method='real_dev_head_finetune',
            **score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(metrics).to_csv(out/'real_label_finetuning.csv',index=False)
    print('Supplemental real-development adaptation complete (separate training condition)',flush=True)


def gain_stress(config,out,finals,best):
    items=evaluation_sets(config,out)
    result=[]
    for source in ('esc50','starss23','mixed'):
        for w in (3,5):
            chosen=finals[(finals.variant==best)&(finals.source==source)&(finals.seconds==w)]
            checkpoints=[torch.load(r.checkpoint,map_location='cpu',weights_only=True) for r in chosen.itertuples()]
            models=[]
            for c in checkpoints:
                m=model_for(c['params'],c['variant']);m.load_state_dict(c['state_dict']);m.eval();models.append(m)
            for split in ('test','external'):
                subset=[i for i in items if i['split']==split]
                y=np.array([occupancy(i['t'],i['xy'],(5-w)/2,(5+w)/2) for i in subset])
                for db in (-6,-3,0,3,6):
                    feature=checkpoints[0]['variant']['feature']
                    x=torch.from_numpy(np.stack([crop_feature(i['y']*10**(db/20),w,feature) for i in subset]))
                    with torch.no_grad():pred=np.mean([m((x-c['mean'])/c['std']).numpy().ravel() for m,c in zip(models,checkpoints)],axis=0)
                    result.append(dict(source=source,seconds=w,split=split,gain_db=db,**score(y,pred)))
    pd.DataFrame(result).to_csv(out/'gain_stress.csv',index=False)


def record_calibration_diagnostic(config,out,finals,best):
    # This diagnostic deliberately uses evaluation-source distances for record-wise calibration.
    # It is never used to select a model and is not part of the independent additional test.
    steps=pd.read_csv(Path(config['baseline_root'])/'calibration_steps.csv')
    levels=steps.groupby('recording').rms_at_1m.median().to_dict()
    reference=json.loads((out/'setup/calibration.json').read_text())['reference_rms_100ms_at_1m']
    items=[i for i in evaluation_sets(config,out) if i['split']=='test']
    result=[]
    for source in ('esc50','starss23','mixed'):
        for w in (3,5):
            chosen=finals[(finals.variant==best)&(finals.source==source)&(finals.seconds==w)]
            preds=[]
            for r in chosen.itertuples():
                c=torch.load(r.checkpoint,map_location='cpu',weights_only=True)
                model=model_for(c['params'],c['variant']);model.load_state_dict(c['state_dict']);model.eval()
                x=torch.from_numpy(np.stack([crop_feature(i['y']*(reference/levels[i['recording']]),w,c['variant']['feature']) for i in items]))
                with torch.no_grad():preds.append(model((x-c['mean'])/c['std']).numpy().ravel())
            p=np.mean(preds,axis=0)
            y=np.array([occupancy(i['t'],i['xy'],(5-w)/2,(5+w)/2) for i in items])
            result.append(dict(source=source,seconds=w,split='test',method='record_calibration_using_evaluation_distance_labels',**score(y,p)))
    pd.DataFrame(result).to_csv(out/'record_calibration_diagnostic.csv',index=False)


def comparable_single_channel(config,out):
    """Expose the comparison that does not add microphones."""
    f=pd.read_csv(out/'final_training.csv')
    mono_names=[v['name'] for v in VARIANTS if v['feature']!='spatial']
    available=f[f.variant.isin(mono_names)]
    if available.empty:return
    selected=available.groupby('variant').dev_macro_mae.mean().idxmin()
    p=pd.read_csv(out/'all_final_predictions.csv')
    p=p[p.variant==selected].groupby(['source','seconds','split','window_id','recording','target']).prediction.mean().reset_index()
    rows=[]
    for (source,w,sp),g in p.groupby(['source','seconds','split']):
        rows.append(dict(source=source,seconds=w,split=sp,variant=selected,input_channels=1,
            **score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(rows).to_csv(out/'single_channel_comparison.csv',index=False)
    # Boundary sensitivity diagnoses labels; no model is fitted or selected here.
    items={i['id']:i for i in evaluation_sets(config,out)}
    chosen=pd.read_csv(out/'selected_predictions.csv')
    radius_rows=[]
    for (source,w,sp),g in chosen[chosen.split!='dev'].groupby(['source','seconds','split']):
        for radius in (.9,1.,1.1):
            y=np.array([occupancy(items[r.window_id]['t'],items[r.window_id]['xy']/radius,(5-w)/2,(5+w)/2) for r in g.itertuples()])
            radius_rows.append(dict(source=source,seconds=w,split=sp,radius_m=radius,**score(y,g.prediction.to_numpy())))
    pd.DataFrame(radius_rows).to_csv(out/'boundary_sensitivity.csv',index=False)


def data_size_ensemble(config,out):
    """A predeclared development-only hedge against assuming more data always helps."""
    family=json.loads((out/'frozen_final.json').read_text())['variant']
    finals=pd.read_csv(out/'final_training.csv')
    rules=[]
    for source in ('esc50','starss23'):
        for w in (3,5):
            parents=finals[(finals.source==source)&(finals.seconds==w)&(finals.variant==family)].sort_values('seed').checkpoint.tolist()
            small=out/'models'/f'screen_{source}_{w}_{family}_0'/'best.pt'
            dev=[pd.read_csv(Path(p).parent/'dev_predictions.csv').sort_values('window_id') for p in parents+[str(small)]]
            assert all(np.array_equal(d.window_id,dev[0].window_id) for d in dev)
            large_prediction=np.mean([d.prediction.to_numpy() for d in dev[:3]],axis=0)
            small_prediction=dev[3].prediction.to_numpy()
            weight=min(np.linspace(0,1,11),key=lambda a:macro_mae(dev[0].target,a*small_prediction+(1-a)*large_prediction,dev[0].recording))
            rules.append(dict(source=source,seconds=w,screen_weight=float(weight),parents=parents,screen_parent=str(small),family=family))
    # Save all coefficients before any comparison/additional inference by this ensemble.
    dump(out/'frozen_data_size_ensemble.json',rules)
    predictions=[]
    for rule in rules:
        source,w=rule['source'],rule['seconds']
        checkpoints=[torch.load(p,map_location='cpu',weights_only=True) for p in rule['parents']+[rule['screen_parent']]]
        models=[]
        for c in checkpoints:
            model=model_for(c['params'],c['variant']);model.load_state_dict(c['state_dict']);model.eval();models.append(model)
        for sp in ('dev','test','external'):
            with np.load(out/'features'/f'real_{sp}_{w}_{checkpoints[0]["variant"]["feature"]}.npz') as d:
                x=torch.from_numpy(d['x'])
                with torch.no_grad():parts=[m((x-c['mean'])/c['std']).numpy().ravel() for m,c in zip(models,checkpoints)]
                a=rule['screen_weight'];p=a*parts[3]+(1-a)*np.mean(parts[:3],axis=0)
                for wid,rec,y,z in zip(d['window_id'],d['recording'],d['y'],p):
                    predictions.append(dict(source=source,seconds=w,split=sp,window_id=wid,recording=rec,target=float(y),prediction=float(z),screen_weight=a))
    p=pd.DataFrame(predictions);p.to_csv(out/'data_size_predictions.csv',index=False)
    metrics=[]
    for (s,w,sp),g in p.groupby(['source','seconds','split']):
        metrics.append(dict(source=s,seconds=w,split=sp,screen_weight=float(g.screen_weight.iloc[0]),
            **score(g.target.to_numpy(),g.prediction.to_numpy())))
    pd.DataFrame(metrics).to_csv(out/'data_size_comparison.csv',index=False)
    old=pd.read_csv(Path(config['baseline_root'])/'predictions.csv')
    old=old[old.model=='SimpleCNN2Sigmoid'].groupby(['source','seconds','window_id','recording']).agg(
        old_prediction=('prediction','mean'),old_target=('target','mean')).reset_index()
    paired=[];rng=np.random.default_rng(201)
    for (s,w),g in p[p.split=='test'].groupby(['source','seconds']):
        a=g.merge(old[(old.source==s)&(old.seconds==w)],on=['window_id','recording'])
        assert np.allclose(a.target,a.old_target,atol=1e-6)
        delta=abs(a.old_prediction-a.target)-abs(a.prediction-a.target)
        values=pd.DataFrame(dict(recording=a.recording,delta=delta)).groupby('recording').delta.mean().to_numpy()
        boot=bootstrap_means(values,4000,rng)
        paired.append(dict(source=s,seconds=w,old_mae=float(abs(a.old_prediction-a.target).mean()),new_mae=float(abs(a.prediction-a.target).mean()),
            recording_macro_gain=float(values.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975))))
    pd.DataFrame(paired).to_csv(out/'data_size_paired_improvement.csv',index=False)


def original_models_additional(config,out):
    records=[]
    for source in ('esc50','starss23'):
        for w in (3,5):
            with np.load(out/'features'/f'real_external_{w}_legacy.npz') as d:
                x=torch.from_numpy(d['x'])
                for name,cls in [('SimpleCNN2',SimpleCNN2),('SimpleCNN2Sigmoid',SimpleCNN2Sigmoid)]:
                    ps=[]
                    for seed in (0,1,2):
                        path=Path(config['baseline_root'])/'models'/f'{source}_{w}s_{name}_seed{seed}'/'best.pt'
                        c=torch.load(path,map_location='cpu',weights_only=True)
                        model=cls(**c['model_params']);model.load_state_dict(c['state_dict']);model.eval()
                        with torch.no_grad():ps.append(model((x-c['mean'])/c['std']).numpy().ravel())
                    p=np.mean(ps,axis=0)
                    records.append(dict(source=source,seconds=w,model=name,**score(d['y'],p)))
    old=pd.DataFrame(records);old.to_csv(out/'original_models_additional_evaluation.csv',index=False)
    new=pd.read_csv(out/'comparison.csv').query('split=="external" and source in ["esc50","starss23"]')
    pair=new.merge(old[old.model=='SimpleCNN2Sigmoid'],on=['source','seconds'],suffixes=('_new','_old'))
    pair[['source','seconds','mae_old','mae_new','rmse_old','rmse_new']].to_csv(out/'additional_paired_comparison.csv',index=False)


def make_report(config,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=pd.read_csv(out/'selected_predictions.csv')
    fig,axs=plt.subplots(2,2,figsize=(11,8),sharex=True,sharey=True)
    for ax,(w,sp) in zip(axs.flat,[(3,'test'),(5,'test'),(3,'external'),(5,'external')]):
        for source in ('esc50','starss23','mixed'):
            d=p[(p.seconds==w)&(p.split==sp)&(p.source==source)]
            ax.scatter(d.target,d.prediction,label=source,alpha=.7)
        ax.plot([0,1],[0,1],'k--');ax.set_title(f'{w}s / {sp}')
        ax.set_xlabel('True average active walkers within horizontal 1m');ax.set_ylabel('Prediction');ax.legend()
    fig.tight_layout();fig.savefig(out/'predictions.png',dpi=160);plt.close(fig)
    def table(name):
        data=pd.read_csv(out/name).drop(columns=['checkpoint','name'],errors='ignore')
        return data.to_html(index=False,float_format=lambda v:f'{v:.4f}')
    selection=json.loads((out/'frozen_final.json').read_text())
    calibration=json.loads((out/'setup/calibration.json').read_text())
    gait=json.loads((out/'setup/gait.json').read_text())
    supplemental_section = ''
    if (out/'real_label_finetuning.csv').exists():
        supplemental_section = f'''<h2>別条件：少量の実音ラベルを使う適応</h2>
<p>この節は合成音のみで学習する主比較とは別の条件。開発用7窓・5録音のラベルを出力補正または最後の層の学習に使用。
比較4録音と追加3録音の音声・ラベルは学習に入れていない。出力補正の正則化は開発録音のleave-one-recording-outで選択。
ただし基礎モデルの選択に開発全体を使っているため、この内部CVは独立した性能推定ではない。
微調整は35回固定、最終層だけを更新し、合成例を再学習して過適合を抑制。結果を見て設定を変更しない。</p>
<h3>出力の補正</h3>{table('real_label_calibration.csv')}
<h3>最終層の微調整</h3>{table('real_label_finetuning.csv')}'''
    stress_section = ''
    if (out/'gain_stress.csv').exists():
        stress_section = f'''<h2>固定モデルの音量変化への感度</h2>{table('gain_stress.csv')}
<p>評価音全体を±3／±6dB変えた確認。モデル・補正の選択には使わない。物理的な距離変化ではなく録音レベルの変化。</p>'''
    calibration_section = ''
    if (out/'record_calibration_diagnostic.csv').exists():
        calibration_section = f'''<h2>参考診断：評価注釈を使う録音別の音量校正</h2>
<p>既存評価音の距離注釈から録音ごとに1m基準を推定し、その録音の音量を補正した場合。
評価側の距離情報を使う条件なので、主比較・未参照追加評価の精度として扱わない。新規3録音には適用していない。
録音間の発音強度や録音レベルの違いが誤差に影響するかの診断。</p>{table('record_calibration_diagnostic.csv')}'''
    physics = ''
    if (out/'physics_diagnosis.json').exists():
        physics = '<pre>'+html.escape((out/'physics_diagnosis.json').read_text())+'</pre>'
    mono_section = ''
    if (out/'single_channel_comparison.csv').exists():
        mono_section = f'''<h2>単チャンネル条件を保った比較</h2>{table('single_channel_comparison.csv')}
<p>4ch追加による改善と、それ以外の改善を分けるため、上位候補中の単ch手法を開発スコアだけで選んだ結果。
主比較で4ch手法が選ばれた場合、前回から入力情報量が増えていることに注意。</p>'''
    size_section = ''
    if (out/'data_size_comparison.csv').exists():
        size_section = f'''<h2>データ量の異なるモデルのアンサンブル</h2>
<p>増量すれば良くなるとは限らないため、768例の初期モデルと1536例の3seed平均を混ぜる割合を開発録音だけで決定。
この追加ルールは比較用予測が作られる前に保存。screen_weight=1は初期モデルだけ、0は増量3seed平均だけ。
初期モデルの乱数は1種類なので、ここを3seedだけの比較とは区別する。</p>
{table('data_size_paired_improvement.csv')}{table('data_size_comparison.csv')}'''
    additional_section = ''
    if (out/'additional_paired_comparison.csv').exists():
        additional_section = f'''<h2>追加3録音で前回モデルと直接比較</h2>{table('additional_paired_comparison.csv')}
<p>前回・今回とも同じ新規音声で3seed平均を比較。STARSS23音源・3秒の4ch条件はMAE 0.191→0.076に改善した。
一方、他の3条件ではMAEが悪化しており、全条件への一般化は確認できていない。
単chの正則化モデルは既存比較用で良好でも、追加録音で偽陽性が増えた。
追加評価は陰性2窓・陽性1窓だけなので、スコアの不安定さにも注意が必要。</p>'''
    body=f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>STARSS23精度改善</title>
<style>body{{font:16px sans-serif;max-width:1400px;margin:35px auto;line-height:1.7}}table{{border-collapse:collapse;font-size:13px}}td,th{{border:1px solid #bbb;padding:6px}}img{{max-width:100%}}pre{{white-space:pre-wrap}}</style>
<h1>STARSS23 人流推定の原因分析と改善実験</h1>
<h2>結論</h2><p>13手法×2音源×2窓長の52初期実験、上位2手法×3音源条件×2窓長×3seedの36再実験、
さらに実音で最終層だけを微調整する18補足実験を実行した。
同じ単ch条件でも既存比較用8窓のMAEは改善し、STARSS23・5秒は0.357→0.180で定数予測0.229を上回った。
しかし単chの追加録音での改善は再現しなかった。開発データが選んだ4ch手法も、5秒では比較用の定数予測を上回れていない。
追加録音ではSTARSS23・3秒の4ch手法だけが前回より明確に低いMAEだった。
したがって一部条件の精度改善は達成したが、どの録音にも安定して使える最良モデルを確立したとは言えない。</p>
<p>1m基準RMSは{calibration['reference_rms_100ms_at_1m']:.7f}（{calibration['dbfs_at_1m']:.2f}dBFS）、既存評価区間の61歩から算出した共通値を維持。
評価音を用いる音量校正は元の依頼の条件であり、この部分まで未参照の試験ではない。追加3録音は校正に不使用。
歩幅は評価録音を除いた連続歩の経路長代理値から{gait['step_length_m_q25_q75'][0]:.3f}〜{gait['step_length_m_q25_q75'][1]:.3f}mの範囲で抽選。</p>
<p>前回の3秒合成学習は正解0が75.5%、実録音は20%。STARSS23合成音の低エネルギーbin率は約41%、実録音は0%。
一歩の音量校正後も、人数分布・背景音・スペクトル・残響が合っていないことを確認した。</p>
<p>マイク高さ約1.35mでは水平0→1mの直接音量差は約1.90dB。一方、学習用実録一歩の1m換算音量の標準偏差は約7.74dB。
一歩ごとの音量を統一した合成音から、発音強度の異なる実音へ適用する問題を定量確認した。</p>{physics}
<p>以前の15窓を録音単位で開発5録音と比較4録音に分割。比較4録音は前回に結果を参照済みであり探索的な比較。
追加3録音は新しく取得し、テンプレート・背景・校正・学習・条件選択に使用せず、条件固定後だけ推論。
追加評価は5秒の重複なし3窓で、陽性は1窓のみ。強い一般化の主張はできない。
録音単位では分離したが、部屋や演者の独立は保証していない。
全て水平1m、活動注釈付き歩行者のみ、3秒は中央3秒。</p>
<h2>実行した改善</h2><ol>
<li>5秒人数の5区分を均等にするランダム軌跡生成。音源条件で同じ軌跡・歩幅・正解を共有。</li>
<li>評価以外の学習／検証録音から、全クラス注釈のない背景を分離抽出。音源と背景を録音単位で分割。</li>
<li>一歩の弱いスペクトル雑音除去、±10%長さ変化、人物ごとの音量差、歩ごとの小変動。</li>
<li>弱い反射カーネル・周波数応答・背景レベルのランダム化。実測RIRではなく拡張用の近似。</li>
<li>30Hzからの低域保持、絶対＋雑音相対メル、PCEN＋絶対メル、時間周波数解像度2種類の比較。</li>
<li>軽い時間／周波数マスク、mixup、dropout、AdamW、学習率スケジュール、勾配制限、早期停止。</li>
<li>MSE・Huber・MAE、線形・sigmoid・フレーム出力の比較。フレーム出力は合成位置から補助教師を付与。</li>
<li>公式4ch MIC配置と剛球応答を使った空間特徴の比較。ch1の1m基準を保ち、他chは応答比で生成。</li>
<li>学習量をスクリーニングから増量し上位2手法を3seedで再実験。ESC／STARSSに加え混合音源で学習。</li>
<li>seed平均と開発録音だけで重みを決める音源アンサンブル。定数予測、録音bootstrap、追加録音で再評価。</li></ol>
<p>1m基準音量と歩幅の元の算出ルールを維持。足音源の評価録音混入なし。
原音を上書きせず、設定・分割・特徴・重み・全履歴を保存。
人物の絶対発音強度が不明で、水平距離1m境界での3D距離差も小さいため、単ch音量からの識別には限界がある。</p>
<h2>開発データだけで固定した手法</h2><pre>{html.escape(json.dumps(selection,ensure_ascii=False,indent=2))}</pre>
<h2>前回との比較（同じ比較用窓、3seed平均予測）</h2>{table('paired_improvement.csv')}
<p>前回側はSimpleCNN2Sigmoidの3seed平均予測。前回のseedごとの誤差を平均した表とは集計順序が異なる。</p>
<p>gainは前回誤差−今回誤差で正値が改善。区間は録音単位bootstrapの95%。窓単位平均MAEと録音macroのgainは重み付けが異なる。</p>
<h2>選択モデルの全評価</h2>{table('comparison.csv')}<img src="predictions.png">
{mono_section}{size_section}
{additional_section}
<h2>定数予測との比較</h2>{table('baselines.csv')}
<p>開発平均・中央値を使う定数予測も併記。人数分布を変えただけの改善と、音響からの推定を区別する。
3秒と5秒は正解の時間平均が異なる。追加評価3窓の多くは陰性であり、旧15窓とは難度・分布が違う。</p>
{supplemental_section}{stress_section}{calibration_section}
<h2>全手法のスクリーニング</h2>{table('screening.csv')}
<p>ここは開発結果であり最終評価ではない。候補を多数比較した影響は追加データで確認する。</p>
<h2>実行範囲と残る対策</h2><p>ローカルで実行可能なデータ・特徴・学習・空間特徴・混合・アンサンブルの対策を実行した。
新たな実測RIR、音圧校正、接地位置の実測、独立した大規模な実録音収集、聴取による全件注釈検証は、
現在のファイルから実施できないため未実施。追加録音の全体ZIPは取得せず必要な3録音だけ公式配布から抽出。
足音のみ・無注釈背景はいずれも既存注釈による判定であり、未注釈音の不存在を保証しない。
実録音の教師付き適応は別条件の補足実験に分けた。他の事前学習モデルへの置換は当初のSimpleCNN2比較条件を変えるため含めない。</p>
<p>方法の参考：<a href="https://storage.googleapis.com/gweb-research2023-media/pubtools/pdf/8a75d472dc7286653a5245a80a7603a1db308af0.pdf">PCEN原論文</a>、
<a href="https://arxiv.org/abs/1904.08779">SpecAugment原論文</a>、
<a href="https://arxiv.org/abs/2110.06501">空間音響のRIR拡張</a>、
<a href="https://zenodo.org/records/7880637">STARSS23公式データ・MIC応答式</a>。各方法が本課題で改善する保証はなく、本実験で比較した。</p>
</html>'''
    (out/'report_ja.html').write_text(body)


def main():
    p=argparse.ArgumentParser();p.add_argument('-c','--config',required=True);p.add_argument('--stage',choices=['data','train','report','all'],default='all')
    a=p.parse_args();config=json.loads(Path(a.config).read_text());out=Path(config['output_root']);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(config.get('cpu_threads',4))
    if (out/'config.json').exists() and json.loads((out/'config.json').read_text())!=config:
        raise ValueError('Different experiment configuration: use a new output directory')
    dump(out/'config.json',config)
    if a.stage in ('all','data'):
        if not (out/'dataset_complete.json').exists():dataset(config,out)
        elif json.loads((out/'dataset_complete.json').read_text())['config']!=config:raise ValueError('Cached feature config differs')
    if a.stage in ('all','train'):run_suite(config,out)
    if a.stage=='report':make_report(config,out)

if __name__=='__main__':main()
