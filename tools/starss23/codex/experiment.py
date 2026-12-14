"""Reproducible, evaluation-recording-disjoint STARSS23 occupancy experiment.

Run: python -m tools.starss23.codex.experiment -c template/starss23_experiment.json
Outputs retain digital amplitudes (FLOAT WAV); no per-scene peak normalization.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from model.cnn_model import SimpleCNN2, SimpleCNN2Sigmoid
from tools.common.files import write_json as dump, sha256_file as sha
from tools.common.audio import read_audio, reference_rms
from tools.common.trajectory import inside_duration, occupancy
from tools.common.stats import score
from tools.common.stats import bootstrap_means

FS = 16000



def logmel(y):
    # Match the project's 64-band, 10-ms hop, 512-point log-mel convention.
    power = librosa.feature.melspectrogram(
        y=y, sr=FS, n_fft=512, hop_length=160, n_mels=64,
        fmin=125, fmax=7500, htk=True, norm=None, power=2)
    return np.log(power + 1e-20).astype(np.float32)


def prepare(config, out):
    evaluation = Path(config['evaluation_root'])
    library = Path(config['library_root'])
    manifest_path = library / 'manifest.csv'
    primary_path = evaluation / 'data/primary_nonoverlap_5s.csv'
    primary = pd.read_csv(primary_path).sort_values(['recording', 'start_s'])
    if not len(primary):
        raise ValueError('No evaluation windows')
    if (primary.max_active_walkers > 1).any() or (primary.other_class_frame_fraction > 0).any():
        raise ValueError('Evaluation must contain at most one active actor and no other annotated class')
    for _, g in primary.groupby('recording'):
        if np.any(g.start_s.to_numpy()[1:] < g.end_s.to_numpy()[:-1] - 1e-7):
            raise ValueError('Overlapping primary evaluation windows')
    heldout = set(primary.recording)
    manifest = pd.read_csv(manifest_path)
    remaining = manifest[~manifest.recording.isin(heldout)].copy()
    # An entire recording is kept out of synthetic training for validation.
    records = sorted(remaining.recording.unique())
    if len(records) < 3:
        raise ValueError('Need at least three non-evaluation source recordings')
    valid_records = set(records[::4])
    remaining['split'] = np.where(remaining.recording.isin(valid_records), 'valid', 'train')
    remaining['input_path'] = remaining.relative_wav_path.map(lambda p: str(Path(config['step_root']) / p))
    if not remaining.input_path.map(lambda p: Path(p).is_file()).all():
        raise FileNotFoundError('Missing selected STARSS23 steps')
    pairs_path = Path(config['step_pairs'])
    pairs = pd.read_csv(pairs_path)
    # Neither evaluation recordings nor validation source recordings set gait parameters.
    train_records = set(remaining[remaining.split == 'train'].recording)
    pairs = pairs[pairs.recording.isin(train_records)]
    if len(pairs) < 3:
        raise ValueError('Insufficient independent training step pairs')
    step_range = np.quantile(pairs.path_step_length_m, [.25, .75]).tolist()
    speeds_path = Path(config['step_speeds'])
    speeds = pd.read_csv(speeds_path)
    speeds = speeds[speeds.recording.isin(train_records)]
    speed_range = np.quantile(speeds.speed_mps, [.25, .75]).tolist()
    if not 0 < step_range[0] <= step_range[1] or not 0 < speed_range[0] <= speed_range[1]:
        raise ValueError('Invalid gait ranges')
    pairs.to_csv(out / 'gait_pairs_used.csv', index=False)
    speeds.to_csv(out / 'gait_speeds_used.csv', index=False)

    # User-authorized test-domain calibration only: no test waveform is a training template.
    calibration = []
    for _, row in manifest[manifest.recording.isin(heldout)].iterrows():
        windows = primary[primary.recording == row.recording]
        if not ((windows.start_s <= row.original_start_s) &
                (windows.end_s >= row.original_end_s)).any():
            continue
        path = Path(config['step_root']) / row.relative_wav_path
        if sha(path) != row.sha256:
            raise ValueError(f'STEP checksum mismatch: {path}')
        y = read_audio(path)
        rms = reference_rms(y)
        calibration.append(dict(recording=row.recording, filename=row.filename,
                                distance_m=float(row.source_distance_m), rms=rms,
                                rms_at_1m=rms * float(row.source_distance_m), sha256=sha(path)))
    if len(calibration) < 3:
        raise ValueError('Insufficient evaluation-domain isolated steps for calibration')
    pd.DataFrame(calibration).to_csv(out / 'calibration_steps.csv', index=False)
    reference = float(np.median([r['rms_at_1m'] for r in calibration]))
    # Height inferred from training-only source positions; labels use horizontal distance.
    height = float(np.median(np.abs(remaining[remaining.split == 'train'].estimated_source_z_m)))
    gait = dict(step_length_m_q25_q75=step_range, speed_mps_q25_q75=speed_range,
                pair_count=len(pairs), speed_count=len(speeds),
                gait_recordings=sorted(train_records), mic_height_m=height,
                method='uniform per actor within training-only central 50%; step length is a trajectory proxy')
    dump(out / 'gait.json', gait)
    dump(out / 'calibration.json', dict(reference_rms_100ms_at_1m=reference,
         dbfs_at_1m=20 * np.log10(reference), steps=len(calibration),
         recordings=sorted({r['recording'] for r in calibration}),
         method='median of max-100ms-RMS * annotated 3D distance in metres; free-field 1/r assumption',
         scope='User-requested evaluation-domain calibration, not a blind test; no SPL calibration available'))

    # ESC validation groups are split by original Freesound ID (A/B variants stay together).
    esc_config_path = Path(config['esc_config'])
    esc_config = json.loads(esc_config_path.read_text())['config']
    esc_rows = []
    for tag, info in sorted(esc_config.items()):
        if tag.startswith('STARSS') or not info.get('flag', True) or info.get('category') != 'footsteps':
            continue
        if info.get('type') not in config['esc_surfaces']:
            continue
        for path in sorted((Path(config['esc_step_root']) / tag).glob('*.wav')):
            esc_rows.append(dict(recording=tag.split('-')[1], folder_tag=tag, input_path=str(path)))
    esc = pd.DataFrame(esc_rows)
    if esc.empty or esc.recording.nunique() < 2:
        raise ValueError('Need ESC footsteps from multiple original recordings')
    esc_valid = set(sorted(esc.recording.unique())[::4])
    esc['split'] = np.where(esc.recording.isin(esc_valid), 'valid', 'train')
    bank, audit_rows = {}, []
    for source, table in [('starss23', remaining), ('esc50', esc)]:
        bank[source] = {}
        for split in ['train', 'valid']:
            selected = table[table.split == split]
            bank[source][split] = []
            for row in selected.to_dict('records'):
                path = Path(row['input_path'])
                y = read_audio(path)
                digest = sha(path)
                if source == 'starss23' and digest != row['sha256']:
                    raise ValueError(f'Template checksum mismatch: {path}')
                gain = reference / reference_rms(y)
                z = (y * gain).astype(np.float32)
                normalized = out / 'normalized_steps' / source / split / row['folder_tag'] / path.name
                normalized.parent.mkdir(parents=True, exist_ok=True)
                sf.write(normalized, z, FS, subtype='FLOAT')
                bank[source][split].append(dict(y=z, tag=row['folder_tag'], path=str(normalized),
                                                original_sha256=digest))
                audit_rows.append(dict(source=source, split=split, recording=row['recording'],
                                       foot_tag=row['folder_tag'], input_path=str(path),
                                       sha256=digest, gain=gain, normalized_path=str(normalized),
                                       normalized_rms=reference_rms(z)))
    audit = pd.DataFrame(audit_rows)
    for source in bank:
        if not bank[source]['train'] or not bank[source]['valid']:
            raise ValueError(f'Empty source split: {source}')
        tr = set(audit[(audit.source == source) & (audit.split == 'train')].sha256)
        va = set(audit[(audit.source == source) & (audit.split == 'valid')].sha256)
        if tr & va:
            raise ValueError('Duplicate training/validation waveform')
    audit.to_csv(out / 'source_split.csv', index=False)
    dump(out / 'split_audit.json', dict(evaluation_recordings=sorted(heldout),
         starss_train_recordings=sorted(train_records), starss_valid_recordings=sorted(valid_records),
         evaluation_template_recording_overlap=[],
         template_counts={s: {sp: len(bank[s][sp]) for sp in bank[s]} for s in bank},
         official_split_policy='Custom recording-level split; some official dev-test recordings may be template sources; evaluation recordings always excluded'))
    used = [manifest_path, primary_path, pairs_path, speeds_path, esc_config_path]
    dump(out / 'input_provenance.json', {str(p): sha(p) for p in used})
    return primary, bank, gait


def make_scene(rng, index, gait):
    # Random pedestrian flow: one actor, independent random entry, speed and headings.
    # Radius strata improve support across the [0,1] target, without using test labels.
    radius = rng.uniform(*[(0, .7), (.7, 1.5), (1.5, 3)][index % 3])
    angle = rng.uniform(-np.pi, np.pi)
    p = radius * np.array([np.cos(angle), np.sin(angle)])
    speed = rng.uniform(*gait['speed_mps_q25_q75'])
    step = rng.uniform(*gait['step_length_m_q25_q75'])
    direction = rng.uniform(-np.pi, np.pi)
    t = np.arange(-1, 6.0001, .1)
    xy = [p]
    for _ in t[1:]:
        direction += rng.normal(0, .12)
        xy.append(xy[-1] + .1 * speed * np.array([np.cos(direction), np.sin(direction)]))
    xy = np.asarray(xy)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    steps_t = np.interp(np.arange(rng.uniform(0, step), arc[-1], step), arc, t)
    return dict(t=t, xy=xy, steps_t=steps_t, foot_step=step, speed=speed)


def simulate(scene, templates, reference_height, rng):
    y = np.zeros(5 * FS, np.float32)
    tag = sorted({r['tag'] for r in templates})[rng.integers(len({r['tag'] for r in templates}))]
    choices = [r for r in templates if r['tag'] == tag]
    events = []
    for ts in scene['steps_t']:
        xy = [np.interp(ts, scene['t'], scene['xy'][:, i]) for i in range(2)]
        distance = float(np.sqrt(np.dot(xy, xy) + reference_height ** 2))
        template = choices[rng.integers(len(choices))]
        # The reference template is already the received waveform at 1 m:
        # amplitude 1/r and propagation delay relative to that 1 m reference.
        arrival = ts + (distance - 1) / 343
        start = round(arrival * FS)
        a, b = max(0, start), min(len(y), start + len(template['y']))
        if b > a:
            y[a:b] += template['y'][a - start:b - start] / distance
        events.append(dict(time_s=float(ts), arrival_s=arrival, distance_3d_m=distance,
                           template_path=template['path'], template_sha256=template['original_sha256']))
    return y, tag, events


def generate(config, out, primary, bank, gait):
    features = {s: {w: {} for w in (3, 5)} for s in bank}
    scene_rows = []
    for split, count in [('train', config['train_scenes']), ('valid', config['valid_scenes'])]:
        rng = np.random.default_rng(config['data_seed'] + (0 if split == 'train' else 100000))
        scene_list = [make_scene(rng, i, gait) for i in range(count)]
        for source in bank:
            xs, ys = {3: [], 5: []}, {3: [], 5: []}
            audio_rng = np.random.default_rng(config['data_seed'] + (1 if split == 'train' else 100001))
            for i, scene in enumerate(scene_list):
                sid = f'{split}_{i:05d}'
                root = out / 'simulation' / source / split / sid
                root.mkdir(parents=True, exist_ok=True)
                y, tag, events = simulate(scene, bank[source][split], gait['mic_height_m'], audio_rng)
                sf.write(root / 'sim_mic0000.wav', y, FS, subtype='FLOAT')
                # Explicit foot tags and independently measured step length, no fake height encoding.
                pd.DataFrame([dict(id=0, start_time=-1., time_step=.1, height=1.7,
                    foot_step=scene['foot_step'], foot_tag=tag,
                    geom='LINESTRING (' + ', '.join(f'{p[0]} {p[1]}' for p in scene['xy']) + ')')]
                    ).to_csv(root / 'trajectory_tagged.csv', index=False)
                pd.DataFrame(dict(t=scene['t'], x=scene['xy'][:, 0], y=scene['xy'][:, 1])).to_csv(root / 'positions.csv', index=False)
                dump(root / 'footstep_info.json', events)
                targets = {str(w): occupancy(scene['t'], scene['xy'], (5 - w) / 2, (5 + w) / 2) for w in (3, 5)}
                dump(root / 'labels.json', targets)
                for w in (3, 5):
                    start = int((5 - w) / 2 * FS)
                    xs[w].append(logmel(y[start:start + w * FS]))
                    ys[w].append(targets[str(w)])
                scene_rows.append(dict(source=source, split=split, scene_id=sid, foot_tag=tag,
                    foot_step=scene['foot_step'], speed=scene['speed'], target_3=targets['3'], target_5=targets['5'],
                    peak=float(np.max(np.abs(y)))))
            for w in (3, 5):
                features[source][w][split] = (np.stack(xs[w]), np.asarray(ys[w], np.float32))
            print(f'Generated {source}/{split}: {count} scenes', flush=True)
    pd.DataFrame(scene_rows).to_csv(out / 'simulation_manifest.csv', index=False)
    evaluation = Path(config['evaluation_root'])
    eval_x, eval_y, eval_rows = {3: [], 5: []}, {3: [], 5: []}, []
    hashes = {}
    for row in primary.to_dict('records'):
        root = evaluation / 'clips' / row['window_id']
        wav = root / 'sim_mic0000.wav'
        traj = root / 'trajectory.csv'
        y = read_audio(wav)
        df = pd.read_csv(traj).sort_values('clip_time_s')
        if len(y) != FS * 5 or df.source_id.nunique() != 1 or (df.class_id != 6).any():
            raise ValueError(f'Invalid evaluation window: {root}')
        hashes[str(wav)], hashes[str(traj)] = sha(wav), sha(traj)
        for w in (3, 5):
            start = (5 - w) / 2
            target = occupancy(df.clip_time_s.to_numpy(), df[['x_m', 'y_m']].to_numpy(), start, start + w)
            if w == 5 and not np.isclose(target, row['gt_mean_active_walkers_1m_linear'], atol=1e-6):
                raise ValueError(f'Evaluation target differs from source: {row["window_id"]}')
            eval_x[w].append(logmel(y[round(start * FS):round((start + w) * FS)]))
            eval_y[w].append(target)
            eval_rows.append(dict(window_id=row['window_id'], recording=row['recording'], seconds=w,
                                   original_start_s=row['start_s'] + start, target=target))
    pd.DataFrame(eval_rows).to_csv(out / 'evaluation_windows.csv', index=False)
    dump(out / 'evaluation_provenance.json', hashes)
    for source in features:
        for w in (3, 5):
            features[source][w]['eval'] = (np.stack(eval_x[w]), np.asarray(eval_y[w], np.float32))
            for split, (x, y) in features[source][w].items():
                if not np.all((0 <= y) & (y <= 1)):
                    raise ValueError('Target outside [0,1]')
                dest = out / 'features' / f'{source}_{w}s_{split}.npz'
                dest.parent.mkdir(exist_ok=True)
                np.savez_compressed(dest, x=x, y=y)
    return features



def train(config, out, features, primary):
    torch.set_num_threads(config.get('cpu_threads', 4))
    device = torch.device(config.get('device', 'cpu'))
    metrics, predictions, histories = [], [], []
    for source in features:
        for w in (3, 5):
            data = features[source][w]
            # Fit feature statistics on synthetic training only. Preserve absolute amplitude across clips.
            mean = data['train'][0].mean(axis=(0, 2), keepdims=True)
            std = np.maximum(data['train'][0].std(axis=(0, 2), keepdims=True), 1e-4)
            tensors = {sp: (torch.from_numpy((x - mean) / std).to(device),
                            torch.from_numpy(y[:, None]).to(device)) for sp, (x, y) in data.items()}
            for seed in config['model_seeds']:
                for cls in (SimpleCNN2, SimpleCNN2Sigmoid):
                    torch.manual_seed(seed)
                    params = dict(freq_num=64, frame_num=data['train'][0].shape[-1], **config['cnn'])
                    model = cls(**params).to(device)
                    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
                    generator = torch.Generator().manual_seed(seed)
                    best, best_state, best_epoch = float('inf'), None, 0
                    for epoch in range(1, config['epochs'] + 1):
                        model.train()
                        x, y = tensors['train']
                        order = torch.randperm(len(y), generator=generator)
                        total = 0.
                        for ids in order.split(config['batch_size']):
                            ids = ids.to(device)
                            optimizer.zero_grad()
                            loss = torch.nn.functional.mse_loss(model(x[ids]), y[ids])
                            loss.backward()
                            optimizer.step()
                            total += loss.item() * len(ids)
                        model.eval()
                        with torch.no_grad():
                            vx, vy = tensors['valid']
                            valid = torch.nn.functional.mse_loss(model(vx), vy).item()
                        histories.append(dict(source=source, seconds=w, seed=seed, model=cls.__name__,
                                              epoch=epoch, train_mse=total / len(y), valid_mse=valid))
                        if valid < best:
                            best, best_epoch = valid, epoch
                            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    model.load_state_dict(best_state)
                    model.eval()
                    with torch.no_grad():
                        p = model(tensors['eval'][0]).cpu().numpy().ravel()
                    target = data['eval'][1]
                    row = dict(source=source, seconds=w, seed=seed, model=cls.__name__,
                               best_epoch=best_epoch, valid_mse=best, n_eval=len(target), **score(target, p))
                    metrics.append(row)
                    root = out / 'models' / f'{source}_{w}s_{cls.__name__}_seed{seed}'
                    root.mkdir(parents=True, exist_ok=True)
                    torch.save(dict(state_dict=best_state, model_class=cls.__name__, model_params=params,
                        mean=torch.from_numpy(mean), std=torch.from_numpy(std), config=config,
                        best_epoch=best_epoch), root / 'best.pt')
                    for r, gt, pred in zip(primary.to_dict('records'), target, p):
                        predictions.append(dict(source=source, seconds=w, seed=seed, model=cls.__name__,
                            window_id=r['window_id'], recording=r['recording'], target=float(gt), prediction=float(pred)))
                    print(f'{source} {w}s {cls.__name__} seed={seed}: MAE={row["mae"]:.4f}, best epoch={best_epoch}', flush=True)
                    pd.DataFrame(metrics).to_csv(out / 'metrics_per_seed.csv', index=False)
    pred_df = pd.DataFrame(predictions)
    pred_df.to_csv(out / 'predictions.csv', index=False)
    pd.DataFrame(histories).to_csv(out / 'learning_curves.csv', index=False)
    summary = pd.DataFrame(metrics).groupby(['source', 'seconds', 'model']).agg(
        mae_mean=('mae', 'mean'), mae_sd=('mae', 'std'), rmse_mean=('rmse', 'mean'),
        out_of_range_fraction=('out_of_range_fraction', 'mean')).reset_index()
    summary.to_csv(out / 'comparison.csv', index=False)
    baseline = []
    for source in features:
        for w in (3, 5):
            y = features[source][w]['eval'][1]
            for name, value in [('zero', 0), ('synthetic_training_mean', float(features[source][w]['train'][1].mean()))]:
                baseline.append(dict(source=source, seconds=w, baseline=name, value=value,
                                     **score(y, np.full_like(y, value))))
    pd.DataFrame(baseline).to_csv(out / 'baselines.csv', index=False)
    # Bootstrap entire recordings; repeated windows from a room/recording are not independent.
    paired = []
    pred_df['ae'] = abs(pred_df.prediction - pred_df.target)
    boot_rng = np.random.default_rng(20261208)
    for w in (3, 5):
        for name in ('SimpleCNN2', 'SimpleCNN2Sigmoid'):
            errors = pred_df[(pred_df.seconds == w) & (pred_df.model == name)].groupby(
                ['recording', 'source']).ae.mean().unstack()
            delta = (errors.esc50 - errors.starss23).to_numpy()
            bootstrap = bootstrap_means(delta,2000,boot_rng)
            paired.append(dict(seconds=w, model=name, recording_macro_mae_esc_minus_starss=float(delta.mean()),
                bootstrap_ci_low=float(np.quantile(bootstrap, .025)), bootstrap_ci_high=float(np.quantile(bootstrap, .975)),
                recordings=len(delta), meaning='positive: STARSS23 templates lower error; recording-cluster bootstrap, seeds averaged'))
    pd.DataFrame(paired).to_csv(out / 'paired_source_comparison.csv', index=False)
    return summary


def report(config, out, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p = pd.read_csv(out / 'predictions.csv')
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for ax, (w, model) in zip(axes.flat, [(3, 'SimpleCNN2'), (3, 'SimpleCNN2Sigmoid'), (5, 'SimpleCNN2'), (5, 'SimpleCNN2Sigmoid')]):
        for source in ('esc50', 'starss23'):
            q = p[(p.seconds == w) & (p.model == model) & (p.source == source)].groupby('window_id')[['target', 'prediction']].mean()
            ax.scatter(q.target, q.prediction, label=source, alpha=.7)
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1)
        ax.set_title(f'{w}s / {model}')
        ax.set_xlabel('True mean active walkers within horizontal 1 m')
        ax.set_ylabel('Predicted mean (averaged over seeds)')
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'predictions.png', dpi=160)
    plt.close(fig)
    calibration = json.loads((out / 'calibration.json').read_text())
    gait = json.loads((out / 'gait.json').read_text())
    baseline = pd.read_csv(out / 'baselines.csv')
    paired = pd.read_csv(out / 'paired_source_comparison.csv')
    diagnostic_rows = []
    for source in ('esc50', 'starss23'):
        for w in (3, 5):
            for split in ('train', 'valid', 'eval'):
                with np.load(out / 'features' / f'{source}_{w}s_{split}.npz') as data:
                    x, y = data['x'], data['y']
                    diagnostic_rows.append(dict(source=source, seconds=w, split=split,
                        target_mean=float(y.mean()), zero_target_fraction=float((y == 0).mean()),
                        mean_logmel=float(x.mean()), low_energy_bin_fraction=float((x < -30).mean())))
    diagnostics = pd.DataFrame(diagnostic_rows)
    diagnostics.to_csv(out / 'domain_diagnostics.csv', index=False)
    eval_count = int((p.seconds == 5).sum() / (2 * 2 * len(config['model_seeds'])))
    best = summary.loc[summary.mae_mean.idxmin()]
    constant = baseline[(baseline.source == best.source) & (baseline.seconds == best.seconds) &
                        (baseline.baseline == 'synthetic_training_mean')].iloc[0]
    result_note = ('この条件は合成学習平均の定数予測より低いMAEでした。' if best.mae_mean < constant.mae else
                   'この条件でも合成学習平均の定数予測を上回れず、人数推定が有効に転移したとは言えません。')
    text = f'''<!doctype html><html lang="ja"><meta charset="utf-8"><title>STARSS23比較実験</title>
<style>body{{font:16px sans-serif;max-width:1200px;margin:40px auto;line-height:1.7}}table{{border-collapse:collapse;font-size:14px}}td,th{{padding:8px;border:1px solid #ccc}}img{{max-width:100%}}pre{{white-space:pre-wrap}}</style>
<h1>STARSS23 足音による平均人数推定の比較実験</h1>
<p>音源2種類 × 3秒／5秒 × SimpleCNN2／SimpleCNN2Sigmoid。各条件{len(config['model_seeds'])} seed、
学習{config['train_scenes']}・検証{config['valid_scenes']}独立ランダム軌跡、{config['epochs']} epoch。
評価は足音のみの注釈を持つ重複なし{eval_count}区間。3秒は5秒区間の中央3秒。
水平半径1m以内の活動注釈付き歩行者の人数時間を窓長で割る。最大1人のため正解は[0,1]。
線分と円の交差を解析的に積分し、100ms注釈の終端は最大100ms保持。</p>
<h2>比較結果（人数単位、seedごとの評価値の平均）</h2>{summary.to_html(index=False, float_format=lambda v: f'{v:.5f}')}
<p>最小MAEの条件は {best.source} / {best.seconds}秒 / {best.model}：{best.mae_mean:.5f}。
同じ窓長・音源条件の合成学習平均を返す定数予測はMAE {constant.mae:.5f}。{result_note}
評価で最小となった条件の記述であり、独立テストによるモデル選定ではありません。
3秒と5秒は正解自体の時間平均が異なるため、誤差の大小だけで窓長の優劣を断定しません。</p>
<p>mae_sdはseed間の標準偏差。推定値はクリップせず評価。最良epochは合成検証データだけで選択。
表はseed平均の誤差、図はseed平均予測。</p><img src="predictions.png">
<h2>定数予測との比較</h2>{baseline.to_html(index=False, float_format=lambda v: f'{v:.5f}')}
<h2>合成音と実録音の違いの確認</h2>{diagnostics.to_html(index=False, float_format=lambda v: f'{v:.5f}')}
<p>mean_logmelは自然対数メルパワーの全bin平均、low_energy_bin_fractionは自然対数パワーが−30未満の割合。
一歩の基準音量を揃えても、連続した背景音と切り出し音源の間欠性は一致しない。
学習分布と評価分布の平均人数にも差がある。これらは実録音への適用誤差の要因として考えられるが、
寄与の特定には追加の対照実験が必要。今回の評価結果を使った再学習・モデル選択は行っていない。</p>
<h2>音源比較の不確実性</h2>{paired.to_html(index=False, float_format=lambda v: f'{v:.5f}')}
<p>録音ごと・seed平均のMAE差。95%区間は録音単位の再標本化。正値はSTARSS23音源が良好。
少数の選別録音なので、一般化や優劣の確定には追加の独立評価が必要。</p>
<h2>音量校正</h2><pre>{html.escape(json.dumps(calibration, ensure_ascii=False, indent=2))}</pre>
<p>各テンプレートの最大100ms RMSを共通の1m基準に合わせ、3次元距離rに対して振幅1/r、伝搬遅延を付与。
FLOAT WAVで保存し、クリップ別ピーク正規化なし。評価波形は元のレベルを維持。
評価音からの校正は指定に沿った評価ドメインへの適応であり、完全な未参照テストではない。
STARSS23テンプレートは録音済み残響を含むため、新しい室内反射は追加せず直接伝搬のみ。
ESCとSTARSSの靴・床・残響・音源品質差は残る。dBFSはデジタル振幅でありdB SPLではない。</p>
<h2>歩幅と速度</h2><pre>{html.escape(json.dumps(gait, ensure_ascii=False, indent=2))}</pre>
<p>評価・合成検証音源の録音を除いた連続一歩ペアから歩幅代理値を算出。
中央50%範囲の一様分布で人物ごとに歩幅と速度を抽選。歩行開始位相と方向もランダム。
同一の軌跡・歩幅を2音源条件で共有し、foottag・一歩ごとのテンプレート・発生時刻を保存。
人の位置は身体由来で、物理的な左右足接地点の正解ではない。</p>
<h2>評価範囲と制約</h2><p>他クラスの注釈がないことを足音のみの定義とし、無雑音や聴取確認済みを意味しない。
静止者・無音歩行者を含む全員の占有を示す正解ではない。元データは以前の歩行条件検討に使用済み。
録音単位で評価と学習テンプレートを分離し、合成学習／検証も別録音。
公式dev-train/dev-testにまたがる独自分割であり公式ベンチマークスコアではない。
ESCは既存のwood音源を使用し、元Freesound ID単位で分割。
合成軌跡は1人・初期半径3層のランダム歩行で、実環境の密度分布を再現したものではない。
音量校正以外のモデル選択・特徴標準化・歩幅推定に評価データを使わない。</p>
<p>参考：<a href="https://zenodo.org/records/7880637">STARSS23公式データ</a>、
<a href="https://proceedings.neurips.cc/paper_files/paper/2023/file/e6c9671ed3b3106b71cafda3ba225c1a-Paper-Datasets_and_Benchmarks.pdf">STARSS23論文</a>。</p>
<h2>再現設定</h2><pre>{html.escape(json.dumps(config, ensure_ascii=False, indent=2))}</pre></html>'''
    (out / 'report_ja.html').write_text(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-c', '--config', required=True)
    parser.add_argument('--reuse-features', action='store_true')
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    out = Path(config['output_root'])
    out.mkdir(parents=True, exist_ok=True)
    # Avoid silently reusing features produced with different calibration, splits, or settings.
    if args.reuse_features:
        if json.loads((out / 'config.json').read_text()) != config:
            raise ValueError('Saved feature configuration differs')
        features = {s: {w: {} for w in (3, 5)} for s in ('esc50', 'starss23')}
        for s in features:
            for w in (3, 5):
                for sp in ('train', 'valid', 'eval'):
                    with np.load(out / 'features' / f'{s}_{w}s_{sp}.npz') as data:
                        features[s][w][sp] = (data['x'], data['y'])
        primary = pd.read_csv(Path(config['evaluation_root']) / 'data/primary_nonoverlap_5s.csv').sort_values(['recording', 'start_s'])
    else:
        dump(out / 'config.json', config)
        primary, bank, gait = prepare(config, out)
        features = generate(config, out, primary, bank, gait)
    summary = train(config, out, features, primary)
    report(config, out, summary)
    print(summary.to_string(index=False), flush=True)
    print(f'Report: {out / "report_ja.html"}', flush=True)


if __name__ == '__main__':
    main()
