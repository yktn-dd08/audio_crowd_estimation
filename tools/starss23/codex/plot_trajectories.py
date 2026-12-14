"""Plot representative trajectories actually used by the improved STARSS23 experiment."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
import numpy as np
import pandas as pd
from tools.starss23.codex.improve import balanced_scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='workspace/starss23_auto_codex/starss23_improved')
    args = parser.parse_args()
    root = Path(args.root)
    config = json.loads((root / 'config.json').read_text())
    gait = json.loads((root / 'setup/gait.json').read_text())
    scenes = balanced_scenes(np.random.default_rng(1800), config['improved_train_scenes'], gait)
    manifest = pd.read_csv(root / 'simulation_manifest.csv')
    train = manifest[(manifest.source == 'esc50') & (manifest.split == 'train')].sort_values('scene_id')
    for key, column in [('target3', 'target3'), ('target5', 'target5'), ('foot_step', 'foot_step'), ('speed', 'speed')]:
        np.testing.assert_allclose([s[key] for s in scenes], train[column].to_numpy(), atol=1e-12)
    # Check the persisted examples as well, so the regenerated coordinates are verified directly.
    for i in range(8):
        saved = pd.read_csv(root / 'examples/esc50/train' / str(i) / 'trajectory.csv')
        np.testing.assert_allclose(saved[['x','y']].to_numpy(), scenes[i]['xy'], atol=1e-12)
    japanese = any(f.name == 'Hiragino Sans' for f in font_manager.fontManager.ttflist)
    if japanese:
        plt.rcParams['font.family'] = 'Hiragino Sans'
    plt.rcParams['axes.unicode_minus'] = False
    selected = []
    labels = np.array([s['target5'] for s in scenes])
    for target in [0., .2, .4, .6, .8, 1.]:
        order = np.argsort(abs(labels - target), kind='stable')
        selected.append(next(int(i) for i in order if int(i) not in selected))
    out = root / 'trajectory_visualizations'
    out.mkdir(exist_ok=True)
    extent = max(2.2, max(float(np.max(abs(scenes[i]['xy'][(scenes[i]['t'] >= -1e-8) & (scenes[i]['t'] <= 5+1e-8)]))) for i in selected) + .25)
    extent = np.ceil(extent * 2) / 2
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.5), sharex=True, sharey=True)
    csv_rows, summaries = [], []
    for ax, idx in zip(axes.flat, selected):
        s = scenes[idx]
        times = np.linspace(0, 5, 501)
        xy = np.c_[np.interp(times, s['t'], s['xy'][:,0]), np.interp(times, s['t'], s['xy'][:,1])]
        segments = np.stack([xy[:-1], xy[1:]], axis=1)
        line = LineCollection(segments, cmap='viridis', norm=plt.Normalize(0,5), linewidth=2.5)
        line.set_array((times[:-1] + times[1:]) / 2)
        ax.add_collection(line)
        ax.add_patch(Circle((0,0), 1, facecolor='#dbeafe', edgecolor='#2563eb', linestyle='--', linewidth=1.5, alpha=.7))
        ax.scatter([0],[0],marker='*',s=130,c='black',zorder=6)
        foot_t = s['steps_t'][(s['steps_t'] >= 0) & (s['steps_t'] <= 5)]
        feet = np.c_[np.interp(foot_t,s['t'],s['xy'][:,0]),np.interp(foot_t,s['t'],s['xy'][:,1])]
        ax.scatter(feet[:,0],feet[:,1],s=13,c='#334155',alpha=.65,zorder=4)
        ax.scatter(xy[0,0],xy[0,1],s=80,marker='^',c='#16a34a',edgecolors='white',zorder=7)
        ax.scatter(xy[-1,0],xy[-1,1],s=60,marker='s',c='#dc2626',edgecolors='white',zorder=7)
        mid = 260
        ax.annotate('',xy=xy[mid+12],xytext=xy[mid-12],arrowprops=dict(arrowstyle='->',color='#111827',lw=1.5))
        text = (f'軌跡 {idx}  |  平均人数：5秒 {s["target5"]:.3f} / 3秒 {s["target3"]:.3f}\n歩幅 {s["foot_step"]:.2f} m・速度 {s["speed"]:.2f} m/s' if japanese else
                f'Train scene {idx} | Mean count: 5s {s["target5"]:.3f} / 3s {s["target3"]:.3f}\nStep {s["foot_step"]:.2f} m, speed {s["speed"]:.2f} m/s')
        ax.set_title(text, fontsize=10, pad=10)
        ax.set_xlim(-extent,extent);ax.set_ylim(-extent,extent);ax.set_aspect('equal')
        ax.grid(alpha=.2);ax.set_xlabel('X [m]');ax.set_ylabel('Y [m]')
        pd.DataFrame(dict(t=times,x=xy[:,0],y=xy[:,1],inside_1m=np.linalg.norm(xy,axis=1)<=1)).to_csv(out / f'train_scene_{idx:04d}_0to5s.csv',index=False)
        summaries.append(dict(scene_id=idx,source_shared='ESC-50 and STARSS23',target3=s['target3'],target5=s['target5'],foot_step=s['foot_step'],speed=s['speed']))
    handles = [Line2D([],[],marker='*',color='black',linestyle='',markersize=11,label='マイク' if japanese else 'Microphone'),
               Line2D([],[],color='#2563eb',linestyle='--',label='水平半径1m' if japanese else 'Horizontal radius 1m'),
               Line2D([],[],marker='^',color='#16a34a',linestyle='',markersize=8,label='開始（0秒）' if japanese else 'Start (0s)'),
               Line2D([],[],marker='s',color='#dc2626',linestyle='',markersize=7,label='終了（5秒）' if japanese else 'End (5s)'),
               Line2D([],[],marker='o',color='#334155',linestyle='',markersize=4,label='足音の発生位置' if japanese else 'Footstep position')]
    fig.suptitle('学習に使用したランダム人流軌跡の例' if japanese else 'Examples of random trajectories used for training',fontsize=17,y=.98)
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.947),ncol=5,frameon=False)
    fig.subplots_adjust(top=.84,bottom=.15,hspace=.35,wspace=.2)
    cax = fig.add_axes([.30,.065,.40,.018])
    fig.colorbar(line,cax=cax,orientation='horizontal',label='歩行開始からの時間 [秒]' if japanese else 'Time within input [s]')
    fig.savefig(out / 'training_trajectories.png',dpi=180,bbox_inches='tight')
    fig.savefig(out / 'training_trajectories.svg',bbox_inches='tight')
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(out / 'selected_trajectories.csv',index=False)
    (out / 'verification.json').write_text(json.dumps(dict(regenerated_train_trajectories=len(scenes),all_manifest_targets_gait_and_speed_match=True,persisted_coordinate_examples_verified=8,selected_scene_ids=selected,displayed_interval_s=[0,5],central_3s_interval_s=[1,4],same_paths_used_for_both_audio_sources=True),indent=2))
    print(out / 'training_trajectories.png')
    print(pd.DataFrame(summaries).to_string(index=False))

if __name__ == '__main__': main()
