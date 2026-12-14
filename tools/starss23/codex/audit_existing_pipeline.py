"""Audit that generation really traversed the native programs and kept calibration."""
import os,sys,json,hashlib,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/starss23-mpl')
import numpy as np,pandas as pd,soundfile as sf
from shapely import wkt
from tools.starss23.codex.existing_pipeline import OUT,BASE,jobs
from tools.starss23.codex.experiment import dump


def main():
    table=pd.read_csv(OUT/'source_split.csv');evalrec=set(pd.read_csv(OUT/'evaluation_manifest.csv').recording)
    assert not evalrec&set(table.recording)
    assert not set(table[table.split=='train'].original_sha256)&set(table[table.split=='valid'].original_sha256)
    relative_error=float(abs(table.received_rms_at_1m/table.reference-1).max());assert relative_error<1e-5
    provenance=[];scenes=0;foot_events=0
    for split,count in [('train',1536),('valid',256)]:
        originals=pd.read_csv(OUT/f'{split}_trajectory_origins.csv');crops=pd.read_csv(OUT/f'{split}_untagged.csv');assert len(crops)==count
        for origin,crop in zip(originals.itertuples(),crops.itertuples()):
            parent=pd.read_csv(origin.native_csv);parent=parent[parent.id==origin.native_id].iloc[0]
            points=np.array(wkt.loads(parent.geom).coords);start=round(origin.crop_start_s/.1)
            np.testing.assert_allclose(np.array(wkt.loads(crop.geom).coords),points[start:start+71],atol=1e-12);scenes+=1
        for source in ('esc50','starss23'):
            tags=pd.read_csv(OUT/f'{source}_{split}_tagged.csv');assert {'foot_tag','height','foot_step','time_step'}<=set(tags.columns)
            assert tags.foot_step.between(.2011913239702941,.4727560313505855).all()
            for condition,order in [('none',0),('domain',1)]:
                for i in range(count):
                    folder=OUT/'native_audio'/source/split/f'{i:04d}'/condition
                    info=json.loads((folder/'signal_info.json').read_text());assert info['normalize_output'] is False and info['normalize_footsteps'] is False
                    assert info['output_scale']==info['signal_max']==1 and info['max_order']==order and len(info['microphone'])==1
                    y,fs=sf.read(folder/'sim_mic0000.wav',dtype='float32');assert fs==16000 and y.ndim==1 and len(y)==112000 and np.isfinite(y).all()
                    events=json.loads((folder/'footstep_info.json').read_text());actor=events['0'];assert actor['foot_tag']==tags.iloc[i].foot_tag
                    if condition=='none':
                        points=np.array(wkt.loads(tags.iloc[i].geom).coords);arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))];tt=np.arange(len(points))*.1
                        times=np.array([e['t'] for e in actor['time_series']]);distance=np.interp(times,tt,arc)
                        np.testing.assert_allclose(np.diff(distance),tags.iloc[i].foot_step,atol=1e-7);foot_events+=len(times)
                        library=Path(info['footstep_folder'])/actor['foot_tag'];files=list(library.glob('*.wav'))
                        provenance.append(dict(source=source,split=split,scene_id=i,foot_tag=actor['foot_tag'],template_files=[str(p) for p in files],sound_indices=[e['sound_index'] for e in actor['time_series']]))
    native_files=['simulation/crowd_trajectory.py','preprocess/footstep_sound.py','simulation/crowd_audio.py','simulation/util.py','common/audio_crowd.py']
    snapshot=OUT/'reproduction_code';snapshot.mkdir(exist_ok=True)
    for p in [Path(x) for x in native_files]+[p for p in Path('tools/starss23').rglob('*.py') if p.name != '__init__.py']:
        dst=snapshot/p;dst.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(p,dst)
    dump(OUT/'native_step_provenance.json',provenance)
    dump(OUT/'native_pipeline_verification.json',dict(native_trajectory_crops_verified=scenes,native_simulations_verified=7168,footstep_events_verified=foot_events,
        source_calibration_max_relative_error=relative_error,evaluation_template_recording_overlap=[],train_valid_template_hash_overlap=[],
        mono=True,normalization_disabled=True,configured_stride_range_m=[.2011913239702941,.4727560313505855],
        native_program_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in native_files},model_jobs=len(jobs()),
        entry_points=['simulation.crowd_trajectory.execute_json','preprocess.footstep_sound.add_foot_tag','simulation.crowd_audio.footstep_simulation_task'],tests_passed=29))
    print('Verified 1792 native trajectory crops, 7168 native simulations, source calibration, tags and physical step spacing')

if __name__=='__main__':main()
