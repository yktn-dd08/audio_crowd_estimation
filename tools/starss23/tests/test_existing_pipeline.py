import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/starss23-mpl')
os.environ.setdefault('XDG_CACHE_HOME','/private/tmp/starss23-cache')
import json,tempfile,unittest,random
from pathlib import Path
import numpy as np,pandas as pd,soundfile as sf,geopandas as gpd
from shapely.geometry import Polygon,Point,LineString
from simulation.util import CrowdTrajectory,FootstepSound
from simulation.crowd_audio import audio_crowd_simulation
from preprocess.footstep_sound import add_foot_tag

class ExistingPipelineTest(unittest.TestCase):
    def test_native_generator_honours_time_step_and_time_budget(self):
        random.seed(111);g=CrowdTrajectory(Polygon([(-20,-20),(20,-20),(20,20),(-20,20)]))
        g.set_crowd_trajectory(1800,0,2,v=.65,v_sigma=.16,time_step=.1,person_speed_sigma=.18)
        d=g.crowd_trj_df;self.assertEqual(len(d),1);self.assertEqual(d.time_step.iloc[0],.1)
        self.assertLessEqual((len(d.geom.iloc[0].coords)-1)*.1,2)
    def test_input_amplitude_can_be_preserved_without_changing_default(self):
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)/'tag';folder.mkdir();y=(.006*np.sin(np.arange(1600)*.1)).astype(np.float32);sf.write(folder/'a.wav',y,16000,subtype='FLOAT')
            raw=FootstepSound(folder=td,normalize=False).get_wav('tag',0)
            old=FootstepSound(folder=td).get_wav('tag',0)
            np.testing.assert_allclose(raw,y,atol=0);self.assertAlmostEqual(old.std(),1)
    def test_native_tag_program_adds_configured_stride_per_person(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);inp=root/'in.csv';out=root/'out.csv'
            pd.DataFrame([dict(id=i,start_time='2026-12-10',geom=LineString([(0,0),(1,0)]).wkt) for i in range(20)]).to_csv(inp,index=False)
            sound=root/'sound.json';sound.write_text(json.dumps({'config':{'tag':dict(file='tag.wav',segment=[0,1],flag=True)}}))
            config=root/'tag.json';config.write_text(json.dumps(dict(random_state=9,height=[170,170],foot_step=[.201,.473])))
            add_foot_tag(str(inp),str(out),str(sound),str(config));d=pd.read_csv(out)
            self.assertTrue(d.foot_step.between(.201,.473).all());self.assertGreater(d.foot_step.std(),.01);self.assertTrue((d.height==1.7).all())
    def test_native_renderer_preserves_calibrated_level_when_configured(self):
        with tempfile.TemporaryDirectory() as td:
            r=Path(td);bank=r/'bank/tag';bank.mkdir(parents=True)
            sf.write(bank/'a.wav',.01*np.sin(np.arange(1600)*.1),16000,subtype='FLOAT')
            room=r/'room.shp';mic=r/'mic.shp'
            gpd.GeoDataFrame({'id':[0]},geometry=[Polygon([(-4,-4),(4,-4),(4,4),(-4,4)])],crs=3857).to_file(room)
            gpd.GeoDataFrame({'id':[0],'height':[.05]},geometry=[Point(0,0)],crs=3857).to_file(mic)
            csv=r/'crowd.csv';pd.DataFrame([dict(id=0,start_time='2026-12-10',geom=LineString([(1,0),(1.02,0)]).wkt,foot_tag='tag',height=1.7,foot_step=.3,time_step=.1)]).to_csv(csv,index=False)
            for norm in (False,True):audio_crowd_simulation(str(csv),str(room),str(r/str(norm)),mic_shp=str(mic),max_order=0,distance_list=[1],footstep_folder=str(r/'bank'),normalize_footsteps=False,normalize_output=norm,n_jobs=1,output_duration=.5,random_seed=5)
            a,fs=sf.read(r/'False/sim_mic0000.wav');b,_=sf.read(r/'True/sim_mic0000.wav')
            info=json.loads((r/'False/signal_info.json').read_text());self.assertEqual(info['signal_max'],1);self.assertEqual(info['output_scale'],1);self.assertGreater(info['raw_signal_max'],0)
            self.assertEqual(len(a),8000);self.assertGreater(abs(a).max(),0);self.assertLess(abs(a).max(),.01)
            np.testing.assert_allclose(a,b*abs(a).max(),atol=1e-12)

if __name__=='__main__':unittest.main()
