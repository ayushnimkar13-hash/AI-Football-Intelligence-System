import unittest
import numpy as np
import pandas as pd
from backend_upgrade.refinement import switch_boundaries,correct_motion,formation_candidates
from backend_upgrade.calibration import validate_calibration
from backend_upgrade.validation import event_metrics
from backend_upgrade.patching import patch_main

class Tests(unittest.TestCase):
    def test_switch(self):
        votes=[(i,1 if i<30 else 2,.8) for i in range(60)]
        self.assertEqual(switch_boundaries(votes,10,1),[(30,1,2)])
    def test_single_noise(self):
        votes=[(i,2 if i==30 else 1,.8) for i in range(60)]
        self.assertEqual(switch_boundaries(votes,10,1),[])
    def test_motion(self):
        tracks={'players':[{1:{'position_transformed':[x,10]}} for x in [10,10.1,40,10.3,10.4]]}
        r=correct_motion(tracks,25); self.assertTrue(any(x['reason']=='isolated_spike' for x in r)); self.assertIsNone(tracks['players'][2][1]['position_transformed']); self.assertAlmostEqual(tracks['players'][4][1]['distance'],.2)
    def test_calibration(self):
        pts=[[0,0],[10,0],[10,10],[0,10]]; self.assertLess(validate_calibration(pts,pts)['fit']['max_error_m'],1e-6)
    def test_events(self):
        a=pd.DataFrame({'event_type':['pass','pass'],'start_time_s':[1.,1.1]}); b=a.iloc[:1]; self.assertEqual(event_metrics(a,b)['tp'],1)
    def test_formation_gate(self):
        self.assertEqual(formation_candidates({'players':[{}]},25,{})[0]['formation_candidate'],'')
    def test_patch(self):
        source='''def main():\n    video_frames = []\n    tracks = {}\n    tracker = Tracker()\n    fps = 25\n    speed_and_distance_estimator.add_speed_and_distance_to_tracks(tracks)\n    team_assigner = TeamAssigner()\n    report = team_assigner.assign_teams_temporally(video_frames, tracks)\n    player_assigner = PlayerBallAssigner()\n'''
        patched=patch_main(source); self.assertIn('refine_tracks(video_frames',patched); self.assertEqual(patch_main(patched),patched); self.assertNotIn('add_speed_and_distance_to_tracks(tracks)',patched)
if __name__=='__main__': unittest.main()
