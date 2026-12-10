import json,tempfile,unittest,sys
from pathlib import Path
import jobs


class PlanTests(unittest.TestCase):
    def test_native_variants_share_capture_and_do_not_override_baseline_noise(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();args=root/'args.json'
            args.write_text(json.dumps(['--asl',str(root/'asl'),'--mode','rgbd','--rgbd-depth-observations','tracked',
                '--track-filter','common','--select','superpoint','--z-max','40','--max-frames','40',
                '--seed','0','--initial-depth-seed','0','--depth-sigma-rel','.017']))
            cfg=dict(output=str(root/'out'),native_python=sys.executable,runtime_source=str(root/'runtime'),project_root=str(root/'project'),
                     native_trials=[dict(id='m3ed',args_file=str(args),gt=str(root/'gt.txt'))])
            plan=jobs.build_plan(cfg,root)
            native=[j for j in plan if j['kind']=='native'];self.assertEqual(len(native),7)
            for job in native:
                self.assertIn('.017',job['argv']);self.assertIn('--deterministic-ba',job['argv'])
                self.assertIn(str(root/'out/native-runtime'),job['inputs'])
                self.assertIn(str(root/'project/landmarks/flowcache.py'),job['inputs'])
            self.assertEqual(plan[0]['outputs'],[str(root/'out/native-runtime')])
            self.assertIn(str(root/'project/landmarks/cams.py'),plan[0]['inputs'])
            capture=native[0];self.assertIn('--save-front-cache',capture['argv'])
            for job in native[1:]:
                self.assertEqual(job['dependencies'],[capture['id']])
                self.assertIn(str(root/'out/m3ed/capture/track_cache'),job['argv'])
                self.assertIn('--record-track-confidence',job['argv'])
            soft=next(j for j in native if j['id'].endswith('soft-linear'))
            self.assertIn('soft',soft['argv']);self.assertIn('--track-depth-confidence-power',soft['argv'])
            self.assertEqual(plan[-1]['kind'],'evaluation');self.assertEqual(len(plan[-1]['dependencies']),7)
            coordinate=root/'coordinate.json';coordinate.write_text('{}')
            cfg['coordinate_variants']=[dict(name='image',config=str(coordinate),policy='record-control'),
                                        dict(name='image-soft',config=str(coordinate),policy='soft-linear')]
            extended=jobs.build_plan(cfg,root)
            candidates=[j for j in extended if j.get('role')=='coordinate']
            self.assertEqual(len(candidates),2)
            for job in candidates:
                self.assertIn('--track-coordinate-config',job['argv'])
                self.assertIn(str(coordinate),job['inputs'])
                self.assertEqual(job['dependencies'],['m3ed-capture'])
            self.assertEqual(len([j for j in extended if j['kind']=='coordinate-analysis']),2)
            self.assertIn(str(root/'tools/track_coordinate'),extended[0]['inputs'])
            self.assertIn(str(coordinate),extended[0]['inputs'])
            coordinate.write_text('{"depth_huber_sigma":2}')
            with self.assertRaisesRegex(ValueError,'Huber'):jobs.build_plan(cfg,root)

    def test_raw_trials_use_same_input_and_explicit_device(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();cfg=dict(output='{repo}/out',raw_python=sys.executable,assets='{repo}/assets',
                raw_trials=[dict(id='fomo',input='{repo}/clip.npz',hole_policy='nearest')])
            plan=jobs.build_plan(cfg,root)
            self.assertEqual(len(plan),2)
            for job in plan:
                self.assertIn(str(root/'clip.npz'),job['argv']);self.assertIn('cuda:0',job['argv'])
                self.assertIn('--cuda-memory-limit-mib',job['argv'])

    def test_joint_heading_adds_cpu_export_and_matched_reference_variants(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();args=root/'args.json';profile=root/'profile.json';profile.write_text('{}')
            args.write_text(json.dumps(['--asl',str(root/'asl'),'--mode','rgbd','--rgbd-depth-observations','tracked','--track-filter','common','--select','superpoint','--z-max','40','--max-frames','160','--seed','0','--initial-depth-seed','0','--output-frame','imu']))
            settings=dict(imu_config=str(root/'imu.json'),imu_csv=str(root/'imu.csv'),imu_timestamp_unit='ns',trajectory_frame='body',up_world=[0,0,1],max_frames=96,
                          variants=[dict(name='reference-visual',mode='visual',config=str(profile)),dict(name='reference-bias',mode='bias',config=str(profile))])
            cfg=dict(output=str(root/'out'),runtime_source=str(root/'runtime'),project_root=str(root/'project'),native_trials=[dict(id='case',args_file=str(args),gt=str(root/'gt'),joint_heading=settings)])
            plan=jobs.build_plan(cfg,root)
            export=next(j for j in plan if j['kind']=='joint-export')
            self.assertEqual(export['dependencies'],['case-capture'])
            self.assertIn('--trajectory-frame',export['argv'])
            candidates=[j for j in plan if j['kind']=='joint-reference'];self.assertEqual(len(candidates),2)
            for j in candidates:
                self.assertEqual(j['dependencies'],[export['id']]);self.assertIn('--output-frame',j['argv'])
                self.assertIn(str(root/'out/case/joint-input.npz'),j['argv'])
                self.assertIn(str(root/'tools/joint_heading'),j['inputs'])
            self.assertTrue(any('reference-bias=' in str(x) for x in plan[-1]['argv']))
            settings['trajectory_frame']='camera'
            with self.assertRaisesRegex(ValueError,'frame'):jobs.build_plan(cfg,root)
            settings['trajectory_frame']='body'
            settings['up_world']=[0,0,0]
            with self.assertRaises(ValueError):jobs.build_plan(cfg,root)
            settings['up_world']=[0,0,float('nan')]
            with self.assertRaises(ValueError):jobs.build_plan(cfg,root)

    def test_ids_and_reserved_baseline_flags_fail_before_planning(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with self.assertRaises(ValueError):jobs.build_plan({'output':'out','raw_trials':[{'id':'../escape','input':'clip'}]},root)
            args=root/'bad.json';args.write_text(json.dumps(['--tracker=cached']))
            with self.assertRaises(ValueError):jobs.build_plan({'output':'out','runtime_source':'runtime','project_root':'project',
                'native_trials':[dict(id='x',args_file=str(args))]},root)


if __name__=='__main__':unittest.main()
