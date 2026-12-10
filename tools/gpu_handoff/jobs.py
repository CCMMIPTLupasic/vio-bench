"""Pure job planning. Never imports torch, probes hardware or runs subprocesses."""
import json,re,sys
from pathlib import Path

HERE=Path(__file__).parent


def build_plan(config,repo):
    repo=Path(repo).resolve();context={'repo':str(repo)}
    def expand(value):return str(value).format_map(context)
    def path(value):
        p=Path(expand(value));return str(p if p.is_absolute() else repo/p)
    output=path(config['output']);context['output']=output
    assets=path(config.get('assets','{repo}/assets'));context['assets']=assets
    raw_python=expand(config.get('raw_python',sys.executable));native_python=expand(config.get('native_python',raw_python))
    timeout=config.get('timeout_s',600);memory=config.get('cuda_memory_limit_mib',6000);device=config.get('device','cuda:0')
    if not isinstance(timeout,(int,float)) or not 0<timeout<=86400:raise ValueError('timeout_s must be positive and <=86400')
    if not isinstance(memory,int) or memory<=0:raise ValueError('Positive CUDA allocator limit required')
    if not re.fullmatch(r'cuda:[0-9]+|cpu',device):raise ValueError('Explicit cpu or cuda:N device required')
    plan=[];ids=set()
    def ident(value):
        if not isinstance(value,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]*',value):raise ValueError('Invalid trial id')
        if value in ids:raise ValueError('Duplicate trial id: '+value)
        ids.add(value);return value
    def add(name,kind,argv,inputs,outputs,dependencies=()):
        job=dict(id=name,kind=kind,argv=[str(x) for x in argv],cwd=str(repo),timeout_s=timeout,
                 inputs=[str(x) for x in inputs],outputs=[str(x) for x in outputs],dependencies=list(dependencies))
        plan.append(job);return job
    for trial in config.get('raw_trials',[]):
        name=ident(trial['id']);input_path=path(trial['input'])
        for tracker,folder,weight in [('scene','SceneTracker','scenetracker-odyssey-200k.pth'),('delta','DELTA','densetrack3d.pth')]:
            source=Path(assets)/folder;checkpoint=Path(assets)/'checkpoints'/weight;dest=Path(output)/name/tracker
            argv=[raw_python,str(repo/'tools/rgbd_trackers/run.py'),'--tracker',tracker,'--source',source,'--checkpoint',checkpoint,
                  '--input',input_path,'--out',dest,'--device',device,'--cuda-memory-limit-mib',memory,
                  '--height',trial.get('height',384),'--width',trial.get('width',512),'--iters',trial.get('iters',4),
                  '--threads',config.get('threads',4),'--hole-policy',trial.get('hole_policy','reject')]
            job=add(name+'-'+tracker,'raw',argv,[input_path,source,checkpoint,repo/'tools/rgbd_trackers'],[dest/'receipt.json',dest/'tracks.npz'])
            job['work_dir']=str(dest)
    native=config.get('native_trials',[])
    if native:
        runtime=Path(output)/'native-runtime';source=path(config['runtime_source']);helpers=path(config['project_root'])
        helper_files=[Path(helpers)/'landmarks'/name for name in ('flowcache.py','cams.py')]
        prep=add('prepare-native','prepare',[raw_python,str(repo/'tools/track_confidence/prepare.py'),'--source',source,
            '--out',runtime,'--project-root',helpers],[source,repo/'tools/track_confidence',repo/'tools/track_coordinate']+helper_files,[runtime])
        prep['work_dir']=str(runtime)
        policies=json.loads((HERE.parent/'track_confidence/comparison-policies.json').read_text())['variants']
        for trial in native:
            name=ident(trial['id']);args_path=Path(path(trial['args_file']));args=json.loads(args_path.read_text())
            if not isinstance(args,list) or not all(isinstance(x,str) for x in args):raise ValueError('Native args_file must be a JSON argv list')
            reserved={'--out','--tracker','--cache-in','--points-in','--save-front-cache','--record-track-confidence','--cuda-memory-limit-mib','--cache-noise-ablation','--preflight-only','--track-coordinate-config'}
            for arg in args:
                flag=arg.split('=',1)[0]
                if flag in reserved or flag.startswith('--track-depth-confidence-'):raise ValueError('Managed flag in baseline args: '+flag)
            args=[expand(x) for x in args]
            path_flags={'--asl','--leap','--weights','--cotracker','--cotracker-weights','--superpoint','--superpoint-weights',
                        '--imu-config','--rotation-imu-config','--graph-imu-config','--graph-gyro-config','--gyro-bias-ba-config','--track-gyro-config','--track-gyro-imu-csv'}
            for i,arg in enumerate(args):
                flag=arg.split('=',1)[0]
                if flag in path_flags:
                    if '=' in arg:args[i]=flag+'='+path(arg.split('=',1)[1])
                    elif i+1<len(args):args[i+1]=path(args[i+1])
            def value(flag):
                found=[x.split('=',1)[1] if '=' in x else args[i+1] if i+1<len(args) else None for i,x in enumerate(args) if x.split('=',1)[0]==flag]
                if len(found)>1:raise ValueError('Duplicate native flag: '+flag)
                return found[0] if found else None
            if (value('--mode') not in ('rgbd','rgbd_gyro') or value('--rgbd-depth-observations')!='tracked'
                    or value('--track-filter')!='common' or value('--select')!='superpoint' or value('--z-max') is None
                    or value('--seed') is None or value('--initial-depth-seed') is None or value('--asl') is None):
                raise ValueError('Native baseline needs explicit RGB-D/tracked/common/SP, z-max, ASL and both seeds')
            if not any(value(f) is not None for f in ('--max-frames','--t-max')):raise ValueError('Native handoff needs a bounded frame/time range')
            if '--deterministic-ba' not in args:args.append('--deterministic-ba')
            # Native runner uses CUDA index0; respect the operator's visibility mapping.
            if device!='cuda:0':raise ValueError('Native runtime requires cuda:0; map a physical GPU with CUDA_VISIBLE_DEVICES')
            asl=Path(value('--asl'));input_files=[args_path,runtime]+helper_files+[asl/x for x in ('intrinsics.yaml','mav0/cam0/data.csv','depth-manifest.json')]
            input_files += [Path(value(f)) for f in path_flags if f!='--asl' and value(f) is not None]
            capture=Path(output)/name/'capture';prefix=[native_python,str(runtime/'leap_stereo.py')]+args+['--cuda-memory-limit-mib',str(memory)]
            cap=add(name+'-capture','native',prefix+['--out',capture,'--tracker','cotracker3','--record-track-confidence','--save-front-cache'],
                    input_files,[capture/'traj_tum.txt',capture/'run_stats.json',capture/'query_points',capture/'track_cache'],[prep['id']])
            cap.update(work_dir=str(capture),role='capture')
            estimates={'capture':str(capture/'traj_tum.txt')};dependencies=[cap['id']]
            for policy in policies:
                label=policy['name'];dest=Path(output)/name/label
                policy_args=[x for x in policy['argv'] if x!='--record-track-confidence']
                argv=prefix+['--out',dest,'--tracker','cached','--points-in',capture/'query_points','--cache-in',capture/'track_cache','--record-track-confidence']+policy_args
                job=add(name+'-'+label,'native',argv,input_files+[capture/'query_points',capture/'track_cache'],
                        [dest/'traj_tum.txt',dest/'run_stats.json'],[cap['id']])
                job.update(work_dir=str(dest),role='cached')
                estimates[label]=str(dest/'traj_tum.txt');dependencies.append(job['id'])
            coordinate_variants=trial.get('coordinate_variants',config.get('coordinate_variants',[]))
            policy_by_name={p['name']:p for p in policies}
            for candidate in coordinate_variants:
                label=candidate['name']
                if label in estimates:raise ValueError('Duplicate coordinate variant: '+label)
                job_id=ident(name+'-'+label)
                policy_name=candidate.get('policy','soft-linear')
                if policy_name not in policy_by_name:raise ValueError('Unknown confidence policy: '+policy_name)
                if any(x.split('=',1)[0] in ('--graph-imu-config','--graph-gyro-config','--track-image-refine') for x in args):
                    raise ValueError('Coordinate variants require standard BA without old refiner/GraphVIO')
                profile=path(candidate['config'])
                profile_data=json.loads(Path(profile).read_text())
                if not isinstance(profile_data,dict):raise ValueError('Coordinate profile must be a JSON object')
                if profile_data.get('depth_huber_sigma',3.)!=float(value('--track-depth-huber-sigma') or 3.):
                    raise ValueError('Coordinate Huber sigma must match the baseline before capture')
                if profile not in prep['inputs']:
                    prep['inputs'].append(profile);prep['argv']+=['--coordinate-config',profile]
                dest=Path(output)/name/label
                policy_args=[x for x in policy_by_name[policy_name]['argv'] if x!='--record-track-confidence']
                argv=prefix+['--out',dest,'--tracker','cached','--points-in',capture/'query_points',
                    '--cache-in',capture/'track_cache','--record-track-confidence','--track-coordinate-config',profile]+policy_args
                job=add(job_id,'native',argv,input_files+[profile,capture/'query_points',capture/'track_cache'],
                        [dest/'traj_tum.txt',dest/'run_stats.json',dest/'coordinate_factor'],[cap['id']])
                job.update(work_dir=str(dest),role='coordinate')
                estimates[label]=str(dest/'traj_tum.txt');dependencies.append(job['id'])
                analysis=Path(output)/name/(label+'-analysis')
                audit=add(ident(job_id+'-temporal'),'coordinate-analysis',
                    [raw_python,repo/'tools/track_coordinate/temporal.py','--records',dest/'coordinate_factor','--out',analysis/'temporal.json'],
                    [repo/'tools/track_coordinate',dest/'coordinate_factor'],[analysis/'temporal.json'],[job['id']])
                audit['work_dir']=str(analysis)
            if trial.get('gt'):
                target=Path(output)/name/'shared-ape.json';gt=path(trial['gt'])
                argv=[raw_python,str(repo/'tools/gpu_handoff/shared_ape.py'),'--gt',gt,'--out',target,
                      '--max-diff',trial.get('max_diff',.02),'--t-offset',trial.get('t_offset',0.),'--est']+[k+'='+v for k,v in estimates.items()]
                add(name+'-shared-ape','evaluation',argv,[repo/'tools/gpu_handoff/shared_ape.py',gt]+list(estimates.values()),[target],dependencies)
            if trial.get('raw_window'):
                settings=trial['raw_window'];window=Path(output)/name/'raw-window.npz'
                count=settings.get('max_points',128)
                if type(count) is not int or count<1:raise ValueError('raw_window.max_points must be positive integer')
                argv=[raw_python,str(repo/'tools/gpu_handoff/export_window.py'),'--runtime-source',runtime,
                      '--asl',asl,'--capture',capture,'--out',window,'--max-points',count]
                if settings.get('prediction_frame') is not None:argv+=['--prediction-frame',settings['prediction_frame']]
                export=add(name+'-export','export',argv,[repo/'tools/gpu_handoff/export_window.py',capture/'run_stats.json',capture/'traj_tum.txt',capture/'query_points',capture/'track_cache']+input_files,
                           [window,window.with_suffix('.json')],[cap['id']])
                raw_config=dict(config,raw_trials=[dict(settings,id=name,input=str(window))],native_trials=[])
                for job in build_plan(raw_config,repo):job['dependencies']=[export['id']];plan.append(job)
    if not plan:raise ValueError('No trials enabled in manifest')
    return plan
