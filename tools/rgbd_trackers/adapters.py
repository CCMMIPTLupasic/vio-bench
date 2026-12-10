"""Explicit-device adapters for two pinned pretrained RGB-D point trackers."""
import hashlib,importlib.util,shutil,subprocess,sys,types
from pathlib import Path
import numpy as np
from contract import pack_tracks

PINS={'scene':'826a1decc38eeeb417cae48c090fc3c7652d7a43','delta':'3367cda1c74d19e73296165f9826b213211678dd'}


def cpu_eval(model):
    return model_eval(model,'cpu')


def model_eval(model,device):
    # DELTA overrides train() without returning self, so eval() returns None.
    model.to(device);model.eval()
    return model


def tensors(data,depth,device='cpu'):
    import torch
    return (torch.from_numpy(data['video']).permute(0,3,1,2)[None].to(device=device,dtype=torch.float32),
            torch.from_numpy(depth)[None,:,None].to(device=device,dtype=torch.float32),
            torch.from_numpy(data['queries'])[None].to(device=device,dtype=torch.float32))


def scene_tracks(model,data,depth,size,iters,device='cpu'):
    import torch
    import torch.nn.functional as F
    video,depth,queries=tensors(data,depth,device);_,T,_,H,W=video.shape;h,w=size
    queries=queries.clone();queries[:,:,1]*=w/W;queries[:,:,2]*=h/H
    queries=torch.cat([queries,torch.from_numpy(data['query_depth_z_m'])[None,:,None].to(device=device,dtype=torch.float32)],dim=-1)
    video=F.interpolate(video.flatten(0,1),size,mode='bilinear',align_corners=False)[None]
    depth=F.interpolate(depth.flatten(0,1),size,mode='nearest')[None]
    # Upstream's first window runs only for T>S//2; repeat the tail internally.
    if T<16:
        video=torch.cat([video,video[:,-1:].repeat(1,16-T,1,1,1)],dim=1)
        depth=torch.cat([depth,depth[:,-1:].repeat(1,16-T,1,1,1)],dim=1)
    with torch.inference_mode():uv,z,_,_=model(video,depth,queries,iters=iters,is_train=False)
    uv=uv[0,:T].cpu().numpy().copy();uv[...,0]*=W/w;uv[...,1]*=H/h
    return pack_tracks(data,uv,z[0,:T,:,0].cpu().numpy())


def delta_tracks(predictor,data,depth,iters,device='cpu'):
    import torch
    video,depth,queries=tensors(data,depth,device);predictor.n_iters=iters
    with torch.inference_mode():
        out=predictor(video,depth,queries=queries,backward_tracking=False,
                      predefined_intrs=torch.from_numpy(data['intrinsics'][0]).to(device=device,dtype=torch.float32))
    return pack_tracks(data,out['trajs_uv'][0].cpu().numpy(),out['trajs_depth'][0,:,:,0].cpu().numpy(),
                       out['vis'][0].cpu().numpy(),out['conf'][0].cpu().numpy())


def qualify_source(source,tracker):
    source=Path(source).resolve()
    head=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    if head!=PINS[tracker]:raise ValueError('Unqualified upstream revision: '+head)
    subtree='model' if tracker=='scene' else 'densetrack3d/models'
    changed=subprocess.check_output(['git','-C',str(source),'diff','--name-only','HEAD','--',subtree],text=True).strip()
    if changed:raise ValueError('Upstream model source has local changes: '+changed)
    files=list((source/subtree).rglob('*.py'))
    if not files:raise ValueError('Missing upstream model sources')
    return {str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def prepare_delta_runtime(source,runtime):
    source=Path(source);runtime=Path(runtime)
    runtime.mkdir();target=runtime/'densetrack3d';target.mkdir()
    (target/'__init__.py').write_text('"""Isolated pinned DELTA runtime."""\n')
    shutil.copytree(source/'densetrack3d/models',target/'models',ignore=shutil.ignore_patterns('__pycache__'))
    for path in target.rglob('*.py'):
        text=path.read_text()
        if 'from __future__ import annotations' not in text:path.write_text('from __future__ import annotations\n'+text)


def load_model(source,tracker,checkpoint,size,runtime,device='cpu'):
    """Weights-only CPU deserialization, then explicit device placement."""
    import torch
    source=Path(source);runtime=Path(runtime);patches=[]
    if tracker=='scene':
        package='vio_bench_scenetracker_cpu';pkg=types.ModuleType(package);pkg.__path__=[str(source/'model')]
        sys.modules[package]=pkg
        path=source/'model/model_scenetracker.py';text=path.read_text()
        old="""            if rgbs_seq.device == torch.device('cpu'):
                rgbs_seq = rgbs_seq.cuda()
                deps_seq = deps_seq.cuda()"""
        if text.count(old)!=1:raise ValueError('Unsupported SceneTracker CPU source contract')
        text=text.replace(old,'            # CPU trial: retain the input tensor device.')
        runtime.mkdir();(runtime/path.name).write_text(text)
        name=package+'.model_scenetracker';module=types.ModuleType(name);module.__file__=str(path);module.__package__=package
        sys.modules[name]=module;exec(compile(text,str(path),'exec'),module.__dict__)
        model=module.SceneTracker();patches=['remove forced CUDA transfer; honor selected device']
    else:
        # Upstream Python >=3.10 annotations need postponement on our Python3.9.
        prepare_delta_runtime(source,runtime)
        if any(name=='densetrack3d' or name.startswith('densetrack3d.') for name in sys.modules):
            raise ValueError('Run DELTA in a fresh process; an unqualified package is already imported')
        sys.path.insert(0,str(runtime))
        from densetrack3d.models.densetrack3d.densetrack3d import DenseTrack3D
        from densetrack3d.models.predictor.predictor import Predictor3D
        for cls in (DenseTrack3D,Predictor3D):
            origin=Path(sys.modules[cls.__module__].__file__).resolve()
            if runtime.resolve() not in origin.parents:raise ValueError('DELTA imported outside the qualified runtime')
        model=DenseTrack3D(stride=4,window_len=16,add_space_attn=True,num_virtual_tracks=64,
                          model_resolution=size,upsample_factor=4)
        patches=['postpone Python annotations; numerical model unchanged']
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if tracker=='scene':state={k.removeprefix('module.'):v for k,v in state.items()}
    elif 'model' in state:state=state['model']
    model.load_state_dict(state,strict=True)
    model=model_eval(model,device)
    return (model if tracker=='scene' else model_eval(Predictor3D(model),device)),patches
