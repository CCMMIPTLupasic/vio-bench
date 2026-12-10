"""Pinned RGB-D tracker preflight/inference; CPU default, explicit CUDA opt-in."""
import argparse,hashlib,json,os,time,traceback
from pathlib import Path
import numpy as np
from adapters import PINS,qualify_source,load_model,scene_tracks,delta_tracks
from contract import validate,model_depth
from runtime_device import parse_device,DeviceRun


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tracker',choices=('scene','delta'),required=True)
    ap.add_argument('--source',required=True);ap.add_argument('--input',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--checkpoint');ap.add_argument('--preflight-only',action='store_true')
    ap.add_argument('--hole-policy',choices=('reject','nearest'),default='reject')
    ap.add_argument('--height',type=int,default=384);ap.add_argument('--width',type=int,default=512)
    ap.add_argument('--iters',type=int,default=4);ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--device',type=parse_device,default='cpu')
    ap.add_argument('--cuda-memory-limit-mib',type=int,default=None)
    a=ap.parse_args();out=Path(a.out)
    if out.exists():ap.error('Output directory must be new')
    if min(a.height,a.width)<128 or a.height%8 or a.width%8 or not 1<=a.iters<=12 or not 1<=a.threads<=8:
        ap.error('Use dimensions >=128 divisible by8, iters1..12 and threads1..8')
    if not a.preflight_only and not a.checkpoint:ap.error('--checkpoint is required for inference')
    if a.cuda_memory_limit_mib is not None and a.cuda_memory_limit_mib<=0:ap.error('CUDA memory limit must be positive')
    out.mkdir(parents=True)
    receipt=dict(schema=1,tracker=a.tracker,upstream_commit=PINS[a.tracker],device=None,requested_device=a.device,GPU_jobs=0,
        native_VIO_run=False,APE_measured=False,options=vars(a),status='started',
        adapter_sha256=sha(Path(__file__).with_name('adapters.py')),contract_sha256=sha(Path(__file__).with_name('contract.py')))
    try:
        receipt['source_sha256']=qualify_source(a.source,a.tracker)
        with np.load(a.input,allow_pickle=False) as z:data=validate(z)
        receipt.update(input_sha256=sha(a.input),frames=len(data['video']),queries=len(data['queries']),
            measured_depth_fraction=float(data['depth_valid'].mean()),visibility_head=a.tracker=='delta',
            confidence_head=a.tracker=='delta',depth_hole_policy=a.hole_policy)
        depth=model_depth(data,a.hole_policy)
        if a.preflight_only:receipt.update(status='preflight_passed',neural_inference=False)
        else:
            if a.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
            import torch
            torch.set_num_threads(a.threads);torch.manual_seed(0)
            execution=DeviceRun(torch,a.device,a.cuda_memory_limit_mib);receipt.update(execution.info)
            receipt.update(checkpoint_sha256=sha(a.checkpoint),torch_version=torch.__version__)
            model,patches=load_model(a.source,a.tracker,a.checkpoint,(a.height,a.width),out/'runtime',device=a.device)
            receipt['compatibility_patches']=patches
            execution.start()
            output=(scene_tracks(model,data,depth,(a.height,a.width),a.iters,device=a.device) if a.tracker=='scene'
                    else delta_tracks(model,data,depth,a.iters,device=a.device))
            receipt.update(execution.stop())
            np.savez_compressed(out/'tracks.npz',**output)
            receipt.update(status='inference_passed',neural_inference=True,output_sha256=sha(out/'tracks.npz'),
                geometry_valid_fraction=float(output['geometry_valid'].mean()),
                note='Raw tracker trial; geometry_valid is not visibility. Filled network inputs/derived initializations are not measured depths.')
    except Exception as error:
        receipt.update(status='failed',error=type(error).__name__+': '+str(error))
        (out/'error.txt').write_text(traceback.format_exc())
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps({k:v for k,v in receipt.items() if k not in ('source_sha256','options')},indent=2))
    return 0 if receipt['status'] in ('preflight_passed','inference_passed') else 1


if __name__=='__main__':raise SystemExit(main())
