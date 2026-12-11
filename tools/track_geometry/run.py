"""CPU-only offline reliability bank and matched visual replay, without GT.

Use ``python -m tools.track_geometry.run --help``. A new output directory is
required. Original measurements are preserved, and all variants use the same
solver configuration. This is a local replay, not native CUDA integration.
"""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from tools.joint_heading.config import Config
from tools.joint_heading.packet import load_packet,save_packet
from tools.joint_heading.metric_replay import run_batch
from .policy import Policy
from .bank import save_bank,apply_bank,packet_hash
from .scoring import compute_scores


def run(packet,cfg,out,policy=Policy(),*,methods=('multiview','gyro'),replay=True):
    if cfg.visual_factor!='pixel_depth':raise ValueError('Matched pixel_depth baseline required')
    if np.any(packet.available_after_s>packet.timestamps_s[-1]+1e-9):raise ValueError('Future observations not available at replay time; export an available prefix first')
    future_seed=packet.metadata.get('seed_available_after_s',packet.timestamps_s[-1])>packet.timestamps_s[-1]+1e-9
    if future_seed and replay:raise ValueError('Full-route seed is unavailable at window end; use scores-only for explicit offline native replay or export the whole supported packet')
    out=Path(out)
    if out.exists():raise ValueError('New output directory required')
    out.mkdir(parents=True)
    protocol=dict(scope='CPU offline cross-fit reliability; not online or native CUDA VIO',
        GT_inputs=False,GPU_jobs=0,image_audit_enabled=False,methods=list(methods),
        policy=policy.as_dict(),config=cfg.as_dict(),packet_content_sha256=packet_hash(packet),
        source_sha256={str(p.relative_to(Path(__file__).parents[2])):hashlib.sha256(p.read_bytes()).hexdigest()
            for folder in (Path(__file__).parent,Path(__file__).parents[1]/'joint_heading')
            for p in folder.glob('*.py') if not p.name.startswith('test_')})
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2,allow_nan=False))
    start=perf_counter();bank=compute_scores(packet,cfg,policy,methods=methods)
    save_bank(out/'scores.npz',bank)
    (out/'diagnostics.json').write_text(json.dumps(bank['metadata'],indent=2,allow_nan=False))
    summary=dict(scoring_wall_s=perf_counter()-start,scores=bank['metadata']['summary'],fits={},skipped_variants={})
    variants=['baseline']+[name for name in ('multiview','gyro') if name in methods]
    if set(methods)=={'multiview','gyro'}:variants+=['combined']
    for variant in variants:
        if future_seed and variant!='baseline':
            summary['skipped_variants'][variant]='Weights unavailable at window end: full-route seed context';continue
        weighted=packet if variant=='baseline' else apply_bank(packet,bank,variant,cfg,at_time_s=float(packet.timestamps_s[-1]))
        save_packet(out/(variant+'.npz'),weighted.data,dict(weighted.metadata))
        if replay:summary['fits'][variant]=run_batch(weighted,cfg,out/variant,mode='visual')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    (out/'complete.json').write_text(json.dumps(dict(scoring_finished=True,replay_finished=bool(replay))))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',required=True);parser.add_argument('--config',required=True)
    parser.add_argument('--policy');parser.add_argument('--out',required=True)
    parser.add_argument('--methods',nargs='+',choices=['multiview','gyro'],default=['multiview','gyro'])
    parser.add_argument('--scores-only',action='store_true')
    args=parser.parse_args()
    policy=Policy.from_dict(json.loads(Path(args.policy).read_text())) if args.policy else Policy()
    summary=run(load_packet(args.input),Config.from_dict(json.loads(Path(args.config).read_text())),args.out,
        policy,methods=tuple(args.methods),replay=not args.scores_only)
    print(json.dumps(summary,indent=2,allow_nan=False))


if __name__=='__main__':main()
