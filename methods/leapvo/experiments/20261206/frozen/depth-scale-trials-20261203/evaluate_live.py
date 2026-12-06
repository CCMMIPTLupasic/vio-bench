"""Evaluate sidecar outputs only after the live trajectory pass; oneSE3scale1."""
import json,time
from pathlib import Path
from replay_emitted import evaluate_case

def finish_gyro(p,c,out,result,full):
    summary=json.loads((out/'gyro_online/online-summary.json').read_text())
    assert summary['causal'] and summary['as_emitted'] and not summary['history_rewritten'] and not summary['accelerometer_used']
    for line in (out/'gyro_online/events.jsonl').read_text().splitlines():
        event=json.loads(line);assert event['max_imu_time_used_s']<=event['timestamp_s']+1e-9;assert event['max_camera_frame_used']==event['frame']
    result.update(gyro_execution_mode='live past-only gyro sidecar inside fresh GPU trajectory pass; no BA feedback',gyro_summary=summary,visual_branch_pure_visual=True)
    if full:
        started=time.perf_counter();view=out/'gyro_eval';view.mkdir(exist_ok=True)
        if not (view/'online').exists():(view/'online').symlink_to(out/'gyro_online',target_is_directory=True)
        metrics=evaluate_case(p,c,view)
        result['methods']['heading']=metrics['heading'];result['methods']['full_gyro']=metrics['full_gyro'];result['gyro_gated_visual']=metrics['visual'];result['gyro_evaluation_CPU_s']=time.perf_counter()-started
