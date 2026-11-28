"""Generate opt-in causal observer hook; preserve the visual residual model."""
import hashlib
import json
import os
import sys
from pathlib import Path


def make(source,out,case_path):
    source=Path(source);s=source.read_text()
    fast = os.environ.get('VIO_ONLINE_FAST_DEPTH', 'auto')
    autotune = os.environ.get('VIO_ONLINE_CUDNN_AUTOTUNE', '1')
    if fast not in ('0', '1', 'auto') or autotune not in ('0', '1'):
        raise ValueError('Invalid online runtime option')
    chunk = int(os.environ.get('VIO_ONLINE_FNET_CHUNK', '0'))
    layout = os.environ.get('VIO_ONLINE_FNET_CHANNELS_LAST', '0')
    warmup = int(os.environ.get('VIO_ONLINE_VRAM_WARMUP_FRAMES', '0'))
    if chunk < 0 or warmup < 0 or layout not in ('0', '1'):
        raise ValueError('Invalid encoder or VRAM profiling option')
    if chunk or layout == '1':
        anchor = '    network_core = getattr(slam.network, "model", slam.network)'
        if s.count(anchor) != 1:
            raise ValueError('Unrecognized tracker construction in base source')
        s = s.replace(anchor, anchor + "\n    if a.tracker != 'cotracker3':"
                      "\n        raise ValueError('Encoder options require CoTracker3')"
                      "\n    from vram_runtime import configure_encoder"
                      f"\n    configure_encoder(network_core, {chunk}, {layout == '1'})")
    resolution = os.environ.get('VIO_ONLINE_CT3_RESOLUTION', 'native')
    if resolution != 'native':
        from vram_runtime import RESOLUTIONS
        if resolution not in RESOLUTIONS:
            raise ValueError('Unsupported VIO_ONLINE_CT3_RESOLUTION: ' + resolution)
        identity = '        frontend_identity = install_tracker(LV, a, torch)'
        core = '    network_core = getattr(slam.network, "model", slam.network)'
        if s.count(identity) != 1 or s.count(core) != 1:
            raise ValueError('Unrecognized CoTracker or track-cache setup in base source')
        s = s.replace(identity, identity + f"\n        frontend_identity['ct3_resolution_wh'] = {resolution!r}")
        s = s.replace(core, core + "\n    if a.tracker == 'cotracker3':"
                      "\n        from vram_runtime import configure_resolution"
                      f"\n        configure_resolution(slam.network, {resolution!r})"
                      "\n    elif a.tracker != 'cached':"
                      "\n        raise ValueError('CT3 resolution requires live or cached CoTracker3')")
    geometry = os.environ.get('VIO_ONLINE_DEPTH_GEOMETRY', 'auto')
    if geometry not in ('auto', 'raw'):
        raise ValueError('VIO_ONLINE_DEPTH_GEOMETRY must be auto or raw')
    if geometry == 'auto':
        anchor = '        from rgbd_inputs import RGBDSequence, selected_rows'
        if s.count(anchor) != 1:
            raise ValueError('Unrecognized registered-depth loader in base source')
        s = s.replace(anchor, '        from rgbd_inputs import selected_rows\n'
                      '        from online_depth import OnlineDepthSequence as RGBDSequence')
    supports_fast = all(x in s for x in ('--final-track-depth-snapshot', '--reuse-track-depth-observations'))
    if fast == '1' and not supports_fast:
        raise ValueError('Apply the tracked-depth runtime patch to the base source first')
    fast_depth = supports_fast and fast != '0'
    if fast_depth:
        parse = '    a = ap.parse_args()'
        assert s.count(parse) == 1
        s = s.replace(parse, parse + "\n    if a.rgbd_depth_observations == 'tracked':"
                      "\n        a.final_track_depth_snapshot = True"
                      "\n        a.reuse_track_depth_observations = True")
    tune = 'torch.backends.cudnn.benchmark = True'
    assert s.count(tune) == 1
    s = s.replace(tune, 'torch.backends.cudnn.benchmark = ' + str(autotune == '1'))
    pre='        rgbd_preflight = rgbd.validate_all(rgbd_rows)'
    assert s.count(pre)==1
    s=s.replace(pre,'        rgbd_preflight = dict(validation="lazy per-current-frame integrity checks, no future images/depth opened", frames=len(rgbd_rows))')
    first='    nxt = pool.submit(load, 0)\n'
    prefetch='        L, invd, prior_gate = nxt.result()\n        if k + 1 < processing_count:\n            nxt = pool.submit(load, k + 1)\n'
    assert s.count(first)==s.count(prefetch)==1
    init=f'''    from observer import Observer
    online = Observer(json.load(open({str(case_path)!r})), float(t[0]), Path(a.out)/"online")
'''
    # Path is imported explicitly; no dependency on the source module's imports.
    init='    from pathlib import Path\n'+init
    s=s.replace(first,init)
    s=s.replace(prefetch,'        frame_clock = time.perf_counter()\n        L, invd, prior_gate = load(k)\n')
    call='        slam(float(t[k]), img, torch.as_tensor([fx, fy, cx, cy], dtype=torch.float, device="cuda"))\n'
    assert s.count(call)==1
    s=s.replace(call,call+'''        torch.cuda.synchronize()
        pair = SE3(slam.poses_[slam.n-1:slam.n]).inv().matrix().detach().cpu().numpy()
        online.observe(k,float(t[k]),pair,time.perf_counter()-frame_clock)
''')
    anchor='    tm = dict(net=0.0, ba=0.0)\n'
    assert s.count(anchor)==1
    s=s.replace(anchor,anchor+'    memory_events = []\n    memory_best = [torch.cuda.max_memory_allocated()]\n')
    anchor='            out = fn(*args, **kw)\n            torch.cuda.synchronize(); tm[key] += time.perf_counter() - t0\n'
    assert s.count(anchor)==1
    s=s.replace(anchor,'''            memory_entry = torch.cuda.memory_allocated()
            out = fn(*args, **kw)
            torch.cuda.synchronize(); tm[key] += time.perf_counter() - t0
            memory_peak = torch.cuda.max_memory_allocated()
            if memory_peak > memory_best[0]:
                memory_best[0] = memory_peak
                shapes = [list(x.shape) for x in list(args)+list(kw.values()) if isinstance(x, torch.Tensor)]
                memory_events.append(dict(stage=key,global_peak_mib=memory_peak/2**20,
                    allocated_at_entry_mib=memory_entry/2**20,allocated_at_return_mib=torch.cuda.memory_allocated()/2**20,input_shapes=shapes))
''')
    s=s.replace('    pool.shutdown()\n','''    pool.shutdown()
    online.close()
    json.dump(dict(events=memory_events,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,cudnn_benchmark=torch.backends.cudnn.benchmark),
              open(f"{a.out}/stage_memory.json","w"),indent=2)
''')
    if warmup:
        anchor = '    for k in range(processing_count):'
        if s.count(anchor) != 1:
            raise ValueError('Unrecognized frame loop in base source')
        s = s.replace(anchor, f"""    from vram_runtime import PhasePeaks
    phases = PhasePeaks(torch.cuda)
    if processing_count <= {warmup}:
        raise ValueError('Need at least one frame after VRAM warmup')
{anchor}
        if k == {warmup}:
            torch.cuda.synchronize()
            phases.start_warm()""")
        # The allocator reset splits the two phases. Preserve whole-run maxima
        # for existing consumers of both stage_memory.json and run_stats.json.
        s = s.replace('peak_allocated_mib=torch.cuda.max_memory_allocated()',
                      'phases=phases.report(),peak_allocated_mib=phases.max_allocated()')
        s = s.replace('peak_reserved_mib=torch.cuda.max_memory_reserved()',
                      'peak_reserved_mib=phases.max_reserved()')
        s = s.replace('max_mem_gb=torch.cuda.max_memory_allocated()', 'max_mem_gb=phases.max_allocated()')
    # The original final trajectory is retained only as a clearly separate diagnostic.
    s=s.replace('f"{a.out}/traj_tum.txt"','f"{a.out}/final_revised_diagnostic_only.txt"')
    out=Path(out);out.write_text(s)
    return dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),generated_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        ct3_resolution_wh=resolution, fnet_chunk=chunk, fnet_channels_last=layout=='1', vram_warmup_frames=warmup,
        depth_geometry=geometry, fast_tracked_depth=fast_depth, cudnn_autotune=autotune=='1',
        changes=['lazy current-frame depth validation','synchronous current-frame loading, no prefetch','append-only as-emitted visual+gyro outputs','final revised trajectory diagnostic only'],estimator_residuals_unchanged=True)


if __name__=='__main__':print(json.dumps(make(*sys.argv[1:]),indent=2))
