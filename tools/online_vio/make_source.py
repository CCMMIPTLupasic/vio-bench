"""Generate opt-in causal observer hook; preserve the visual residual model."""
import ast
import hashlib
import json
import os
import sys
from pathlib import Path


def write_depth_module(source, module, gate):
    original = source.with_name('temporal_depth.py')
    depth = original.read_text()
    anchor = '        accepted=available&active&unique&(src!=dst)&cpu(projectable)'
    if depth.count(anchor) != 1:
        raise ValueError('Unrecognized tracked-depth acceptance mask in ' + str(original))
    depth = depth.replace(anchor, anchor + '\n' + gate)
    compile(depth, str(module), 'exec')
    module.write_text(depth)
    return hashlib.sha256(depth.encode()).hexdigest()


def drop_missing_birth(runner, source, out):
    original_import = '        from temporal_depth import TrackedDepth'
    if runner.count(original_import) != 1:
        raise ValueError('Unrecognized tracked-depth import in runner')
    gate = """        with_birth = cpu(birth_weights) > 0 if birth_weights is not None else False
        eligible = accepted & with_birth
        skipped = int(accepted.sum() - eligible.sum())
        self.summary['missing_birth_rows_dropped'] = self.summary.get('missing_birth_rows_dropped', 0) + skipped
        accepted = eligible"""
    module = out.with_name('temporal_depth_birth_only.py')
    digest = write_depth_module(source, module, gate)
    return runner.replace(original_import, '        from temporal_depth_birth_only import TrackedDepth'), digest


def gate_visual_ba(source):
    """Insert the common gate before visual weighting in the one BA closure."""
    tree = ast.parse(source)
    candidates = [node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == 'BA']
    if len(candidates) != 1:
        raise ValueError('Expected exactly one recognizable BA function')
    function = candidates[0]
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    factory = parents[function]
    if (not isinstance(factory, ast.FunctionDef) or factory.name != 'make_ba'
            or 'slam' not in {arg.arg for arg in factory.args.args}):
        raise ValueError('Expected BA inside make_ba with a slam closure')
    if any(isinstance(node, ast.Attribute) and node.attr == 'filter_visual_weights'
           for node in ast.walk(function)):
        raise ValueError('BA visual gate is already present')
    required = {'poses', 'patches', 'intrinsics', 'targets', 'weights', 'ii', 'jj', 'kk'}
    if not required.issubset({arg.arg for arg in function.args.args}):
        raise ValueError('Unrecognized BA argument contract')
    body = function.body
    if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if not body:
        raise ValueError('Empty BA function')
    insertion = body[0].lineno - 1
    # Preserve the original tensor retained for the production BA auditor.
    for index, statement in enumerate(body):
        if (isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
                and statement.targets[0].id == 'input_weights'
                and isinstance(statement.value, ast.Name)
                and statement.value.id == 'weights'):
            if any(isinstance(n, ast.Name) and n.id == 'weights'
                   for earlier in body[:index] for n in ast.walk(earlier)):
                raise ValueError('BA uses weights before its raw-input audit copy')
            insertion = statement.end_lineno
            break
    indent = ' ' * (function.col_offset + 4)
    hook = (indent + 'weights = slam.tracked_depth.native_lk.filter_visual_weights(\n'
            + indent + '    weights, ii, jj, kk, targets)\n')
    lines = source.splitlines(keepends=True)
    lines.insert(insertion, hook)
    result = ''.join(lines)
    compile(result, '<joint-native-lk>', 'exec')
    return result


def enable_native_lk(runner, source, out, filename, policy, *, gate_visual=False):
    if policy not in ('all', 'missing-birth'):
        raise ValueError('Unknown native LK depth policy')
    gate = '        accepted = self.native_lk.filter_rows(src, dst, point, xy, accepted)'
    if policy == 'missing-birth':
        gate = """        with_birth = cpu(birth_weights) > 0 if birth_weights is not None else np.zeros_like(accepted)
        accepted = (accepted & with_birth) | self.native_lk.filter_rows(src, dst, point, xy, accepted & ~with_birth)"""
    if gate_visual:
        runner = gate_visual_ba(runner)
    depth_hash = write_depth_module(source, out.with_name('temporal_depth_native_lk.py'), gate)
    hooks = {
        '        from temporal_depth import TrackedDepth':
            '        from temporal_depth_native_lk import TrackedDepth',
        '    from observer import Observer': f"""    from native_lk import attach
    from online_depth import M3ED
    if (a.select != 'superpoint' or a.tracker != 'cotracker3' or rgbd is None
            or rgbd.identity['manifest_sha256'] != M3ED or a.rgbd_depth_observations != 'tracked'):
        raise ValueError('Native LK requires the M3ED tracked-depth SP/CT3 case')
    native_lk = attach(slam, {filename!r}, [int(r[0]) for r in rows], I, gate_visual={gate_visual!r})
    from observer import Observer""",
        '        L, invd, prior_gate = load(k)':
            '        L, invd, prior_gate = load(k)\n        native_lk.advance(k, L)',
        '    pool.shutdown()': '    native_lk.close()\n    pool.shutdown()',
    }
    for old, new in hooks.items():
        if runner.count(old) != 1:
            raise ValueError('Unrecognized native LK runner hook: ' + old)
        runner = runner.replace(old, new)
    return runner, dict(h5=filename, policy=policy, gate_visual=gate_visual, max_disagreement_px=1.,
                        depth_module_sha256=depth_hash)


def make(source,out,case_path):
    native_h5 = os.environ.get('VIO_ONLINE_NATIVE_LK_H5')
    gate_visual = os.environ.get('VIO_ONLINE_LK_GATE_VISUAL', '0')
    if gate_visual not in ('0', '1') or (gate_visual == '1' and not native_h5):
        raise ValueError('VIO_ONLINE_LK_GATE_VISUAL requires 0 or 1 and native LK HDF5 input')
    gate_visual = gate_visual == '1'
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
    out=Path(out)
    drop = os.environ.get('VIO_ONLINE_DROP_MISSING_BIRTH', '0')
    if drop not in ('0', '1') or (drop == '1' and native_h5):
        raise ValueError('Drop-missing-birth requires 0 or 1 and is independent of native LK')
    drop = drop == '1'
    lk_config = None
    drop_hash = None
    if drop:
        s, drop_hash = drop_missing_birth(s, source, out)
    if native_h5:
        s, lk_config = enable_native_lk(s, source, out, native_h5,
                                        os.environ.get('VIO_ONLINE_LK_POLICY', 'all'),
                                        gate_visual=gate_visual)
    out.write_text(s)
    return dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),generated_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
        ct3_resolution_wh=resolution, fnet_chunk=chunk, fnet_channels_last=layout=='1', vram_warmup_frames=warmup,
        depth_geometry=geometry, fast_tracked_depth=fast_depth, cudnn_autotune=autotune=='1',
        changes=['lazy current-frame depth validation','synchronous current-frame loading, no prefetch','append-only as-emitted visual+gyro outputs','final revised trajectory diagnostic only'],estimator_residuals_unchanged=not drop and lk_config is None,native_lk=lk_config,
        drop_missing_birth=drop, birth_only_module_sha256=drop_hash)


if __name__=='__main__':print(json.dumps(make(*sys.argv[1:]),indent=2))
