from pathlib import Path
src=Path(__file__).absolute().parent
repo=src.parents[4]/'vio-track-influence'/'tools'/'track_influence'
(repo/'geometry_gate.py').write_text((src/'info.py').read_text())
(repo/'test_geometry_gate.py').write_text((src/'test_info.py').read_text().replace('from info import','from .geometry_gate import'))
p=repo/'shared_hook.py'
s=p.read_text().replace('"geometry", "mass")','"geometry", "mass", "sparse")').replace('geometry and mass adapt','geometry, sparse and mass adapt')
p.write_text(s)
p=Path('audit.py')
s=p.read_text().replace("    if mode in ('geometry','mass'):","    if mode in ('geometry','mass','sparse'):").replace("ratio if mode=='geometry' else mass","mass if mode=='mass' else ratio").replace("    if mode=='geometry':assert","    if mode!='mass':assert")
s=s.replace("    return dict(steps=len(a),protected=float(np.mean(a>0))","    skipped=~np.isfinite(mass) if mode=='sparse' else np.zeros(len(a),bool)\n    return dict(steps=len(a),checked=float(np.mean(~skipped)),protected=float(np.mean((a>0)&(~skipped)))").replace("degenerate=int(sum(~ok))","degenerate=int(sum((~ok)&(~skipped)))").replace("float(np.nanpercentile(ratio,5))","float(np.nanpercentile(ratio,5)) if ok.any() else ''").replace("float(np.nanmedian(ratio))","float(np.nanmedian(ratio)) if ok.any() else ''")
s=s.replace("round(diag[-1][k],4)","round(diag[-1][k],4) if diag[-1][k]!='' else ''")
s=s.replace("('shared','gate85','geometry','mass')","('shared','gate85','geometry','mass','sparse')").replace("('shared','gate85','mass','geometry')","('shared','gate85','mass','geometry','sparse')").replace("for m in ['geometry','mass']:","for m in ['geometry','mass','sparse']:").replace("for k in ['shared','gate85','mass']:","for k in ['shared','gate85','mass','geometry']:")
p.write_text(s)
