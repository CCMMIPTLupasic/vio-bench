from pathlib import Path
src=Path(__file__).absolute().parent
repo=src.parents[4]/'vio-track-influence'/'tools'/'track_influence'
(repo/'geometry_gate.py').write_text((src/'info.py').read_text())
(repo/'test_geometry_gate.py').write_text((src/'test_info.py').read_text().replace('from info import','from .geometry_gate import'))
p=repo/'shared_hook.py'
s=p.read_text()
assert 'geometry_gate' not in s
s=s.replace('def graph_pair(slam, mode, folder, power, cutoff):','def graph_pair(slam, mode, folder, power, cutoff, floor):')
s=s.replace('    main.summary["ablation"] = mode','''    if mode in ("geometry", "mass"):
        from .geometry_gate import attach_geometry
        main.geometry_trace=[]
        attach_geometry(other,mode,reliability,main.geometry_trace,floor=floor,cutoff=cutoff)
    main.summary["ablation"] = mode''')
s=s.replace('*, power=1, cutoff=None):\n    """Register','*, power=1, cutoff=None, floor=None):\n    """Register')
s=s.replace('    The matched permutation controls are archived separately.','''    geometry and mass adapt between cutoff (default .85) and linear q
    using a relative floor (default .90). Other modes remain unchanged.''')
s=s.replace('    validate_weights(power, cutoff)\n    if mode ==','''    if mode in ("geometry","mass"):
        floor=.90 if floor is None else floor
        cutoff=.85 if cutoff is None else cutoff
        if not 0<floor<1:
            raise ValueError("Information floor must be between zero and one")
    elif floor is not None:
        raise ValueError("Only adaptive modes accept a floor")
    validate_weights(power, cutoff)
    if mode ==''')
s=s.replace('mode not in ("shared", "sharedpixel")','mode not in ("shared", "sharedpixel","geometry","mass")').replace('graph_pair(slam, mode, folder, power, cutoff)','graph_pair(slam, mode, folder, power, cutoff, floor)')
s=s.replace('        return result\n\n    sparse_frontend.install', '''            if mode in ("geometry", "mass"):
                model=slam.joint_revision_model
                model.summary["shared"].update(floor=floor,trace=model.geometry_trace)
        return result

    sparse_frontend.install''')
p.write_text(s)
