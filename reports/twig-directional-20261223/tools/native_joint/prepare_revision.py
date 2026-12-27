"""Opt-in coherent tracker/depth measurement model for the native gyro runtime.

The original runtime is copied, never modified. Patches require exact source
contracts and leave its default numerical path unchanged without the CLI flag.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
from .prepare import once


def patch_runner(s):
    s = once(
        s,
        "        input_weights = weights",
        """        revision = getattr(slam, 'joint_revision_model', None)
        if revision is not None:
            if structure_only: raise ValueError('Revision model requires a shared pose/depth solve')
            ii,jj,kk,targets,weights = revision.select(ii,jj,kk,targets,weights)
        input_weights = weights""",
    )
    s = once(
        s,
        "        weights = weights * kernel_w(r, loss=loss)",
        """        if revision is None:
            weights = weights * kernel_w(r, loss=loss)""",
    )
    s = once(
        s,
        "        if tracked_depth is not None:\n            # A depth sample",
        """        if revision is not None:
            r,Ji,Jj,Jz,weights = revision.rows(poses,patches,intrinsics,r[...,0],Ji,Jj,Jz,v)
        elif tracked_depth is not None:
            # A depth sample""",
    )
    s = once(
        s,
        "            d = patches[0, kx, 2, p // 2, p // 2]",
        """            d = patches[0, kx, 2, p // 2, p // 2]
            if revision is not None:
                dw = revision.birth(kx,d,slam.dprior_[kx],dw)""",
    )
    s = once(
        s,
        "            if scale_active:\n                from soft_scale import torch_scale_step\n                dX,dZ,new_ell=",
        """            if revision is not None:
                revision.bind_objective(poses,patches,intrinsics,fixedp,E,Q,w,bounds=bounds,
                    project=lambda *a:pops.transform(*a,jacobian=False,valid=True),pose_retract=pose_retr,
                    depth_retract=disp_retr,block_matmul=block_matmul)
                slam.gyro_bias_ba.visual_energy = revision.energy
            if scale_active:
                from soft_scale import torch_scale_step
                dX,dZ,new_ell=""",
    )
    s = once(
        s,
        "                dX = torch_joint_step(slam.gyro_bias_ba,poses,retained_camera_times(slam,n+fixedp),fixedp,S,y,ep)",
        """                dX = torch_joint_step(slam.gyro_bias_ba,poses,retained_camera_times(slam,n+fixedp),fixedp,S,y,ep)
                if revision is not None:
                    backend=slam.gyro_bias_ba
                    revision.record(backend.accepted_alpha,backend.visual_cost_before,backend.visual_cost_after,gyro=True)""",
    )
    s = once(
        s,
        "                dX = block_solve(S, y, ep=ep, lm=1e-4)",
        """                dX = block_solve(S, y, ep=ep, lm=1e-4)
                if revision is not None: dX = revision.visual_step(dX)""",
    )
    s = once(
        s,
        "                dZ = Q * (w - block_matmul(E.permute(0, 2, 1, 4, 3), dX).squeeze(dim=-1))",
        """                alpha = revision.step_alpha if revision is not None else 1.
                dZ = Q * (alpha*w - block_matmul(E.permute(0, 2, 1, 4, 3), dX).squeeze(dim=-1))""",
    )
    s = once(
        s,
        "    a = ap.parse_args()",
        """    ap.add_argument('--joint-measurement-config',help='Opt-in latest-revision correlated Student-t pixel/depth model')
    a = ap.parse_args()
    if a.joint_measurement_config:
        if (not a.gyro_bias_ba_config or a.mode!='rgbd' or a.track_filter!='common'
                or a.tracker not in ('cached','cotracker3') or a.rgbd_depth_observations!='tracked'
                or a.ba_selection!='none' or a.depth_prior_policy!='baseline' or a.adaptive_scale_schedule
                or a.track_depth_confidence_min is not None or a.track_image_refine or a.dump_ba_every):
            ap.error('Revision model requires native gyro-bias RGB-D/common tracked depth; no extra selection/confidence/refinement or legacy audit')""",
    )
    s = once(
        s,
        '    LV.BA = timed(make_ba(ba_mod, slam), "ba")',
        """    slam.joint_revision_model=None
    if a.joint_measurement_config:
        from revision_model import RevisionModel
        from temporal_depth import geometry
        with open(a.joint_measurement_config) as stream: measurement_config=json.load(stream)
        slam.joint_revision_model=RevisionModel(slam,measurement_config,depth_geometry=geometry,
            out=a.out,edge_relative=a.depth_edge_relative)
    LV.BA = timed(make_ba(ba_mod, slam), "ba")""",
    )
    s = once(
        s,
        "                   gyro_bias_ba=slam.gyro_bias_ba.summary if slam.gyro_bias_ba is not None else None,",
        """                   gyro_bias_ba=slam.gyro_bias_ba.summary if slam.gyro_bias_ba is not None else None,
                   joint_measurement_model=slam.joint_revision_model.summary if slam.joint_revision_model is not None else None,""",
    )
    ast.parse(s)
    return s


def patch_gyro(s):
    s = once(
        s,
        "        def energy(alpha):",
        """        nonlinear_visual=getattr(self,'visual_energy',None)
        def visual_cost(alpha):
            if nonlinear_visual is not None: return nonlinear_visual(alpha,dx)
            delta=alpha*dx
            return float(.5*delta@S@delta-y@delta)
        def energy(alpha):""",
    )
    s = once(
        s,
        "return float(.5*delta@S@delta-y@delta+sum(f.error(v) for f in factors)",
        "return float(visual_cost(alpha)+sum(f.error(v) for f in factors)",
    )
    s = once(
        s,
        "        before=energy(0.);alpha=0.;after=before",
        """        before=energy(0.);alpha=0.;after=before
        if not np.isfinite(before): raise FloatingPointError('Nonfinite current joint nonlinear cost')""",
    )
    s = once(
        s,
        "        if estimate:self.bias=self.bias+alpha*db",
        """        self.accepted_alpha=alpha
        self.visual_cost_before=visual_cost(0.)
        self.visual_cost_after=visual_cost(alpha)
        if estimate:self.bias=self.bias+alpha*db""",
    )
    old = "energy_scope='Profiled visual quadratic + exact nativegyro + startup bias prior; not full nonlinear pixel objective'"
    new = "energy_scope=('Full nonlinear visual/depth Student-t on frozen support + exact nativegyro + startup bias prior' if nonlinear_visual is not None else 'Profiled visual quadratic + exact nativegyro + startup bias prior; not full nonlinear pixel objective')"
    s = once(s, old, new)
    ast.parse(s)
    return s


def prepare(source, out):
    source = Path(source).resolve()
    out = Path(out).absolute()
    if out.exists() or out.is_symlink() or source == out or source in out.parents:
        raise ValueError("New runtime outside source required")
    code = patch_runner((source / "leap_stereo.py").read_text())
    gyro = patch_gyro((source / "gyro_bias_ba.py").read_text())
    shutil.copytree(
        source,
        out,
        ignore=shutil.ignore_patterns("__pycache__", ".git", ".pytest_cache"),
    )
    (out / "leap_stereo.py").write_text(code)
    (out / "gyro_bias_ba.py").write_text(gyro)
    for name in [
        "revision_model.py",
        "directional_torch.py",
        "packet_motion.py",
        "motion_groups.py",
        "short_window.py",
        "paired_depth.py",
        "revisions_torch.py",
        "uncertainty.py",
        "uncertainty_torch.py",
    ]:
        shutil.copy2(Path(__file__).with_name(name), out / name)
    manifest = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.glob("*.py")
    }
    receipt = dict(
        scope="Latest unique raw tracker revisions, correlated pixel/depth Student-t and full nonlinear joint acceptance; opt-in native pose/depth/gyro-bias",
        runtime_sha256=manifest,
        source_runner_sha256=hashlib.sha256(
            (source / "leap_stereo.py").read_bytes()
        ).hexdigest(),
    )
    (out / "revision-preparation.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.source, a.out), indent=2))


if __name__ == "__main__":
    main()
