"""Adapt a prepared 4/0 native entry to in-memory, serialized RGB-D input."""
import ast


def with_short_scale(source):
    """Add the same pair constraints to the Schur system and acceptance cost."""
    anchor = "slam.gyro_bias_ba.visual_energy = revision.energy"
    if source.count(anchor) != 1:
        raise ValueError("Missing or ambiguous native BA objective")
    prefix = source[:source.index(anchor)].rsplit("\n", 1)[-1]
    result = source.replace(anchor, anchor + "\n" + prefix + "S, y = revision.short_system(S, y)")
    ast.parse(result)
    return result


def instrument(source, late=False, *, early_stereo=False, short_scale=False):
    """Fail closed on unknown entry points. Never read or edit an upstream file."""
    def edit(old, new):
        nonlocal source
        if source.count(old) != 1:
            raise ValueError("Unknown native runtime at " + old)
        source = source.replace(old, new)

    if short_scale and not late:
        source = with_short_scale(source)
    if short_scale or early_stereo is not False:
        edit("from revision_model import RevisionModel",
             "from tools.native_joint.revision_model import RevisionModel")
    if early_stereo is not False:
        if early_stereo is not True and early_stereo not in (0.25, 0.5):
            raise ValueError("Expected early stereo precision 0.25 or 0.5")
        value = "True" if early_stereo is True else repr(float(early_stereo))
        edit("RevisionModel(slam,measurement_config,depth_geometry=geometry,",
             f"RevisionModel(slam,measurement_config,depth_geometry=geometry,early_stereo={value},")

    if not late:
        edit("rgbd_preflight = rgbd.validate_all(rgbd_rows)",
             'rgbd_preflight = dict(validation="integrity checks at frame arrival", '
             'frames=len(rgbd_rows))')
        edit("    nxt = pool.submit(load, 0)", "")
        edit("        L, invd, prior_gate = nxt.result()",
             "        L, invd, prior_gate = load(k)")
        edit("        if k + 1 < processing_count:\n            nxt = pool.submit(load, k + 1)", "")
    edit("component.forward = timed(component.forward, key)", "pass")
    edit("    n_fp8 = 0", """    from tools.native_joint.online_runtime import Session
    session = Session(slam, a, (fx, fy, cx, cy), **json.loads(os.environ["VIO_ONLINE"]))
    session.set_source(rgbd)
    n_fp8 = 0""")
    loop = "    for k in range(processing_count):"
    edit(loop, "    session.start(t[:processing_count], load, pool)\n"+loop)
    edit("        L, invd, prior_gate = load(k)", "        L, invd, prior_gate = session.frame(k)")
    edit("invd, precision = rgbd.load(int(rows[k][0]), rows[k][1])",
         "invd, precision = session.depth(rgbd, int(rows[k][0]), rows[k][1], L)")
    edit("return rgbd.load(int(stamp), name)", "return session.depth(rgbd, int(stamp), name)")
    call = ('        slam(float(t[k]), img, torch.as_tensor([fx, fy, cx, cy], '
            'dtype=torch.float, device="cuda"))')
    edit(call, "        session.prepare(k, (L, invd, prior_gate))\n"+call+"\n        session.end(k, slam, L, invd, prior_gate, T_rect_imu, SE3, "
                    "k+1 == processing_count)")
    anchor = "    base_init_motion = slam.init_motion"
    edit(anchor, """    from tools.native_joint.sparse_frontend import install as install_sparse
    install_sparse(slam)
""" + anchor)
    ast.parse(source)
    return source
