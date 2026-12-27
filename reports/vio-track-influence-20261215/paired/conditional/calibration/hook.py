from pathlib import Path
import ast,sys,os,json,inspect,re
import numpy as np
from bias_joint import JointOffset

def patched(factory):
    # Recompile an isolated copy of the active solver, preserving its own timestamp mapping.
    code=ast.unparse(ast.parse(inspect.getsource(factory)))
    code=code.replace("r, Ji, Jj, Jz, weights = revision.rows","(r, Ji, Jj, Jz, weights) = revision.rows")
    def edit(x,y):
        nonlocal code
        if code.count(x)!=1:raise RuntimeError('Unexpected native BA code at '+x)
        code=code.replace(x,y)
    edit('            (r, Ji, Jj, Jz, weights) = revision.rows','            bias = revision.offset\n            bias.begin()\n            (r, Ji, Jj, Jz, weights) = revision.rows')
    edit('revision.birth(kx, d, slam.dprior_[kx], dw)','revision.birth(kx, d, slam.dprior_[kx] + bias.b/bias.fb, dw)')
    edit('target_prior if scale_active else slam.dprior_[kx]','target_prior if scale_active else revision.birth_prior')
    edit('                revision.bind_objective(','''                S,y=bias.reduce(S,y,E,Q,w,r,Ji,Jj,Jz,weights,ii,jj,kk,n,dw,d)
                revision.bind_objective(''')
    edit('alpha * w - block_matmul','bias.accept(dX,alpha,w) - block_matmul')
    g=dict(factory.__globals__)
    exec(compile(code,'<disparity BA>','exec'),g)
    return g['make_ba']

def install(mode):
    from tools.native_joint import sparse_frontend,run_online
    from tools.native_joint.stereo_input import StereoReader
    folder=Path(os.environ['ONLINE_TMP'])
    cfg=json.loads((Path(__file__).parent/'modes.json').read_text())[mode]
    fb=cfg.get('fb',63.45581447888104)
    joint=cfg['kind']=='joint'
    from stages import packet_bias,shift_pair
    if cfg.get('pattern'):
        from stress import install as distort
        distort(cfg['pattern'])
    state=[]
    if cfg.get('packets'):
        packet_bias(lambda:state[0].b if state else 0.,fb)
    if 'packet_static' in cfg:packet_bias(lambda:cfg['packet_static'],fb)
    if cfg.get('dx') or cfg.get('dy'):shift_pair(cfg.get('dx',0.),cfg.get('dy',0.))
    if joint:
        instrument=run_online.instrument
        def extend(body,late=False):
            body=instrument(body,late=late)
            if late:
                import revision_ba
                revision_ba.make_ba=patched(revision_ba.make_ba)
            else:
                token='LV.BA = timed(make_ba(ba_mod, slam), "ba")'
                assert body.count(token)==1
                body=body.replace(token,'import hook as calib_hook\n    LV.BA = timed(calib_hook.patched(make_ba)(ba_mod, slam), "ba")')
            return body
        run_online.instrument=extend
    original=sparse_frontend.install
    log=(folder/'offset.txt').open('w',buffering=1)
    def setup(slam):
        original(slam)
        model=slam.joint_revision_model
        if joint:model.offset=JointOffset(model,fb,log,precision=cfg['prec'])
        if joint:state.append(model.offset)
        print('INSTALLED',mode,flush=True)
    sparse_frontend.install=setup
    if cfg['kind']=='feedback':
        from feedback import install as feed
        feed(cfg,fb,log)
    if cfg['kind']=='rgbd':
        from rgbd_hook import install as rgbd
        rgbd(cfg,log)
    if cfg['kind']=='external':
        from external_bias import install as teso
        teso(fb,log)
    if cfg['kind']=='field':
        from field import install as field_setup
        field_setup(cfg,fb,log)
    if cfg['kind']=='metric':
        from metric_hook import calibrate
        calibrate(cfg,fb,log)
    if cfg['kind']=='tracks':
        from controller import attach
        attach(cfg,fb,log)
    load=StereoReader.load
    def stereo(self,stamp,name,left=None):
        rho,p=load(self,stamp,name,left)
        assert np.isclose(self.fb,fb) and not self.provider.identity.get('depth_geometry')
        offset=cfg.get('inject',0.)+cfg.get('static',0.)
        if 'scale' in cfg:rho=rho/np.float32(cfg['scale'])
        if offset:
            rho=np.where(p>0,rho+np.float32(offset/fb),0.).astype(np.float32)
        if cfg["kind"]=="static":log.write(f"{stamp} {cfg.get('static',0.)} 0 0 0\n")
        return rho,p
    StereoReader.load=stereo
