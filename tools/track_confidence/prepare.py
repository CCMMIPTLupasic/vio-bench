"""Prepare confidence-aware copies of an existing qualified runtime, no inference."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path

HERE=Path(__file__).parent


def replace(source,old,new):
    if source.count(old)!=1:raise ValueError('Unsupported source contract: '+old[:100])
    return source.replace(old,new)


def patch_frontend(s):
    s=replace(s,'    def compute_tracks(slam,video,queries):',
        '''    from confidence_depth import requested, track_cache_identity, predict_with_confidence
    capture_confidence = requested(args)

    def compute_tracks(slam,video,queries):''')
    s=replace(s,"            vis=torch.as_tensor(cache['visibility'],device=video.device,dtype=torch.float32)",
        """            vis=torch.as_tensor(cache['visibility'],device=video.device,dtype=torch.float32)
            confidence=None
            if capture_confidence:
                if 'confidence' not in cache:
                    raise ValueError('Cache has no raw CT3 confidence; binary visibility cannot replace it')
                confidence=torch.as_tensor(cache['confidence'],device=video.device,dtype=torch.float32)""")
    s=replace(s,'            if valid.any():',
        '''            confidence=torch.full_like(vis,float('nan')) if capture_confidence else None
            if valid.any():''')
    s=replace(s,'                    xy,v=slam.network(video=video.float(),queries=queries[:,valid],backward_tracking=bool(slam.cfg.slam.backward_tracking))',
        '''                    if capture_confidence:
                        xy,v,c=predict_with_confidence(slam.network,video.float(),queries[:,valid],bool(slam.cfg.slam.backward_tracking))
                    else:
                        xy,v=slam.network(video=video.float(),queries=queries[:,valid],backward_tracking=bool(slam.cfg.slam.backward_tracking))''')
    s=replace(s,'                tracks[:,:,valid]=xy.float();vis[:,:,valid]=v.float()',
        '''                tracks[:,:,valid]=xy.float();vis[:,:,valid]=v.float()
                if capture_confidence:confidence[:,:,valid]=c.float()''')
    s=replace(s,"                slam.frontend_track_output.save(fid,queries=q,tracks=tracks.detach().cpu().numpy(),visibility=vis.detach().cpu().numpy())",
        '''                arrays=dict(queries=q,tracks=tracks.detach().cpu().numpy(),visibility=vis.detach().cpu().numpy())
                if capture_confidence:arrays['confidence']=confidence.detach().cpu().numpy()
                slam.frontend_track_output.save(fid,**arrays)''')
    s=replace(s,"        if not torch.isfinite(tracks).all():raise ValueError('Nonfinite frontend tracks')",
        '''        if capture_confidence and (confidence is None or confidence.shape!=vis.shape):
            raise ValueError('Raw confidence does not match the cached track shape')
        if not torch.isfinite(tracks).all():raise ValueError('Nonfinite frontend tracks')''')
    s=replace(s,"        if refiner is not None:\n",'''        if refiner is not None and capture_confidence:
            raise ValueError('Confidence with image-refined coordinates is not qualified')
        if refiner is not None:
''')
    s=replace(s,'        return tracks,vis,{}',
        '''        if capture_confidence:
            start=slam.n-len(slam.local_window)
            source=start+queries[0,:,0].long()
            slot=torch.arange(queries.shape[1],device=video.device)%slam.M
            valid=slam.frontend_query_valid[source,slot]
            points=(source*slam.M+slot)[valid].detach().cpu().numpy()
            slam.track_confidence.record(points,np.arange(start,start+T,dtype=np.int64),
                tracks[0,:,valid].detach().cpu().numpy(),confidence[0,:,valid].detach().cpu().numpy(),prediction=fid)
        return tracks,vis,{}''')
    # Query caches retain their identity. Only track caches require the new head.
    s=replace(s,"    noise_ablation=getattr(args,'cache_noise_ablation',False)",
        """    from confidence_depth import track_cache_identity
    track_identity=track_cache_identity(identity,args)
    noise_ablation=getattr(args,'cache_noise_ablation',False)""")
    s=replace(s,"MeasurementCache(args.cache_in,identity,allow_depth_noise_change=noise_ablation)",
        "MeasurementCache(args.cache_in,track_identity,allow_depth_noise_change=noise_ablation)")
    s=replace(s,"MeasurementCache(Path(args.out)/'track_cache',identity,True)",
        "MeasurementCache(Path(args.out)/'track_cache',track_identity,True)")
    return s


def patch_depth(s):
    anchor='        accepted=available&active&unique&(src!=dst)&cpu(projectable)'
    s=replace(s,anchor,anchor+'''
        confidence_filter=getattr(self,'confidence_filter',None)
        if confidence_filter is not None:
            confidence_xy=xy
            coordinate_factor=getattr(self,'coordinate_factor',None)
            if coordinate_factor is not None:
                confidence_xy=coordinate_factor.raw_associations(point,dst,xy,frame=int(frame))
            accepted,confidence_scores=confidence_filter.filter_rows(point,dst,confidence_xy,accepted,
                cpu(birth_weights) if birth_weights is not None else None,frame=int(frame))
            self.summary['track_confidence']=confidence_filter.summary''')
    s=replace(s,"        self.latest['birth_depth_available']=birth_available",
        """        self.latest['birth_depth_available']=birth_available
        if confidence_filter is not None:self.latest['tracker_confidence']=confidence_scores""")
    anchor='        effective=torch.where(mask,prec*robust,torch.zeros_like(prec))'
    s=replace(s,anchor,anchor+'''
        if confidence_filter is not None:
            multipliers=confidence_filter.precision_multipliers(confidence_scores)
            effective=effective*torch.as_tensor(multipliers,device=pred.device,dtype=pred.dtype)''')
    return s


def patch_runner(s,project_root):
    s=replace(s,'VB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))',
        'VB = '+repr(str(project_root)))
    s=replace(s,"""        if a.tracker!='cached' or not 128<=a.cuda_memory_limit_mib<=1024:
            ap.error('Allocator cap is restricted to cached tracking and 128..1024 MiB')
        total=torch.cuda.get_device_properties(0).total_memory""",
        """        total=torch.cuda.get_device_properties(0).total_memory
        if not 128<=a.cuda_memory_limit_mib<=total//1024**2:
            ap.error('Allocator cap must be between128 MiB and physical CUDA memory')""")
    s=replace(s,'    a = ap.parse_args()',
        '''    ap.add_argument('--record-track-confidence',action='store_true',help='Expose/cache raw CoTracker3 confidence; no visual-weight change')
    ap.add_argument('--track-depth-confidence-min',type=float,default=None,help='Opt-in target-depth gate; score is not calibrated geometric precision')
    ap.add_argument('--track-depth-confidence-scope',choices=('missing-birth','all'),default='missing-birth')
    ap.add_argument('--track-depth-confidence-mode',choices=('threshold','soft'),default='threshold',help='Soft multiplies final robust depth precision by confidence**power')
    ap.add_argument('--track-depth-confidence-power',type=float,default=1.)
    ap.add_argument('--track-coordinate-config',help='Opt-in bounded image-supported coordinate block; JSON options')
    a = ap.parse_args()''')
    s=replace(s,"    if a.depth_source == 'registered':\n        # Keep the early",'''    from confidence_depth import validate_options
    validate_options(a)
    if a.track_coordinate_config:
        from coordinate_runtime import validate_options as validate_coordinate_options
        validate_coordinate_options(a)
    if a.depth_source == 'registered':
        # Keep the early''')
    s=replace(s,'        install_queries(slam, a, LV, torch, frontend_identity)',
        '''        install_queries(slam, a, LV, torch, frontend_identity)
        from confidence_depth import configure_slam
        configure_slam(slam,a)
        if a.track_coordinate_config:
            from coordinate_runtime import install as install_coordinates
            install_coordinates(slam,a,rows,H,Wd)''')
    s=replace(s,'        audit_payload = None',
        '''        coordinate_factor=getattr(slam,'coordinate_factor',None)
        if coordinate_factor is not None:
            if structure_only:
                coordinate_factor.uncorrected(int(getattr(slam,'frontend_prediction_frame',slam.counter)))
            else:
                # Coordinate block at fixed geometry, followed by existing BA.
                targets=coordinate_factor.adjust(poses,patches,intrinsics,targets,weights[...,0],ii,jj,kk,
                    projection=c,depth_multipliers=gyro_track_weights,
                    frame=int(getattr(slam,'frontend_prediction_frame',slam.counter)),
                    birth_weights=slam.dprior_w_[kk] if slam.depth_prior else None)
                r=(v[...,None]*(targets-c)).unsqueeze(dim=-1)
        audit_payload = None''')
    return s


def prepare(source,out,runner='leap_stereo.py',project_root=None,coordinate_configs=()):
    source=Path(source).resolve();out=Path(out).absolute()
    if out.exists() or out.is_symlink() or source==out or source in out.parents:
        raise ValueError('Output must be a new directory outside the source runtime')
    if Path(runner).name!=runner:raise ValueError('Runner must be a local filename')
    project_root=Path(project_root).resolve() if project_root else source.parent.parent
    coordinate_config_hashes={}
    if coordinate_configs:
        sys.path.insert(0,str(HERE.parent/'track_coordinate'))
        try:
            from coordinate_image import load_config
            for path in coordinate_configs:
                load_config(path)
                coordinate_config_hashes[str(Path(path).resolve())]=hashlib.sha256(Path(path).read_bytes()).hexdigest()
        finally:sys.path.pop(0)
    transformers={'frontends.py':patch_frontend,'temporal_depth.py':patch_depth,
                  runner:lambda s:patch_runner(s,project_root)}
    if len(transformers)!=3:raise ValueError('Runner cannot shadow a frontend/depth module')
    patched={};hashes={}
    for name,transform in transformers.items():
        original=(source/name).read_text();patched[name]=transform(original);compile(patched[name],name,'exec')
        hashes[name]=dict(source_sha256=hashlib.sha256(original.encode()).hexdigest(),prepared_sha256=hashlib.sha256(patched[name].encode()).hexdigest())
    files=list(source.glob('*.py'))
    for p in files:
        if not p.is_file() or p.stat().st_size>1_000_000:raise ValueError('Unexpected Python source: '+p.name)
    coordinate_data={}
    for name in ('coordinate_image.py','coordinate_factor.py','coordinate_runtime.py'):
        data=(HERE.parent/'track_coordinate'/name).read_bytes()
        compile(data,name,'exec');coordinate_data[name]=data
    out.mkdir(parents=True)
    # Copy source modules, never images, weights or model repos. Shared project
    # helpers retain their original root; moving this directory must not import
    # a different landmarks.flowcache merely because its ancestry changed.
    for p in files:
        shutil.copyfile(p,out/p.name)
    for name,text in patched.items():(out/name).write_text(text)
    shutil.copyfile(HERE/'confidence_depth.py',out/'confidence_depth.py')
    coordinate_hashes={}
    for name,data in coordinate_data.items():
        (out/name).write_bytes(data)
        coordinate_hashes[name]=hashlib.sha256(data).hexdigest()
    receipt=dict(schema=1,patched=hashes,confidence_module_sha256=hashlib.sha256((out/'confidence_depth.py').read_bytes()).hexdigest(),
                 source=str(source),project_helpers_root=str(project_root),default_gate='off',
                 coordinate_modules_sha256=coordinate_hashes,default_coordinate_factor='off',GPU_jobs=0)
    receipt['coordinate_config_sha256']=coordinate_config_hashes
    (out/'confidence_preparation.json').write_text(json.dumps(receipt,indent=2));return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True);parser.add_argument('--out',required=True);parser.add_argument('--runner',default='leap_stereo.py')
    parser.add_argument('--project-root',help='Original project helpers root; defaults to source/../..')
    parser.add_argument('--coordinate-config',action='append',default=[],help='Validate profile before any native GPU job')
    a=parser.parse_args();print(json.dumps(prepare(a.source,a.out,a.runner,a.project_root,a.coordinate_config),indent=2))
