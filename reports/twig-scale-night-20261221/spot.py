from rescue import *
from contrast_camera import observed_contrast
from direct import shift
dst4=Path('spot');dst4.mkdir(exist_ok=True)
def experiment(n):
    D,obs=setup(n);fb=D['fb']
    path=dst4/f'{n}-clahe.npz'
    if path.exists():
        z=np.load(path);v=np.split(z['rows'].astype(float),z['ends'][:-1])
    else:
        v=observed_contrast(n,'clean',D)
        np.savez_compressed(path,rows=np.vstack(v).astype(np.float32),ends=np.cumsum(list(map(len,v))))
    rows=[]
    for offset in (1.5,0.):
        for tag,z in [('plain',obs),('rescue20',mix(obs,v,20)[0]),('contrast',v)]:
            use=[shift(x,offset-1.5,fb) for x in z]
            init,ok=initialize(D,use)
            state={k:stream(D) for k in ('base','guard','motion4')}
            for key in ('guard','motion4'):state[key].enable_stereo_guard(fb,limit=.20)
            paths={k:[] for k in state}
            for i,x in enumerate(init):
                im=pixel(n,i)
                for k,s in state.items():
                    with ExitStack() as stack:
                        if k=='motion4':stack.enter_context(patch.object(ms,'supported',quartic))
                        paths[k].extend(s.push(x,x,im,lambda:use[(i-2)//2]))
            paths={k:np.array(p) for k,p in paths.items()}
            np.savez_compressed(dst4/f'{n}-{offset}-{tag}.npz',init=init,valid=ok,**paths)
            a=dict(gt=reference(n),lever=np.zeros(3),live=init)
            for k,p in paths.items():
                m=e.score(a,p);num,val=independent(a,p)
                assert num==m['paired'] and abs(m['ape']-val)<1.e-7
                rows.append(dict(route=n,feature=tag,offset=offset,method=k,missed=int((~ok).sum()),start=init[0,0],end=init[-1,0],**m))
            print(n,offset,tag,len(init),int((~ok).sum()),[round(float(r['ape']),3) for r in rows[-3:]],flush=True)
    save(str(dst4/f'{n}.csv'),rows)
if __name__=='__main__':
    stable_bias()
    todo=['spot_easy','spot_hard'];until=time.time()+5400
    while todo and time.time()<until:
        for n in todo.copy():
            if not (Path('frames')/n/'metadata.json').exists():continue
            if not (dst4/f'{n}.csv').exists():
                try:experiment(n)
                except Exception:traceback.print_exc()
            todo.remove(n)
        if todo:time.sleep(30)
