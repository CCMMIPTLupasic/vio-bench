from combined import *
import traceback
def stage(n):
    if n in ('long','penno'):
        cams[n]=(float(np.load(Path('frames')/n/'imu.npz')['fb']),1.5)
    build(n)
    process(n)
    if n not in ('long','penno'):
        save('compare-'+n+'.csv',evaluate(n))
        evaluate_fit(n)
        trial(n)
if __name__=='__main__':
    todo=['sand','ponds','city','long','penno']
    deadline=time.time()+9*3600
    while todo and time.time()<deadline:
        for n in todo.copy():
            path=Path('frames')/n/('metadata.json' if n in ('long','penno') else 'hashes.json')
            if not path.exists():continue
            print('start',n,time.ctime(),flush=True)
            try:stage(n)
            except Exception:traceback.print_exc()
            todo.remove(n)
            print('finished',n,time.ctime(),flush=True)
        if todo:time.sleep(30)
