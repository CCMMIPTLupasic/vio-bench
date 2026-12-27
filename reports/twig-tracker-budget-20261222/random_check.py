from cycle import *
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p:rows=list(p.map(replay,[('m3ed','twig','rand'+str(i))for i in range(40)]))
    ref=next(r for r in csv.DictReader(open('cycle.csv')) if r['config']=='twig' and r['model']=='veto')
    assert all(int(r['removed'])==int(ref['removed'])and r['no_measurement']==0 for r in rows)
    save('random',rows)
    a=np.array([float(r['ape'])for r in rows])
    print('APE min median max',np.percentile(a,[0,50,100]),'better or equal',(a<=float(ref['ape'])).sum())
