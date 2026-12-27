from evaluate import *
def read(f):
    with open(f+'.csv')as stream:return list(csv.DictReader(stream))
rows=[]
for c,ns in [('twig',routes),('klt',['m3ed','ponds','sand'])]:
    for n in ns:
        modes=['base','reuse']
        if n in ('m3ed','ponds','sand'):modes+=['fb','pair','four','agree','center','coverage','neighbors']
        if n=='m3ed' and c=='twig':modes+=[f'shuffle{k}'for k in range(30)]
        for m in modes:
            f=f'ct/{n}-{c}-{m}'
            r=read(f)[0];p=np.load(f+'.npz')['path']
            assert r['model']==m and np.isfinite(p).all()
            if m=='base':ref=p;b=float(r['ape']);pairs=r['paired']
            np.testing.assert_array_equal(p[:,0],ref[:,0])
            assert r['paired']==pairs
            rows.append(dict(route=n,branch=c,model=m,pct=(float(r['ape'])/b-1)*100,**{k:r[k]for k in ('poses','paired','ape','p95','along10','across10')}))
save('results',rows)
v=np.array([float(r['ape'])for r in rows if r['model'].startswith('shuffle')])
obs=next(float(r['ape'])for r in rows if r['model']=='four'and r['branch']=='twig')
print('shuffle',np.percentile(v,[0,10,50,90,100]),(v<=obs).sum(),obs)
for r in rows:
    if 'shuffle' not in r['model']:print(r['route'],r['branch'],r['model'],round(float(r['ape']),4),round(r['pct'],2))
stat=[]
for n in ('m3ed','ponds','sand','Grove2','Grove3'):
    z=np.load('measurements/'+n+'-quality.npz')
    bad=z['error']>1
    for how,mask in [('both',np.isfinite(z['agree'])),('one',np.isfinite(z['four'])&~np.isfinite(z['agree'])),('none',~np.isfinite(z['four']))]:
        stat.append(dict(route=n,neighbors=how,n=mask.sum(),bad=bad[mask].sum(),risk=bad[mask].mean()))
        print(n,how,mask.sum(),round(bad[mask].mean(),4))
save('risk',stat)
