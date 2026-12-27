"""Summaries of the alternative estimators, including false responses."""
from panels import *
def robust(name):
    data=[]
    for path in sorted(Path(name).glob('*.json')):
        rows=json.loads(path.read_text())
        if name=='spatial':
            ref=json.loads((Path('confirm')/path.name).read_text())[2]
            assert abs(ref['ape']-rows[0]['ape'])<1.e-7
        for row in rows:
            row['vs_unguarded']=100*(row['ape']/rows[0]['ape']-1)
            row['rescued']=int(rows[0]['pct']>5 and row['pct']<=5)
            row['new_loss']=int(rows[0]['pct']<=5 and row['pct']>5)
            data.append(row)
    assert len(data)==5*dict(spatial=1024,novel=1536)[name]
    save(name+'-results.csv',data)
    g=defaultdict(list)
    for row in data:
        for kind in (row['kind'],'ALL'):
            for split in (('all','validation' if row['rep']>=13 else 'early') if name=='spatial' else ('all',)):
                g[split,kind,row['method']].append(row)
    summary=[]
    for (split,kind,mode),r in sorted(g.items()):
        x=np.array([i['pct'] for i in r]);vs=np.array([i['vs_unguarded'] for i in r])
        summary.append(dict(split=split,kind=kind,method=mode,total=len(x),win5=int(sum(x< -5)),loss5=int(sum(x>5)),q50=np.median(x),q95=np.percentile(x,95),worst=x.max(),rescued=sum(i['rescued'] for i in r),new_loss=sum(i['new_loss'] for i in r),winvs=int(sum(vs< -5)),lossvs=int(sum(vs>5))))
        if split=='all' and (mode in ('none','res4','fix0.5','original','optical') or kind=='ALL'):
            print(kind,mode,len(r),sum(x< -5),sum(x>5),np.round(np.percentile(x,[50,95,100]),1))
    save(name+'-summary.csv',summary)
def folder_data(path,expected):
    rows=sum([list(csv.DictReader(f.open())) for f in sorted(Path(path).glob('*.csv'))],[])
    assert len(rows)==expected,(path,len(rows),expected)
    save(path+'-results.csv',rows)
    return rows
def raw():
    a=folder_data('fresh',9*7+4);b=folder_data('feature',9*7*2)
    d=folder_data('direct',9*64)
    routes=sorted(set(r['route'] for r in d));train=['sand','ponds','city']
    tags=sorted(set(r['tag'] for r in d))
    def select(n,typ,tag):return float(next(r['ape'] for r in d if r['route']==n and r['kind']==typ and r['tag']==tag))
    opt=min((np.mean([np.log(select(n,'clean',tag)/select(n,'clean','fixed1.5')) for n in train]),tag) for tag in tags if tag.startswith('fixed'))[1]
    print('shared constant',opt)
    for n in routes:
        print(n,*[round(select(n,'clean',tag),3) for tag in ('fixed1.5',opt,'guard','open','lag')])
    for tag in ('cautious','open','guard','lag',opt):
        rows=[float(r['pct']) for r in d if r['kind']!='clean' and r['tag']==tag]
        print(tag,sum(x<0 for x in rows),np.round(np.percentile(rows,[0,50,100]),2))
if __name__=='__main__':
    robust('spatial');robust('novel');raw()
