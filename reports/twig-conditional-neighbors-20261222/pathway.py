from compare import groups
from evaluate import joint_packet,mb,rs,patch,task,ProcessPoolExecutor,save
from rig import joint_packet as local
import csv
def run(item):
    n,c,variant=item
    engine=joint_packet if c=='twig' else local
    with patch.object(engine.JointStepper,'neighbor_path',variant,create=True):
        task((n,variant,c))
def collect():
    results=[]
    for n,c in groups:
        for m in ['base','median','solver','four']:
            r=next(csv.DictReader(open(f'ct/{n}-{c}-{m}.csv')))
            r.pop('seconds',None)
            if m=='base':ref=r.copy()
            assert r['poses']==ref['poses'] and r['paired']==ref['paired']
            r['change']=100*(float(r['ape'])/float(ref['ape'])-1)
            results.append(r)
    save('pathway',results)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as p:list(p.map(run,[(n,c,m)for n,c in groups for m in ['median','solver']]))
    collect()
