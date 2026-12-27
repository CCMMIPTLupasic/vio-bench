from path_test import *
from compare_diag import both
def more(n):
    v=both(n)
    return evaluate(n,v,['softpoint','shuffle','local'],refcheck=False)
def morestress(n):
    return stress(n,both(n),['softpoint','local'])
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:
        routes=['city','sand','ponds','summer','m3ed','winter','rosario']
        save('second_runs.csv',sum(pool.map(more,routes),[]))
        save('second_stress.csv',sum(pool.map(morestress,routes),[]))
