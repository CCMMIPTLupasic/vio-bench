from evaluate import *
if __name__=='__main__':
    items=[(n,m,c)for m in ('center','coverage','neighbors') for c in ('twig','klt')
           for n in (('m3ed',) if c=='twig' else ('m3ed','ponds','sand'))]
    with ProcessPoolExecutor(2) as pool:list(pool.map(task,items))
