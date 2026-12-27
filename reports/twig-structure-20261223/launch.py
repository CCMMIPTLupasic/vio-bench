from batch import *
series=splits+['fresh','fresh2']
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2)as pool:
        list(pool.map(launch,[(s,t) for t in sys.argv[1:] for s in series]))
