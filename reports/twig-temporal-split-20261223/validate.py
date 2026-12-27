from batch import *
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=2)as pool:
        list(pool.map(launch,[(s,'fresh_run') for s in sys.argv[1:]]))
