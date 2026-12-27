from check_innovation import *
def refine(n):return test(n,['cross','strength','opposite','switch','jump'],'refine')
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(list(pool.map(refine,cams)),[])
    save('refine.csv',out)
