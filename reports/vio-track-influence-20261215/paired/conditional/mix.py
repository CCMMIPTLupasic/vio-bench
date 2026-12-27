"""Exploratory paired recombinations at equal clocks. No GPU speed inference."""
from analyze import CASES,here,measure,read_poses,write_csv,zipfile,np
from tools.track_influence.conditional import combine
from collections import defaultdict

def run():
    data=defaultdict(dict)
    for path in [here.parent/'measurements.zip',here.parent/'usage/measured.zip']:
        with zipfile.ZipFile(path) as z:
            for k in z.namelist():
                if not k.endswith('/live.txt'):continue
                ds,mode=k.split('/')[1].split('-',1)
                if mode in ('groups','full','pooled','shuffle','amplified','fresh','placebofresh'):
                    data[ds][mode]=read_poses(z,k[:-8])
    rows=[]
    for ds in CASES:
        with np.load(here.parents[2]/'vio-window-study-20261212'/(ds+'.npz')) as file:gt,lever=file['gt'],file['lever']
        print(ds)
        for key,p in data[ds].items():
            base=data[ds]['groups']
            np.testing.assert_array_equal(base[:,[0,8]],p[:,[0,8]])
            alt=combine(base[:,:8],p[:,:8],'body')
            vals=measure(alt,gt,lever)
            rows.append(dict(ds=ds,variant=key,**vals))
            print(key,round(vals['ape_m'],6),round(vals['mean_2s'],5))
    write_csv(here/'mix.csv',rows)
if __name__=='__main__':run()
