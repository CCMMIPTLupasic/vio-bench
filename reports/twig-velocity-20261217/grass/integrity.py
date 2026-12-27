"""Measure reference anomalies. Original benchmark is always retained."""
from gallery import *
import sys,csv
from scipy.spatial.transform import Rotation
if 'DAY' in os.environ:sys.path.insert(0,str(Path(os.environ["DAY"])/"support"))
sys.path.append('..')
from analyze_run import pairs,align
new=zipfile.ZipFile('../gpu/'+('continuity-results.zip' if Path('../gpu/continuity-results.zip').is_file() else 'seven.zip'))
cap=zipfile.ZipFile('../gpu/captured.zip')
detail=zipfile.ZipFile('detail.zip')
def rms(e):return float(np.sqrt(np.mean(e**2)))
def calc(n):
    src='extra/'+n+'/'+n
    z=np.load(io.BytesIO(runs.read(src+'.npz')))
    t=z['times_ns']/1e9;g=z['gt'];tg=g[:,0]-t[0]
    assert np.all(z['lever']==0)
    a=np.load(io.BytesIO(cap.read('capture/'+n+'/'+n+'-singleobserver-capture/window-input.npz')))
    if n=='grass1':
        mask=(tg>203)&(tg<217)
        D=np.c_[tg[mask]-203,np.ones(mask.sum())];Y=g[mask,1:4]
        B=np.linalg.lstsq(D,Y,rcond=None)[0];res=np.linalg.norm(D@B-Y,axis=1)
        tm=a['post'][:,0]-t[0]
        ix=(tm>=203)&(tm<217)
        q=Rotation.from_quat(a['gyro'][ix,:4]);assert np.all(a['gyro'][ix,4])
        print(n,len(Y),np.linalg.norm(B[0]),res.max(),np.rad2deg((q[0].inv()*q[-1]).magnitude()))
        assert len(Y)==101 and res.max()<1.e-6
    else:
        u=np.where(abs(np.diff(g[:,3]))>.5)[0]
        print(n,tg[u],tg[u+1],np.diff(g[:,3])[u])
        assert len(u)==2
        mask=(tg>=tg[u[0]+1])&(tg<=tg[u[1]])
    results=[];curves={}
    for source,m in ((runs,'turn-check'),(runs,'velocity'),(runs,'observer'),(new,'continuity')):
        key=src+'-single'+m+'/'
        p=np.loadtxt(io.BytesIO(source.read(key+'live.txt')))
        j,i=pairs(p[:,0],g);x=p[j,1:4];y=g[i,1:4];et=tg[i]
        h=mask[i];xp=align(x,y);e=np.linalg.norm(xp-y,axis=1)
        np.testing.assert_allclose(rms(e),json.loads(source.read(key+'result.json'))['record']['APE'],atol=1.e-7)
        results.append(dict(route=n,model=m,pairs=len(i),flagged=int(h.sum()),ref_start=tg[mask].min(),ref_end=tg[mask].max(),ape=rms(e),outside_same_fit=rms(e[~h]),outside_refit=rms(np.linalg.norm(align(x[~h],y[~h])-y[~h],axis=1)),inside=rms(e[h]),sse_share_pct=100*np.sum(e[h]**2)/np.sum(e**2),peak_t=et[e.argmax()],peak=e.max()))
        curves[m]=xp
    return results,curves,y,et,h,t
def draw(n,data,pdf):
    stats,curves,y,et,h,t=data
    g1=n=='grass1';ds='Grass0'+n[-1]
    fig=plt.figure(figsize=(16,9.3),facecolor='white')
    def note(x,y,s,c=navy,size=12,bold=False):fig.text(x,y,s,ha='left',va='top',color=c,fontsize=size,weight='bold' if bold else 'normal')
    note(.042,.95,ds+'   /   '+('Разворот на 03:30' if g1 else 'Скачок высоты на 01:49'),size=24,bold=True)
    note(.043,.87,'В файле Grass01_fixed.txt участок разворота выглядит как движение по прямой с постоянной скоростью.' if g1 else 'В файле Grass02.txt высота снижается на 1,88 м за 0,20 с. Через 6 с она растёт на 2,02 м за 0,20 с.',grey,13)
    for k,f in enumerate(sorted([f for f in detail.namelist() if f.startswith(ds+'/')],key=idx)[::2]):
        assert int(Path(f).stem.split('-')[1])==round(t[idx(f)]*1e9) or abs(int(Path(f).stem.split('-')[1])-t[idx(f)]*1e9)<512
        x=.043+.185*k;ax=fig.add_axes([x,.572,.174,.225]);ax.imshow(Image.open(io.BytesIO(detail.read(f))));ax.axis('off')
        s=round(t[idx(f)]-t[0]);note(x+.001,.557,f'{s//60:02d}:{s%60:02d}    ·    кадр {idx(f)}',blue,10.8,True)
    ax=fig.add_axes([.073,.143,.413,.321])
    for sp in ax.spines.values():sp.set_visible(False)
    ax.grid(color=grid,linewidth=.7);ax.set_axisbelow(True);ax.tick_params(length=0,pad=5,labelsize=10,colors=grey)
    valid=(et>199)&(et<221) if g1 else (et>100)&(et<123)
    for label,data,col in [('Эталон',y,navy),('Turn-check',curves['turn-check'],gold),('Continuity',curves['continuity'],teal)]:
        x=data[valid,0] if g1 else et[valid];v=data[valid,1] if g1 else data[valid,2]
        ax.plot(x,v,color=col,label=label,lw=2.3);ax.scatter(x[0],v[0],s=22,c=col)
    if g1:
        ax.set_aspect('equal',adjustable='datalim')
        ax.set_xlabel('X, м',color=grey);ax.set_ylabel('Y, м',color=grey)
    else:
        ax.set_xlabel('Время, с',color=grey);ax.set_ylabel('Высота, м',color=grey)
    ax.legend(loc='lower center',bbox_to_anchor=(.5,.99),frameon=False,ncol=3,fontsize=10)
    r0=stats[0];r1=stats[-1]
    fmt=lambda f:f'{f:.3f}'.replace('.',',')
    note(.543,.468,'03:23–03:37    /    вид сверху' if g1 else '01:49–01:55    /    высота',blue,14,True)
    note(.543,.41,('101 эталонная позиция ложится на прямую с точностью\nдо 1 мкм. За это время ориентация по гироскопу\nс поправкой на смещение нуля меняется на 162°.' if g1 else 'В обеих оценках TWIG высота меняется плавно.\nПо снимкам не видно перепада на два метра.\nПричину скачка в эталоне установить не удалось.'),navy,11.8)
    note(.543,.296,'APE за весь маршрут, м',grey,11,True)
    note(.543,.258,'Turn-check   '+fmt(r0['ape'])+'          Continuity   '+fmt(r1['ape']),navy,12,True)
    note(.543,.196,'Вне отмеченного интервала при том же совмещении, м',grey,11,True)
    note(.543,.158,'Turn-check   '+fmt(r0['outside_same_fit'])+'          Continuity   '+fmt(r1['outside_same_fit']),navy,12,True)
    note(.043,.047,'Основная метрика включает все сопоставленные позы. Проверка без интервала показывает чувствительность к эталону. Для M3DGR плечо антенны принято нулевым.',grey,10)
    pdf.savefig(fig);plt.close(fig)
if __name__=='__main__':
    import gallery
    with PdfPages('Grass01-Grass02.pdf',metadata={'Title':'M3DGR · Grass01 и Grass02'}) as pdf:
        gallery.pdf=pdf
        gallery.plot('Grass01','grass1',[127,450,1085,1791,2011,2522])
        gallery.plot('Grass02','grass2',[76,247,422,685,919,1312])
        rows=[]
        for n in ('grass1','grass2'):
            data=calc(n);rows+=data[0];draw(n,data,pdf)
        with open('reference.csv','w') as f:
            w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
