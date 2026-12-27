import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np,csv
from pathlib import Path
N='#142D42'; G='#007565';O='#B44C23';S='#50677B';B='#3862AA';L='#DFE8ED';P='#8b5393'
mpl.rcParams.update({'font.size':9,'text.color':N,'axes.labelcolor':S,'xtick.color':S,'ytick.color':S,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True,'axes.grid':True,'grid.color':L,'grid.linewidth':.6,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42,'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlecolor':N})
def read(n):
    with open(n+'.csv')as f:return list(csv.DictReader(f))
def arr(rows,k):return np.array([float(row[k])for row in rows])
def fmt(v,k=2):return f'{v:.{k}f}'.replace('.',',').replace('-','−')
def tx(x,y,s,c=N,size=11,b=False,**kw):
    return f.text(x,y,s,color=c,fontsize=size,weight='bold' if b else 'normal',va='top',linespacing=1.44,**kw)
def ax(*a):return f.add_axes(a)
from local import names
def start(i,title,subtitle):
    global f
    f=plt.figure(figsize=(12,7.1))
    tx(.06,.954,'TWIG    /    M3ED                                    ГЕОМЕТРИЯ ТРЕКОВ      •      22.12.2026',G,10,True)
    tx(.94,.954,f'{i} / 2',S,10,True,ha='right')
    tx(.06,.876,title,N,21,True)
    tx(.06,.8,subtitle,S,11)
def finish():
    pdf.savefig(f)
    plt.close(f)
def panels(left,right):
    tx(.06,.705,left,N,13,True);tx(.536,.705,right,N,13,True)
    return ax(.09,.30,.348,.345),ax(.64,.30,.29,.345)
def footer(a,b):
    f.add_artist(plt.Line2D([.06,.94],[.195,.195],color=L,transform=f.transFigure))
    tx(.06,.164,a,N,11,True);tx(.06,.103,b,S,9.5)
with PdfPages('TWIG-conditional.pdf') as pdf:
    start(1,'Поперечная невязка указывает на риск ошибки вдоль линии',
          'Промах вдоль линии измеряем по лидару и эталонной позе. Для прогноза используем соседние треки и гироскоп.')
    a,b=panels('Доля продольных ошибок больше 2 пикселей','Как часто модель верно выбирает худший трек')
    rows=[r for r in read('first/bins') if r['mode']=='slerp' and not r['route'].startswith('spot')]
    for j,k in enumerate([0,.5,1,2]):
        sub=[r for r in rows if float(r['lo'])==k]
        n=arr(sub,'N').sum();value=100*arr(sub,'bad').sum()/n
        a.bar(j,value,.59,color=G)
        a.text(j,value+2,fmt(value,1)+' %',ha='center',weight='bold',size=11)
        a.text(j,4,f'n = {int(n)}',ha='center',size=9,color='white')
    a.set_xticks(range(4),['< 0,5','0,5–1','1–2','≥ 2']);a.set_ylim(0,81)
    a.set_xlabel('Поперечная невязка, пиксели  •  4 записи с автомобиля',labelpad=9)
    rows=[r for r in read('first/scores') if r['mode']=='slerp']
    for i,r in enumerate(rows):
        x,y=[float(r[k])*100 for k in ('geo_auc','full_auc')]
        b.plot([x,y],[i,i],color=L,lw=4,zorder=0)
        b.scatter(x,i,color=S,s=38,label='Геометрия и KLT' if not i else None)
        b.scatter(y,i,color=G,s=45,label='+ поперечная невязка' if not i else None)
    b.axvline(50,color=S,lw=.8,ls='--')
    b.set_yticks(range(6),list(names.values()));b.set_ylim(5.6,-.6)
    b.set_xlim(43,80);b.set_xticks([45,50,55,60,65,70,75,80])
    b.legend(loc='upper center',bbox_to_anchor=(.40,-.095),ncol=2,frameon=False,fontsize=8.5)
    footer('Внутри пар кадров доля верных сравнений выросла с 58,2 до 60,4 % в среднем по 6 записям.',
           'Справа сравниваем по одному треку с ошибкой выше и ниже порога 2 пикселя. Случайный выбор даёт 50 %. Всего 5 086 наблюдений 976 точек.\nДля каждой записи обучали модель на пяти остальных. Лидар и эталонные позы тоже вносят погрешность в оценку промаха KLT.')
    finish()
    start(2,'Поправка по соседям ухудшила траекторию автомобиля',
          'Справа каждая точка обозначает один фрагмент длиной около 10 секунд. Положительные значения означают рост ошибки.')
    a,b=panels('Tree Tunnel  •  первый фрагмент','Изменение APE по сравнению с базой, %')
    rows=[r for r in read('first/signed') if r['mode']=='slerp' and r['route']=='m3ed' and r['method'] in ['base','conditional']]
    r=next(r for r in read('ape') if r['split']=='first' and r['route']=='m3ed')
    for j,(label,col) in enumerate([('База',S),('С поправкой',G)]):
        v=[float(rows[j]['median']),float(r[['base','conditional'][j]])]
        x=np.arange(2)+(j-.5)*.315
        a.bar(x,v,.275,color=col,label=label)
        for ii,z in zip(x,v):a.text(ii,z+.035,fmt(z,3),ha='center',weight='bold')
    a.set_xticks([0,1],['Медиана промаха, пикс.','APE, м']);a.set_ylim(0,1.34)
    a.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.106))
    rows=read('ape')
    b.axvline(0,color=N,lw=1)
    for i,n in enumerate(names):
        sub=[r for r in rows if r['route']==n]
        for j,(k,col,lab) in enumerate([('relative',B,'Снижение веса'),('conditional',O,'Поправка координат')]):
            delta=-arr(sub,k+'_vs_base')
            b.scatter(delta,i+(j-.5)*.31+np.linspace(-.064,.064,4),color=col,s=23,alpha=.84,label=lab if not i else None)
    b.set_ylim(5.65,-.65);b.set_yticks(range(6),list(names.values()))
    b.set_xlim(-8,17);b.set_xticks([-5,0,5,10,15])
    b.legend(loc='upper center',bbox_to_anchor=(.40,-.095),ncol=2,frameon=False,fontsize=8.5)
    footer('На автомобиле поправка увеличила APE на всех 16 фрагментах. Медианный рост составил 3,35 %.',
           'В базе граф оценивает положение камеры и одну глубину на трек при фиксированных вращениях гироскопа. Координаты KLT не меняли.\nAPE — среднеквадратичная ошибка положения после совмещения без изменения масштаба. Все позы есть на 17 фрагментах из 24.')
    finish()
