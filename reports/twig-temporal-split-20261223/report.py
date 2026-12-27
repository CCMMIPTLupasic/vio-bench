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
    tx(.06,.954,'TWIG    /    M3ED                                    ГЛУБИНА ВДОЛЬ ТРЕКА      •      23.12.2026',G,10,True)
    tx(.94,.954,f'{i} / 2',S,10,True,ha='right')
    tx(.06,.876,title,N,20,True)
    tx(.06,.8,subtitle,S,11)
def finish(a,b):
    f.add_artist(plt.Line2D([.06,.94],[.195,.195],color=L,transform=f.transFigure))
    tx(.06,.167,a,N,11.3,True);tx(.06,.103,b,S,9.5)
    pdf.savefig(f)
    plt.close(f)
rows=read('stereo_ape')
with PdfPages('TWIG-temporal.pdf') as pdf:
    start(1,'Повторная стереоглубина улучшила масштаб на автомобиле',
          'Измеряем глубину в следующих кадрах того же трека. Все повторные замеры одной точки суммарно получают единичный вес.')
    tx(.06,.70,'Снижение APE, медиана по фрагментам',N,13,True)
    tx(.555,.70,'Tree Tunnel   /   APE, м',N,13,True)
    a=ax(.17,.295,.312,.345)
    labels=[];v=[]
    for n in names:
        z=arr([r for r in rows if r['route']==n],'repeat_vs_base')
        labels.append(names[n]+'   '+str(sum(z>0))+'/'+str(len(z)))
        v.append(np.median(z))
    a.barh(np.arange(6),v,color=[G if x>0 else O for x in v],height=.57)
    for i,x in enumerate(v):a.text(x+(.3 if x>=0 else -.3),i,fmt(x,1)+' %',va='center',ha='left' if x>=0 else 'right',weight='bold')
    a.set_yticks(range(6),labels);a.set_xlim(-6.9,12);a.invert_yaxis();a.axvline(0,color=S,lw=.8);a.grid(axis='y',visible=False)
    a.set_xlabel('Рядом с названием — число улучшений и число фрагментов',fontsize=8.3,labelpad=7)
    a=ax(.594,.295,.34,.345)
    t=[r for r in rows if r['route']=='m3ed']
    for j,(field,lab,col) in enumerate([('base','Один замер',S),('repeat','Повторные замеры',G)]):
        a.bar(np.arange(6)+(j-.5)*.37,arr(t,field),.34,color=col,label=lab)
    a.set_xticks(range(6),['1','2','3','4','5','6*']);a.set_ylim(0,1.16)
    a.axvline(3.5,color=S,linestyle='--',linewidth=.8)
    a.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.096))
    finish('На 19 полных автомобильных фрагментах из 19 APE снизилась. Медианное снижение составило 6,85 %.',
           'Всего 34 фрагмента по 9,96 с из шести записей M3ED. Оцениваем совпадающие позы после совмещения без изменения масштаба.\nСправа за пунктиром два новых отрезка Tree Tunnel. На шестом (*) граф восстановил 40 поз из 84. На Spot результат неоднородный.')
    start(2,'Дрейф точки и ошибка глубины дают похожие смещения',
          'Если камера едет равномерно, ошибка исходной глубины может выглядеть как сдвиг точки, который растёт на каждом шаге.')
    tx(.06,.70,'Tree Tunnel   /   один трек из данных',N,13,True)
    tx(.554,.70,'Снижение APE автомобиля, %',N,13,True)
    from temporal import geometry,load
    import os
    os.chdir('first');data=load('m3ed');os.chdir('..')
    ok,u,J,gap=geometry(data)
    ids=data['id'];age=data['age']
    candidates=[]
    for i in np.unique(ids[ok]):
        k=np.where((ids==i)&ok)[0];k=k[np.argsort(age[k])]
        if len(k)<7:continue
        T=age[k];sens=J[k]
        pred=T[:,None]*np.sum(sens*T[:,None],axis=0)/np.sum(T*T)
        ratio=np.sum((sens-pred)**2)/np.sum(sens**2)
        candidates.append((ratio,int(i),T,sens,pred))
    candidates.sort(key=lambda t:t[0])
    _,pid,T,H,Hfit=candidates[len(candidates)//2]
    a=ax(.096,.30,.34,.34)
    a.plot(T,.5*np.linalg.norm(H,axis=1),color=G,lw=2,marker='o',label='Ошибка диспаратности 0,5 пикс.')
    a.plot(T,.5*np.linalg.norm(Hfit,axis=1),color=O,lw=2,ls='--',label='Равномерный дрейф')
    a.set_xlabel('Шаг трека, 0,12 с');a.set_ylabel('Смещение, пиксели');a.legend(frameon=False,fontsize=8.3)
    a=ax(.68,.30,.247,.34)
    fields=['raw_vs_base','drift_vs_base','split_vs_base','duplicate_vs_base','repeat_vs_base']
    vals=[np.median(arr([r for r in read('ape' if i<3 else 'stereo_ape') if r['platform']=='car' and not r['series'].startswith('fresh')],field)) for i,field in enumerate(fields)]
    v=np.array(vals)
    a.barh(np.arange(5),v,color=[G if x>0 else O for x in v],height=.56)
    a.set_yticks(range(5),['Перенос расхождения','Только дрейф KLT','Дрейф и глубина','Дубль первого замера','Новые замеры'])
    for i,x in enumerate(v):a.text(x+(.3 if x>0 else -.3),i,fmt(x,2),ha='left' if x>0 else 'right',va='center',weight='bold')
    a.set_xlim(-9.8,9.8);a.invert_yaxis();a.axvline(0,color=S,lw=.8);a.grid(axis='y',visible=False)
    a.set_xlabel('Снижение ошибки  →',labelpad=7)
    finish('На исходных 16 отрезках новые замеры снизили APE на 5,97 %. Дубль первого замера увеличил её на 3,49 %.',
           'Слева расчёт по геометрии точки № '+str(pid)+' для двух гипотез. Истинная ошибка трекера неизвестна. Справа медианы относительно исходного графа.\nНа 8 дополнительных автомобильных отрезках новые замеры помогли в 7 случаях. Все 8 взяты из тех же записей.')
