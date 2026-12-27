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
from distribution import load_cases,cases
from matplotlib.ticker import FuncFormatter
pdf=PdfPages('TWIG-windows.pdf')
data={k:load_cases(k) for k in ('car','spot')}
def start(i,title,sub):
    global f
    f=plt.figure(figsize=(12,7.3))
    tx(.06,.954,'TWIG    /    M3ED                                    ДЛИННЫЕ ТРЕКИ И ЛОКАЛЬНАЯ ОШИБКА',G,10,True)
    tx(.94,.954,f'{i} / 5',S,10,True,ha='right')
    tx(.06,.878,title,N,19,True);tx(.06,.807,sub,S,10.6)
def finish(a,b):
    f.add_artist(plt.Line2D([.06,.94],[.195,.195],color=L,transform=f.transFigure))
    tx(.06,.157,a,N,11,True);tx(.06,.098,b,S,9.5)
    pdf.savefig(f);plt.close(f)
def chart(j,title):
    x=.097+.47*j
    tx(x,.73,title,N,11.4,True)
    return ax(x,.314,.366,.353)
def curve(a,x,key,col,limit):
    x=np.sort(abs(x[np.isfinite(x)]))
    q=np.linspace(0,limit,501)
    a.plot(q,100*(1-np.searchsorted(x,q,side='right')/len(x)),label=key,color=col,lw=2.2)
def tail(a,limit):
    a.set_yscale('log');a.set_ylim(.1,110);a.set_xlim(0,limit);a.set_yticks([.1,1,10,100],['0,1%','1%','10%','100%'])
    a.xaxis.set_major_formatter(FuncFormatter(lambda q,_:str(f'{q:g}').replace('.',',')));a.set_xlabel('Порог ошибки, пиксели',labelpad=7);a.legend(frameon=False,fontsize=9)
def bars(a,y,names,colors,limit,digits=1):
    a.grid(False);a.yaxis.grid(True);a.bar(range(len(y)),y,width=.58,color=colors)
    a.set_xticks(range(len(y)),names);a.set_ylim(0,limit)
    for k,v in enumerate(y):a.text(k,v+limit*.025,fmt(v,digits),ha='center',fontsize=10,color=N)
start(1,'Как меняется ошибка одной точки за девять шагов','Доля наблюдений с поперечным промахом выше порога. Сравниваем только треки, видимые на всех девяти шагах.')
for j,k in enumerate(['car','spot']):
    d=data[k];ids,inv=np.unique(d['track'],return_inverse=True)
    age=d['age'];mask=np.zeros(len(ids),int);np.bitwise_or.at(mask,inv.ravel(),np.left_shift(1,age.astype(int)))
    complete=mask[inv.ravel()]==1022
    a=chart(j,('Автомобиль' if not j else 'Spot')+'   /   '+f'{(mask==1022).sum():,}'.replace(',',' ')+' полных треков')
    for lo,hi,col in [(1,2,G),(3,5,B),(6,9,O)]:
        curve(a,d['raw'][complete&(age>=lo)&(age<=hi)],f'Шаги {lo}–{hi}',col,8 if not j else 20)
    tail(a,8 if not j else 20)
finish('На автомобиле 95-й процентиль ошибки растёт с 1,08 до 3,11 пикселя. На Spot он уже в начале равен 6,37.',
       'Один шаг равен 0,12 с. Ошибку считаем от исходного кадра до текущего по расстоянию до эпиполярной линии из\nэталонных поз. В неё входят ошибки поз и калибровки. Смещение вдоль линии этот тест не видит.')
start(2,'Что меняет радиус окрестности','Прогноз по движению 5–16 других точек с глубиной и вращению из гироскопа. Проверяемая точка исключена из подгонки.')
a=chart(0,'Автомобиль   /   доступность прогноза, %')
d=data['car'];rad=[20,40,60,100]
bars(a,[100*np.isfinite(d['pred'+str(r)]).mean()for r in rad],[str(r)+' пкс'for r in rad],[S,B,G,G],104)
a=chart(1,'Одни и те же 102 723 наблюдения   /   хвост ошибки')
m=np.logical_and.reduce([np.isfinite(d['pred'+str(r)]) for r in rad[1:]])
for key,label,col in [('raw','Координата KLT',O),('pred40','Радиус 40 пкс',B),('pred60','Радиус 60 пкс',G),('pred100','Радиус 100 пкс',P)]:
    curve(a,d[key][m],label,col,5)
tail(a,5)
finish('При радиусе 60 пикселей доля промахов свыше 2 пикселей снижается с 5,5% у KLT до 2,5% у прогноза.',
       'Прогноз относится к текущему кадру. На том же наборе точек 95-й процентиль равен 1,65 / 1,59 / 1,58 пикселя при радиусах\n40 / 60 / 100. На Spot значения почти не меняются и остаются около 7 пикселей. Радиус 20 не входит в общее пересечение.')
start(3,'Как согласованность соседей связана с риском промаха','Радиус 60 пикселей. Внутри каждой пары кадров делим окрестности на четыре группы по ошибке подгонки движения соседей.')
for j,k in enumerate(['car','spot']):
    a=chart(j,('Автомобиль' if not j else 'Spot')+'   /   доля ошибок свыше 2 пикселей, %')
    rows=[r for r in read('proxy') if r['within_pair']=='1' and r['group']==k and r['stat']=='scatter']
    for off,age,color in [(-1,'1-2',G),(0,'3-5',B),(1,'6-9',O)]:
        u=[r for r in rows if r['age']==age];v=arr(u,'over2')*100
        x=np.arange(4)+.23*off
        a.bar(x,v,.215,color=color,label='Шаги '+age.replace('-','–'))
        if off==1:
            for ii,z in zip(x,v):a.text(ii,z+(.45 if not j else 3.6),fmt(z,1),ha='center',fontsize=8.5,color=O)
    a.grid(False);a.yaxis.grid(True);a.set_ylim(0,23 if not j else 68)
    a.set_xticks(range(4),['I','II','III','IV']);a.set_xlabel('От согласованных соседей к несогласованным',labelpad=7)
    a.legend(frameon=False,ncol=3,loc='upper left',fontsize=8.3,handlelength=1,columnspacing=1.25)
finish('У автомобиля на шагах 6–9 разница между крайними группами достигает 12,7 процентного пункта.',
       'Признак доступен без эталона и равен медиане расстояний соседних точек до их прогноза. Эталон служит для оценки промаха\nцентральной точки. В расчёте участвуют пары кадров минимум с восемью пригодными окрестностями. Окрестности пересекаются.')
start(4,'Где в кадре встречаются крупные ошибки','Доля поперечных промахов свыше 2 пикселей по положению точки в исходном кадре. Ячейки 80 × 80 пикселей.')
for j,k in enumerate(['car','spot']):
    a=chart(j,('Автомобиль' if not j else 'Spot')+'   /   все возрасты треков, %')
    d=data[k];c=d['x']+319.5;u=d['y']+199.5
    def grid(w):return np.histogram2d(u,c,bins=[np.arange(0,401,80),np.arange(0,641,80)],weights=w)[0]
    count=grid(None);v=100*grid((abs(d['raw'])>2).astype(float))/np.maximum(count,1)
    v[count<100]=np.nan
    a.grid(False);a.set_facecolor('#EFF3F6')
    limit=18 if not j else 70
    a.imshow(v,cmap=LinearSegmentedColormap.from_list('field',['#eff7fa','#72b3bf','#0b4358']),vmin=0,vmax=limit,aspect='auto')
    for y,x in zip(*np.where(np.isfinite(v))):
        a.text(x,y,fmt(v[y,x],1),ha='center',va='center',color='white' if v[y,x]>limit*.65 else N,fontsize=9)
    a.axvline(3.5,color='white',lw=1.7)
    a.set_xticks([0,3.5,7],['Левый край','Центр','Правый край']);a.set_yticks([0,4],['Верх','Низ'])
finish('На автомобиле в 9 из 24 фрагментов промах справа больше, чем слева, по медиане зеркальных пар.',
       'Для сравнения подобрали 26 680 зеркальных пар точек близкой глубины. Карты показывают все наблюдения, включая\nразличия сцен. Цветовые шкалы раздельные. Пустые ячейки содержат меньше 100 наблюдений с пригодной геометрией.')
start(5,'Длинная связь с поправкой по предыдущему шагу','Изменение APE относительно графа с локальной поперечной поправкой. Положительные значения означают снижение ошибки.')
rows=read('summary')
for j,(key,label) in enumerate([('car','Автомобиль   /   24 фрагмента'),('spot','Spot   /   10 фрагментов')]):
    tx(.06+.465*j,.722,label,N,11.5,True)
    a=ax(.211+.465*j,.311,.237,.348)
    methods=['left_right','top_bottom','across','along','along_local']
    v=[next(float(r['median']) for r in rows if r['platform_or_route']==key and r['model']==m and r['control']=='local')for m in methods]
    a.grid(False);a.xaxis.grid(True);a.axvline(0,c=S,lw=.8);a.barh(range(5),v,color=[G if z>0 else O for z in v],height=.53)
    a.set_yticks(range(5),['Лево / право','Верх / низ','Поперёк','Вдоль','Вдоль + соседи'])
    a.invert_yaxis();a.set_xlim((-4.6,6) if not j else (-11,3.5));a.set_xlabel('Медианное снижение APE, %',labelpad=7)
    for ii,z in enumerate(v):a.annotate(fmt(z,2),(z,ii),xytext=(4 if z>=0 else -4,0),textcoords='offset points',va='center',ha='left' if z>=0 else 'right',fontsize=9)
finish('Вариант «Вдоль + соседи» улучшил 20 из 24 фрагментов автомобиля и 5 из 10 фрагментов Spot.',
       'Первые две строки ограничивают выбор соседей. Остальные учитывают связь ошибок во времени с коэффициентом 0,75.\nНа худшем фрагменте Spot APE выросла на 207%. Это короткие графы KLT с фиксированными вращениями, без полного TWIG.')
pdf.close()
