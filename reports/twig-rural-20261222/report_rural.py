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
def start(cat,title,subtitle):
    global f,i
    i+=1;f=plt.figure(figsize=(9.4,11.8))
    tx(.062,.959,'TWIG-VIO    /    '+cat,G,10,True)
    tx(.94,.959,'22 ДЕК 2026     •     '+str(i).zfill(2),S,9,True,ha='right')
    tx(.06,.918,title,N,20,True);tx(.062,.872,subtitle,S,11)
    f.add_artist(mpl.lines.Line2D([.062,.94],[.057,.057],transform=f.transFigure,c=L,lw=.8))
    tx(.062,.044,'Статичные сцены за городом     /     TWIG Balanced Observer',S,8.5)
    tx(.94,.044,'TWIG   ·   '+str(i).zfill(2),S,8.5,True,ha='right')
def finish():
    f.canvas.draw()
    for t in f.texts:
        box=t.get_window_extent().transformed(f.transFigure.inverted())
        if box.x1>.967 or box.x0<.04:print('OVER',i,round(box.x1,3),t.get_text()[:88])
    pdf.savefig(f,dpi=176);plt.close(f)
def note(y,h,s):
    tx(.062,y,h,G,12,True);tx(.062,y-.033,s,N,10.6)
def metric(x,y,num,label,c=G):
    tx(x,y,num,c,20,True);tx(x,y-.04,label,S,10)
i=0
pdf=PdfPages('TWIG-rural.pdf')
ns=['m3ed','summer','winter','rosario']
labs=['M3ED · Tree Tunnel','FoMo · лето','FoMo · зима','Rosario 03']
data={(r['route'],r['config'],r['model']):r for r in read('transfer')}
def vals(key='ape',config='repo',model='apply'):
    return np.array([float(data[n,config,model][key])for n in ns])
start('МОДЕЛЬ ИЗМЕРЕНИЯ','Как ошибка стерео меняет длину шага',
      'Для неподвижной точки смещение между кадрами зависит от движения камеры и глубины.\nЕсли глубина занижена, то же смещение можно объяснить более коротким шагом.')
tx(.062,.792,'Что измеряем по стереопаре',N,13,True)
tx(.062,.746,r'$d_i=\dfrac{f_x B}{Z_i}+b+s\,x_i+\varepsilon_i,\qquad x_i=\dfrac{u_i-c_x}{f_x}$',G,17)
tx(.062,.674,'Диспаратность d — разность координат точки на левом и правом изображениях в пикселях.\nZ — глубина, B — расстояние между камерами, fₓ — фокусное расстояние в пикселях.\nКоордината x показывает, насколько точка смещена по горизонтали от главной точки камеры.',N,10.15)
tx(.062,.586,'b   +   s x',B,14,True);tx(.522,.586,'ε',O,14,True)
tx(.062,.551,'Систематическая часть. Смещение b общее\nдля кадра. Наклон s учитывает различие\nошибок на левом и правом краях.',N,10.1)
tx(.522,.551,'Местная ошибка сопоставления. В расчёте\nзадан разброс 0,5 пикселя. Крупные ошибки\nпроекции получают меньший вес.',N,10.1)
a=ax(.11,.263,.393,.165)
x=np.linspace(2,24,301);y=100*.5/(x+.5)
a.plot(x,y,c=B,lw=2.2);a.scatter([4,20],100*.5/(np.array([4,20])+.5),c=G,s=36,zorder=3)
a.set(xlim=(1,25),ylim=(0,22),xticks=[4,8,12,16,20,24],yticks=[0,5,10,15,20],xlabel='Истинная диспаратность, пикс.')
a.set_title('Занижение глубины при +0,5 пикс., %',fontsize=10,pad=8)
for x in [4,20]:
    v=100*.5/(x+.5);a.text(x+.65,v+1.3,fmt(v,1)+'%',color=G,weight='bold')
tx(.55,.447,'Почему дальние точки уязвимее',N,11.2,True)
tx(.55,.408,r'$\widehat Z / Z = d_{\mathrm{true}} / (d_{\mathrm{true}} + \Delta d)$',B,12)
tx(.55,.359,'У далёкой точки сдвиг между камерами\nмал. Ошибка в полпикселя при d = 4\nуменьшает глубину на 11,1%. При d = 20\nта же ошибка даёт всего 2,4%.',N,10.3)
note(.189,'Где поправка входит в TWIG',
     'На трёх кадрах одновременно уточняем движение, смещение гироскопа, b и s по коротким\nтрекам KLT. В следующую тройку передаём только общую поправку q. Если оценки на краях\nразных знаков, q = 0. Иначе берём ближайшую к нулю оценку и вычитаем её из d.')
finish()
pct=vals('pct');avg=100*(np.exp(np.mean(np.log1p(pct/100)))-1)
start('ПРОВЕРКА НА ЧЕТЫРЁХ ЗАПИСЯХ','Поправка помогла только на Tree Tunnel',
      'Повторили CPU-часть TWIG с сохранёнными выходами SuperPoint, CoTracker3 и графа.\nГородские записи исключены. На всех четырёх фрагментах действовало одно правило.')
tx(.062,.793,'Изменение ошибки траектории, %',N,13,True)
tx(.94,.79,'APE до и после, м',S,10,True,ha='right')
a=ax(.253,.567,.46,.197)
a.axvline(0,color=S,lw=.8);a.grid(axis='y',visible=False)
a.set(xlim=(-4.8,6.65),ylim=(3.5,-.5),yticks=range(4),yticklabels=labs,xticks=[-4,-2,0,2,4,6])
a.tick_params(axis='y',pad=10,labelsize=10)
for j,(v,base,after) in enumerate(zip(pct,vals(model='base'),vals())):
    c=G if v<0 else O
    a.barh(j,v,height=.48,color=c)
    a.text(v+(.22 if v>=0 else -.22),j,('+' if v>0 else '')+fmt(v,2),ha='left' if v>=0 else 'right',va='center',color=c,weight='bold',fontsize=9)
    tx(.94,.764-(j+.5)*.197/4+.007,fmt(base,4)+'   →   '+fmt(after,4),N,10.6,ha='right')
tx(.062,.527,'APE — среднеквадратичная ошибка положения после совмещения без изменения масштаба.\nСреднее геометрическое отношений APE выросло на '+fmt(avg,1)+'%. У каждой записи одинаковый вес.',S,10)
tx(.062,.454,'Контрольный опыт с известной ошибкой',N,13,True)
diff=[vals('intercept_px',f'shift{d:+.1f}')-vals('intercept_px') for d in (-.5,.5)]
worst=np.abs(np.array(diff)-np.array([[-.5],[.5]])).max()
wins=sum(int((vals('pct',f'shift{d:+.1f}')<0).sum())for d in (-.5,.5))
metric(.062,.411,f'{wins} из 8','сравнений с меньшей APE')
metric(.37,.411,fmt(worst,3)+' пикс.','макс. ошибка изменения b',B)
metric(.708,.411,fmt(vals(config='shift-0.5')[0])+' м','пропуск на Tree Tunnel',O)
tx(.062,.325,'К диспаратностям уже выбранных KLT-треков добавили ±0,5 пикселя. Входы графа остались\nпрежними. Сравнивали с TWIG при том же искажении. Это проверка чувствительности одного\nблока. Она не доказывает, что в исходных данных была ошибка калибровки.',N,10.3)
tx(.062,.248,'На Tree Tunnel при −0,5 пикселя оценка b изменилась с +0,194 до −0,290. Алгоритм заметил\nсдвиг, но из-за разных знаков на краях ни разу не применил поправку. При +0,5 пикселя\nошибка траектории снизилась с 13,69 до 3,11 м.',N,10.3)
note(.16,'Для основного запуска сохраняем штатные настройки',
     'Режим observe записывает оценки и на всех четырёх фрагментах точно сохраняет позы.\nРежим apply остаётся экспериментальным. Для прямого измерения RGB-D модель отключена.')
finish()
pdf.close()
