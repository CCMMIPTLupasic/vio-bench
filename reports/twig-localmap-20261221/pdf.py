from build import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#50677b','ytick.color':'#29445b','xtick.labelsize':10,'ytick.labelsize':10})
navy='#142D42'; green='#007565';rust='#B54D22'; gray='#50677B';blue='#3269AB'
names=['Tree Tunnel','Ponds','Sand','UCity¹','FoMo лето','FoMo зима','Rosario 03']
y=np.arange(7)
def t(y,s,size=11.4,c=navy,b=False,x=.067):
    fig.text(x,y,s,ha='left',va='top',fontsize=size,color=c,fontweight='bold' if b else 'normal',linespacing=1.38)
def page(i,title,tag):
    global fig
    fig=plt.figure(figsize=(9.4,11.8))
    t(.954,'TWIG-VIO    /    '+tag.upper(),10,green,True)
    t(.954,'21.12.2026',10,gray,x=.832)
    t(.909,title,20.5,navy,True)
    t(.043,'CPU    /    TWIG-VIO    /    KLT    /    ¹ UCity — фрагмент 216–334,08 с',9,gray)
    t(.043,f'{i}    /    4',9,gray,x=.858)
def finish():
    fig.canvas.draw()
    for a in fig.texts:
        bb=a.get_window_extent().transformed(fig.transFigure.inverted())
        assert bb.x1<.955 and bb.y0>.015,(a.get_text(),bb)
    doc.savefig(fig);plt.close(fig)
def h(y,s): t(y,s,13,green,True)
def fmt(v,k=2):return f'{float(v):.{k}f}'.replace('.',',')
def style(ax):
    ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='x',color='#dce6ec')
import json
s=json.load(open('numbers.json'))
def metric(folder='scores',hop=1,key='all'):
    return next(r for r in read(folder+'/summary.csv') if r['section']=='moving' and r['route']==key and int(r['hop'])==hop and int(r['size'])==(1 if folder=='orb' else 3))
def data(i,x,y,label,v):
    t(y,v,19,navy,True,x);t(y-.041,label,10,gray,x=x)
def bar(labels,vals,colors,box,upper,notes):
    ax=fig.add_axes(box)
    ax.barh(range(len(vals)),vals,color=colors,height=.53)
    ax.set_yticks(range(len(vals)),labels);ax.set_xlim(0,upper)
    ax.invert_yaxis();ax.tick_params(length=0,pad=6);ax.set_xticks([])
    for j,(val,note) in enumerate(zip(vals,notes)):ax.text(val+.014*upper,j,note,color=navy,fontsize=10.4,va='center')
with PdfPages('TWIG-localmap.pdf') as doc:
    page(1,'Сколько стоит локальная 3D-карта','Локальная карта   /   M3ED')
    data(1,.067,.83,'три опорные сетки','1,10 МиБ')
    data(2,.355,.83,'если глубина уже есть',fmt(s['extra'])+' мс')
    data(3,.66,.83,'со стереоглубиной',fmt(s['total'])+' мс')
    h(.715,'Среднее время на одно обновление')
    vals=[s[k]for k in ('stereo','build','align')]
    bar(['Стереоглубина','Точки и нормали','Совмещение'],vals,[gray,green,green],[.264,.535,.665,.144],29,[fmt(v)+' мс' for v in vals])
    t(.496,'Ключевой кадр поступает раз в 0,96 с. За 610 попыток дополнительное время\nв 95% случаев укладывалось в '+fmt(s['p95'])+' мс. Когда алгоритм выдавал позу, он тратил\nв среднем '+fmt(s['success'])+' мс. При отказе расчёт завершался раньше, в среднем за '+fmt(s['failed'])+' мс.')
    h(.379,'Что остаётся в памяти')
    t(.339,'Сетка 160 × 100 хранит по шесть чисел float32 на ячейку. К трём опорным\nсеткам добавляются текущая сетка и направления лучей. Вместе это 1,65 МиБ\nбез временных массивов. После каждого шага старейшая сетка удаляется.')
    t(.247,'Пиковая память процесса составила '+fmt(json.load(open('bench4.json'))['peak_mib'],1)+' МиБ, включая Python, OpenCV, данные\nтраектории, стерео и временные буферы. До загрузки данных было 66,3 МиБ.')
    h(.164,'Что это значит для Scout')
    t(.124,'RGB-D может сразу дать глубину в координатах камеры. Время её подготовки\nна Scout пока неизвестно. Здесь замерен CPU Mac ARM64, 640 × 400, без чтения\nс диска и без остального TWIG. GPU не использовался.',10.6)
    finish()
    page(2,'Какая часть сцены видна в 3D','Sand   /   стереокамера')
    t(.838,'За 0,96 с камера прошла около 6,6 м по оценке TWIG. Ближняя часть дороги\nпоменялась, а для многих дальних объектов не удалось построить поверхность.')
    g=np.load('example/sand.npz')['grids']
    for i,x in enumerate([.067,.51]):
        t(.754,['19,20 с','20,16 с'][i],12,navy,True,x)
        im=plt.imread('example/'+['00160','00168'][i]+'-0.png')
        for k,y0 in enumerate([.51,.263]):
            ax=fig.add_axes([x,y0,.42,.209])
            ax.imshow(im,cmap='gray',vmin=0,vmax=1)
            if k:
                z=g[i,:,:,2];v,u=np.where(z>0)
                ax.imshow(np.zeros_like(im),cmap='gray',alpha=.68,vmin=0,vmax=1)
                col=ax.scatter(4*u,4*v,s=1.3,c=z[v,u],cmap='viridis',vmin=1,vmax=12,lw=0)
            ax.set_axis_off()
    cb=fig.colorbar(col,cax=fig.add_axes([.071,.232,.40,.011]),orientation='horizontal',ticks=[1,4,8,12],extend='max')
    cb.outline.set_visible(False);cb.ax.tick_params(length=0,labelsize=9)
    t(.245,'Глубина точек с оценкой нормали, м',10.7,gray,x=.51)
    h(.172,'Почему на дороге трудно уточнить курс')
    t(.132,'На Sand '+fmt(s['lower']*100,1)+'% точек лежат в нижней половине кадра. При вращении вокруг\nвертикали расстояние до плоской горизонтальной дороги не меняется. На этом\nпримере 409 соответствий дали ошибку курса 2,57°. У гироскопа она была 0,009°.',10.9)
    finish()
    page(3,'Через три секунды мало общих точек','Окна движения   /   M3ED')
    h(.834,'Доля окон, в которых карта вернула поворот')
    rows=[metric('scores',i)for i in [1,3,5,10]]
    vals=[100*int(r['valid'])/int(r['total'])for r in rows]
    bar(['0,96 с','2,88 с','4,80 с','9,60 с'],vals,[green]*4,[.177,.591,.75,.202],95,[f"{r['valid']} из {r['total']}   ·   {fmt(v,1)}%" for r,v in zip(rows,vals)])
    t(.555,'В окне движения расстояние между концами по TWIG, делённое на время,\nне меньше 0,5 м/с. Окна могут пересекаться. Полученная поза может быть\nошибочной даже после проверки числа соответствий и устойчивости расчёта.',10.9)
    h(.443,'Ошибка поворота за 0,96 с на одних и тех же 325 окнах')
    r=rows[0];vals=[float(r[k])for k in ['gyro','pre','klt','icp']]
    bar(['Гироскоп','Вход TWIG','KLT с весами','Карта'],vals,[blue,gray,green,rust],[.245,.20,.678,.204],4.79,[fmt(v,3)+'°' for v in vals])
    t(.161,'Показана среднеквадратичная ошибка поворота вокруг вертикали относительно\nэталона. KLT использует гироскоп, в том числе при пропусках. На 240 окнах\nс полным покрытием KLT ошибка составила 0,109°, у карты 3,788°. Результат\nкарты оказался точнее входа TWIG только в 4 из 325 окон.',10.7)
    finish()
    page(4,'Что мешает оценить смещение гироскопа','Проверки   /   ограничения')
    h(.837,'Одинаковая проблема на четырёх записях M3ED')
    rr=[metric(key=n)for n in ROUTES]
    bar(names[:4],[float(r['icp'])for r in rr],[rust]*4,[.225,.608,.705,.19],6.68,[fmt(r['icp'])+'°   ·   '+r['valid']+' из '+r['total'] for r in rr])
    t(.58,'Ошибка карты за 0,96 с и число окон с оценкой среди всех окон движения.',10.4,gray)
    h(.523,'Проверки геометрии и независимости')
    t(.482,'Чаще обновлять карту. При шаге 0,24 с удалось получить все 522 оценки.\nОшибка за этот интервал составила 1,93° у карты и 0,023° у гироскопа.')
    t(.408,'Оставить только курс. При фиксированных переносе и наклоне ошибка выросла\nс 3,87° до 4,32° на 318 общих окнах. В синтетической комнате с точной глубиной\nполная оптимизация восстановила вращение с ошибкой меньше 0,003°.')
    t(.311,'Изменить начальное приближение. Если отклонить начальный поворот на ±1°\nвокруг оси Y камеры, медиана разницы двух ответов по курсу равна 0,58°\nна 66 парах. Результат зависит от начальной позы TWIG.')
    t(.218,'Сопоставить точки по изображению без подсказки TWIG. ORB и PnP дали\n92 оценки из 520 за 0,96 с. Ошибка составила 2,47° против 0,053° у гироскопа.')
    h(.139,'Решение для TWIG')
    t(.103,'Эти варианты пока не дают надёжной опоры для оценки смещения гироскопа.\nВ рабочий метод карту не включали. Влияние на APE не измеряли.',10.8)
    finish()
