from estimate import *
from audit import one
import style as s
from style import page,txt,grid,end,fmt,red,navy,blue,muted,teal,light,gold,sky,Line2D,PdfPages
s.d=folder
def header(i,section,title,line):
    page(i,section,title,line)
    s.fig.texts[1].set_text('17.12.2026     /     %02d'%i)
names=['M3ED','FoMo зима','FoMo лето','Rosario 03','ROVER Park','ROVER Garden']
def legend(cs,labels,y=.68):
    items=[Line2D([],[],color=c,lw=5,label=l) for c,l in zip(cs,labels)]
    s.fig.legend(handles=items,frameon=False,ncol=len(cs),loc='center',bbox_to_anchor=(.5,y),fontsize=11.4)
def bar(ax,vals,cs):
    ax.bar(range(len(vals)),vals,color=cs,width=.70)
    top=max(vals)
    ax.set_ylim(0,top*1.28)
    ax.set_yticks([]);ax.set_xticks([])
    for i,r in enumerate(vals):ax.text(i,r+.026*top,fmt(r),ha='center',weight='bold',size=10.4,color=cs[i])
    ax.axhline(0,color=light)
def first():
    header(1,'Скорость и поворот','Поправка по скорости не улучшила TWIG в целом',
           'При постоянном применении APE уменьшилась на двух записях FoMo. На Park и Garden она выросла в несколько раз.')
    txt(.055,.758,'Ошибка положения по всей записи, APE в метрах',14,navy,True)
    legend([navy,blue,gold],['TWIG с проверкой','Постоянно, только масштаб','Постоянно, масштаб + скорость + задержка'],.692)
    data=read('summary.csv')
    for i,n in enumerate(routes):
        r=one(data,ds=n,variant='main',metric='ape')
        ax=s.fig.add_axes([.059+.304*(i%3),.433-.24*(i//3),.267,.154])
        bar(ax,[float(r[k]) for k in ['checked','linear','full']],[navy,blue,gold])
        ax.set_title(names[i],fontsize=12,pad=4)
    txt(.055,.157,'У каждой записи свой масштаб по вертикали. Штатная оценка смещения нуля сохраняется. Сравнение на одинаковых метках времени.',10.7,muted)
    end('01-benchmark','100 точек. Повторный расчёт по сохранённым данным. APE — среднеквадратичная ошибка положения после совмещения без подбора масштаба.')
def second():
    header(2,'Модель и наблюдаемость','Когда можно разделить скорость и масштаб',
           'Если робот всегда проходит повороты с одной скоростью, из данных можно оценить только сумму k + cv.')
    txt(.055,.736,r'$r(t) = b(t) + k\omega + c\,v\omega + d\,\dot{\omega}$',19,teal,True)
    txt(.055,.653,'r — разность скоростей поворота по камере\nи гироскопу. b(t) — медленный дрейф нуля.\nКоэффициент k задаёт поправку масштаба.\nЧлен с d учитывает временной сдвиг.',11.5,muted)
    txt(.055,.482,'Скорость v оценена по пути между позами\nграфа. Произведение vω приближённо\nописывает боковое ускорение при движении\nвперёд по плоскости.',11.5,muted)
    ax=s.fig.add_axes([.613,.38,.27,.31])
    ax.set_title('Корреляция между ω и vω',loc='left',size=13,pad=12)
    rho=[float(one(read('support.csv'),ds=n,source='graph',variant='main')['corr']) for n in routes]
    ax.barh(range(6),rho,height=.49,color=[sky,teal,blue,sky,blue,blue])
    for j,w in enumerate(rho):ax.text(w+.012,j,fmt(w),va='center',weight='bold',size=10.4)
    ax.set_yticks(range(6),names,fontsize=10);ax.invert_yaxis();ax.set_xlim(0,1.14);ax.set_xticks([0,.5,1.],['0','0,5','1'])
    txt(.055,.261,'Когда включать новую модель',13.5,navy,True)
    txt(.055,.212,'Потребовали, чтобы граф и PnP дважды подряд подтвердили знак и величину коэффициента c. Это произошло на одном\nинтервале зимнего FoMo. На других записях остался прежний расчёт курса.',11.6,muted)
    end('02-support','PnP восстанавливает поворот камеры по трекам с глубиной. Оба расчёта используют общие кадры. Порог согласия выбран в этом исследовании.')
def third():
    header(3,'Зимний FoMo   /   Проверка по эталонным позициям','За 11 секунд ошибка смещения выросла на 2 см',
        'Проверили опубликованные позы с 90,3 до 101,4 с. Расстояние между концами участка — 22,54 м.')
    legend([navy,teal],['TWIG','TWIG с проверкой скорости'],.723)
    sums=one(read('summary.csv'),ds='winter',variant='main',metric='ape')
    local=[r for r in read('local.csv') if r['variant']=='main']
    for i,(name,values) in enumerate([('APE за всю запись, м',[float(sums[k]) for k in ['checked','guard']]),('Ошибка смещения, м',[float(r['local_end']) for r in local]),('Ошибка направления, °',[float(r['angle']) for r in local])]):
        ax=s.fig.add_axes([.075+i*.299,.417,.235,.215]);bar(ax,values,[navy,teal]);ax.set_title(name,size=12.1,pad=8)
    txt(.055,.343,'Почему вывод зависит от способа совмещения',14,navy,True)
    txt(.055,.288,'Для APE каждую траекторию целиком совмещаем с эталоном. Чтобы проверить сам манёвр, зафиксировали совмещение\nпо данным до включения поправки и сравнили векторы от начала до конца участка. Со 121 точкой результат повторился.\nОшибка смещения на участке выросла с 0,856 до 0,876 м.',11.6,muted)
    txt(.055,.165,'Следующий тест — одинаковые повороты в обе стороны на разных скоростях с независимым измерением угла.',11.5,teal,True)
    end('03-local','Угол между векторами смещения характеризует направление пути. Эталонной ориентации корпуса в сохранённых данных FoMo нет.')
if __name__=='__main__':
    with PdfPages(folder/'twig-speed-turn.pdf') as pdf:
        s.pdf=pdf
        for render in [first,second,third]:render()
