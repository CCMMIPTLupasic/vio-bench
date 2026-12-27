from models import *
from summary import one
import style as s
from style import page,txt,grid,end,fmt,red,navy,blue,muted,teal,light,gold,sky,Line2D,PdfPages
s.d=folder
def header(i,section,title,line):
    page(i,section,title,line)
    s.fig.texts[1].set_text('17.12.2026     /     %02d'%i)
names=['M3ED','FoMo зима','FoMo лето','Rosario 03','ROVER Park','ROVER Garden']
tags=['checked','prop','linear','quad']
colors=[navy,red,teal,gold]
labs=['TWIG с проверкой','Пропорциональная','Линейная','Квадратичная']
data=read('summary.csv')
def key(tags,labs,colors,y=.719):
    items=[Line2D([],[],color=c,lw=5,label=l) for c,l in zip(colors,labs)]
    s.fig.legend(handles=items,frameon=False,ncol=len(tags),loc='center',bbox_to_anchor=(.5,y),fontsize=11.4)
def bars(ax,vals,cs,margin=.2):
    vals=np.array(vals)
    ax.bar(range(len(vals)),vals,color=cs,width=.77)
    top=max(vals)
    ax.set_ylim(0,top*(1+margin))
    ax.set_yticks([]);ax.set_xticks([])
    for i,r in enumerate(vals):ax.text(i,r+.025*top,fmt(r),ha='center',weight='bold',size=10.4,color=cs[i])
    ax.axhline(0,color=light)
def first():
    header(1,'Сравнение моделей поворота','Линейная модель лучше на развороте Rosario',
           'С проверкой TWIG поправка сработала только на Rosario. APE трёх моделей — 0,223, 0,177 и 0,185 м.')
    txt(.055,.758,'Что произойдёт, если разрешить поправку на всех записях',14,navy,True)
    key(tags,labs,colors,.692)
    for i,n in enumerate(routes):
        r=one(data,ds=n,points=100,experiment='forced')
        ax=s.fig.add_axes([.059+.304*(i%3),.433-.24*(i//3),.267,.154])
        bars(ax,[float(r[k]) for k in tags],colors,.28)
        ax.set_title(names[i]+'   /   APE, м',fontsize=11.8,pad=4)
    txt(.055,.157,'У каждой записи свой масштаб по вертикали. У всех моделей сохраняется штатная оценка смещения нуля гироскопа.',10.9,muted)
    end('01-ape','100 точек. Повторный расчёт по сохранённым данным. APE — среднеквадратичная ошибка положения после совмещения без подбора масштаба.')
def second():
    header(2,'Угловая скорость','Как зависит ошибка от скорости поворота',
           'По вертикали — разность между графом и гироскопом. Линии получены на первых 60% записи, точки — на следующих 20%.')
    key(tags[1:],['Пропорциональная   kω','Линейная   b + kω','Квадратичная   b + kω + qω²'],colors[1:],.726)
    folds=read('folds.csv')
    future=read('future.csv')
    for i,(ds,label) in enumerate([('rosario','Rosario 03'),('winter','FoMo зима')]):
        ax=s.fig.add_axes([.108+.455*i,.377,.365,.261])
        obs=[r for r in future if r['ds']==ds and r['block']=='4' and r['source']=='graph' and r['model']=='linear']
        w,y=np.degrees(np.array([[float(r[k]) for k in ['w','r']] for r in obs])).T
        xx=np.linspace(min(w),max(w),150)
        for kind,c in zip(tags[1:],colors[1:]):
            r=one(folds,ds=ds,block=4,source='graph',model=kind)
            yy=np.degrees(predict([float(r[k]) for k in ['b','k','q']],np.radians(xx)))
            ax.plot(xx,yy,color=c,lw=2.1,ls='--' if kind=='quad' else '-')
        ax.scatter(w,y,c=navy,s=17,alpha=.72,zorder=4)
        grid(ax);ax.set_xlabel('Показание гироскопа, °/с',labelpad=7)
        ax.set_ylabel('Разность скоростей, °/с',labelpad=4)
        ax.set_title(label,fontsize=13,pad=12)
    txt(.055,.266,'Насколько хорошо модель предсказывает расхождение на следующих участках',13.5,navy,True)
    txt(.055,.215,'На Rosario средняя абсолютная ошибка составила 0,122°/с, 0,056°/с и 0,055°/с. На зимнем FoMo — 0,502°/с, 0,060°/с и 0,054°/с.\nНа M3ED постоянная поправка дала 0,054°/с. Все три зависимости от скорости дали около 0,075°/с.',11.8,muted)
    end('02-rates','Для чисел внизу объединили три последовательных теста. Обучение на первых 40, 60 и 80% времени, каждый раз проверка на следующих 20%.')
def third():
    header(3,'Перенос между записями','На FoMo ниже APE, но больше ошибка у финиша',
           'Для лета взяли коэффициенты из зимней записи и наоборот. TWIG оценивал смещение нуля в ходе поездки.')
    key(tags,labs,colors,.723)
    for j,(n,label) in enumerate([('winter','Зима'),('summer','Лето')]):
        ref=one(read(n+'-main-ape.csv'),model='checked')
        obs=[ref]+[one(read(n+'-transfer.csv'),mode='main',model=k) for k in tags[1:]]
        for i,(k,title) in enumerate([('ape','APE, м'),('end','Ошибка смещения от старта до финиша, м')]):
            ax=s.fig.add_axes([.092+.439*i,.469-.214*j,.383,.146])
            bars(ax,[float(r[k]) for r in obs],colors,.24)
            ax.set_title(label+'   /   '+title,fontsize=11.6,pad=4)
    txt(.055,.196,'Квадратичная модель уменьшила APE на 12% летом и на 1% зимой относительно TWIG. Ошибка конечного смещения выросла\nна 8 и 28 см. На ROVER перенос между Park и Garden увеличил APE при всех трёх моделях.',11.6,muted)
    end('03-transfer','Внутри каждой пары совпадают калибровки камер. Коэффициенты зафиксированы до начала целевой поездки. Проверка включения отключена.')
if __name__=='__main__':
    with PdfPages(folder/'twig-turn-models.pdf') as pdf:
        s.pdf=pdf
        for render in [first,second,third]:render()
