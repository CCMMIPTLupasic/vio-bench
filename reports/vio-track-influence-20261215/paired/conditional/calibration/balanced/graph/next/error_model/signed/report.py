from models import *
from audit import one
import style as s
from style import page,txt,grid,end,fmt,red,navy,blue,muted,teal,light,gold,sky,Line2D,PdfPages
s.d=folder
def header(i,section,title,line):
    page(i,section,title,line)
    s.fig.texts[1].set_text('17.12.2026     /     %02d'%i)
names=['M3ED','FoMo зима','FoMo лето','Rosario 03','ROVER Park','ROVER Garden']
tags=['checked','linear','quad','signed']
colors=[navy,blue,gold,teal]
labs=['TWIG с проверкой','b + kω','b + kω + qω²','b + kω + qω|ω|']
def legend(cs,labels,y=.68):
    items=[Line2D([],[],color=c,lw=5,label=l) for c,l in zip(cs,labels)]
    s.fig.legend(handles=items,frameon=False,ncol=len(cs),loc='center',bbox_to_anchor=(.5,y),fontsize=12)
def bar(ax,vals,cs):
    ax.bar(range(len(vals)),vals,color=cs,width=.75)
    top=max(vals)
    ax.set_ylim(0,top*1.28)
    ax.set_yticks([]);ax.set_xticks([])
    for i,r in enumerate(vals):ax.text(i,r+.026*top,fmt(r),ha='center',weight='bold',size=10.4,color=cs[i])
    ax.axhline(0,color=light)
def first():
    header(1,'Модель поворота','Поправка со знаком не дала устойчивого выигрыша',
           'С проверкой TWIG она включилась только на Rosario. APE выросла с 0,1767 до 0,1770 м. На пяти записях позы совпали.')
    txt(.055,.758,'APE в метрах при принудительном включении трёх моделей',14,navy,True)
    legend(colors,labs,.692)
    data=read('summary.csv')
    for i,n in enumerate(routes):
        r=one(data,ds=n,variant='main',metric='ape')
        ax=s.fig.add_axes([.059+.304*(i%3),.433-.24*(i//3),.267,.154])
        bar(ax,[float(r[k]) for k in tags],colors)
        ax.set_title(names[i],fontsize=12,pad=4)
    txt(.055,.157,'У каждой записи свой масштаб по вертикали. Во всех трёх экспериментах смещение нуля компенсирует штатная модель TWIG.',10.8,muted)
    end('01-benchmark','100 точек. Повторный расчёт по сохранённым данным. APE — среднеквадратичная ошибка положения после совмещения без подбора масштаба.')
def second():
    header(2,'Физика измерений','Что может выглядеть как ошибка масштаба',
           'Из скорости поворота по камере вычитаем скорость по гироскопу. В эту разность попадают ошибки обоих источников.')
    txt(.055,.738,r'$r \approx b + k\omega + c_x\omega_x + c_z\omega_z + g^\top f + \Delta t \, d\omega/dt + \epsilon$',19,teal,True)
    for i,(l,r) in enumerate([
        ('Смещение нуля и масштаб','Сдвиг b заметен и при нулевой скорости. Вклад kω меняет знак вместе\nс поворотом. Оценивать их по одной постоянной скорости трудно.'),
        ('Другие оси и ускорение','Вращения по X и Z могут влиять на измерение по Y. Сигнал f от\nакселерометра помогает проверить чувствительность к ускорению.'),
        ('Совмещение по времени','При сдвиге Δt наибольшее расхождение возникает на входе в поворот\nи выходе из него. На участке постоянного вращения оно исчезает.'),
        ('Что установлено в TWIG','На ROVER эффект времени выражен сильнее нелинейности. На Rosario\nсмещение времени почти не изменило оценку масштаба.')]):
        top=.624-i*.116
        txt(.055,top,l,12.4,navy,True);txt(.397,top,r,11.3,muted)
    txt(.055,.146,'Модели измерений и ограничения калибровки',10.7,muted)
    for x,label,url in [(.46,'OpenVINS','https://docs.openvins.com/propagation.html'),(.596,'Yang et al., T-RO','https://yangyulin.net/papers/2023_tro_full_calib.pdf'),(.784,'Analog Devices','https://www.analog.com/en/resources/technical-articles/gyro-mechanical-performance.html')]:
        txt(x,.146,label,10.7,blue,True).set_url(url)
    end('02-physics','Ось Y задана в системе камеры. Коэффициенты описывают наблюдаемую разность. Для калибровки гироскопа нужен независимый эталон вращения.')
def third():
    header(3,'Проверка времени   /   ROVER','Сигналы согласуются лучше, APE почти не меняется',
           'Сдвиг вправо по оси графика означает, что для того же интервала камеры берём более поздние измерения гироскопа.')
    legend([blue,teal],['Удержание последнего отсчёта','Линейная интерполяция'],.733)
    for j,n in enumerate(['park','garden']):
        ax=s.fig.add_axes([.106+.447*j,.382,.364,.26])
        data=read(n+'-clock.csv')
        for label,c in [('hold',blue),('linear',teal)]:
            use=[r for r in data if r['source']=='graph' and r['interp']==label]
            ax.plot([float(r['ms']) for r in use],[float(r['mae']) for r in use],color=c,lw=2,marker='o',ms=4)
        ax.set_title('ROVER '+n.capitalize(),pad=10,fontsize=13)
        ax.set_ylim(.086,.219);ax.set_xticks([-4,-2,0,2,4,6,8])
        grid(ax);ax.set_xlabel('Сдвиг, мс',labelpad=5)
        ax.set_ylabel('Средняя ошибка, °/с',labelpad=6)
    txt(.055,.269,'Откуда берутся 4,5 мс',13.5,navy,True)
    txt(.055,.221,'При удержании отсчёта минимум на проверенной сетке — около +4,5 мс, при интерполяции — около +2 мс. Разница близка\nк половине интервала IMU. Сдвиг +4,5 мс только в расчёте курса изменил APE на Park с 0,2922 до 0,2935 м, на Garden\nс 0,1861 до 0,1866 м. По этим данным оснований менять калибровку нет.',11.5,muted)
    end('03-time','На графиках показана ошибка прогноза разности угловых скоростей. Три проверки на следующих 20% времени после первых 40%, 60% и 80%.')
if __name__=='__main__':
    with PdfPages(folder/'twig-turn-physics.pdf') as pdf:
        s.pdf=pdf
        for render in [first,second,third]:render()
