"""Generate the Russian results note from the paired published trajectories."""
from common import *
import style as s
from style import plt,navy,teal,muted,blue,light,gold,red,sky,fmt,txt,PdfPages,Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter
import sys
final='--final' in sys.argv
folder=root/('article' if final else 'progress')
folder.mkdir(exist_ok=True)
name='TWIG-VIO-velocity.pdf' if final else 'TWIG-VIO-progress.pdf'
u=read('frozen.csv');labels=['M3ED\nTree Tunnel','FoMo\nзима','FoMo\nлето','Rosario\n03','ROVER\nPark','ROVER\nGarden']
names=['Tree Tunnel','FoMo · зима','FoMo · лето','Rosario','Park','Garden']
def values(tag,metric='ape',variant='main',data=u):
    return np.array([float(next(r for r in data if r['ds']==n and r['variant']==variant and r['model']==tag)[metric]) for n in routes])
def page(num,section,title,sub):
    s.fig=plt.figure(figsize=(13,8.2),facecolor='white')
    txt(.054,.951,'TWIG-VIO     /     '+section.upper(),10,blue,True)
    txt(.946,.951,('17–18.12.2026' if final else 'ПРОМЕЖУТОЧНЫЙ ОТЧЁТ   ·   17.12.2026')+'     /     '+str(num).zfill(2),9.5,muted,False,'right')
    txt(.054,.898,title,23,navy,True)
    txt(.055,.823,sub,12.5,muted)
def end(note):
    s.fig.add_artist(Line2D([.055,.946],[.092,.092],transform=s.fig.transFigure,lw=1,color=light))
    txt(.055,.073,note,9.5,muted)
    s.fig.savefig(folder/f'{len(plt.get_fignums())}-{pdf.get_pagecount()+1:02d}.svg')
    pdf.savefig(s.fig);plt.close(s.fig)
def axes(box,ygrid=True):
    ax=s.fig.add_axes(box);ax.set_axisbelow(True)
    ax.grid(axis='y' if ygrid else 'x',color=light)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:('%g'%x).replace('.',',')))
    return ax
def bars(box,idx,sets,title,digits=3):
    ax=axes(box);pos=np.arange(len(idx))
    top=max(np.max(z[idx]) for _,_,z in sets)
    for j,(label,c,z) in enumerate(sets):
        offset=(j-.5*(len(sets)-1))*.76/len(sets)
        ax.bar(pos+offset,z[idx],width=.705/len(sets),color=c,label=label)
        for x,val in zip(pos+offset,z[idx]):ax.text(x,val+(.025+.06*j*(len(idx)==4))*top,fmt(val,digits),color=c,weight='bold',ha='center',size=9.4 if len(idx)==4 else 10)
    ax.set_xticks(pos,[labels[i] for i in idx],size=10)
    ax.set_ylim(0,top*1.18);ax.set_title(title,loc='left',size=12,pad=11)
    ax.tick_params(axis='y',labelsize=9)
def legend(sets,x=.055,y=.757,step=.20):
    for j,(k,c,_) in enumerate(sets):
        a=x+step*j
        s.fig.add_artist(Line2D([a,a+.018],[y-.01]*2,transform=s.fig.transFigure,lw=5,color=c))
        txt(a+.025,y,k,10.5,c,True)
def trajectories(n,box,title):
    a=load(n);ax=axes(box)
    for k,color,title2 in [('current',blue,'База'),('joint',teal,'Новое окно')]:
        with np.load(root/'frozen'/f'{n}-main-{k}.npz') as z:t,e,_=delta(a,z['p'])
        ax.plot(t,norm(e),color=color,lw=1.5,label=title2)
    ax.set_xlim(0,t[-1]);ax.set_ylim(bottom=0);ax.set_xlabel('Время от первой пары, с',size=10)
    ax.set_title(title,loc='left',size=12,pad=10);ax.tick_params(labelsize=9)
def call(x,y,head,body):
    txt(x,y,head,13,teal,True)
    txt(x,y-.05,body,11,navy)
def overview():
    page(1,'Повтор на CPU · шесть записей','APE снизилась на 15% на Tree Tunnel и на 19% на FoMo зимой',
         'Одна настройка для шести маршрутов. Сравнение по опубликованным позам с той же калибровкой и теми же треками.')
    sets=[('balanced-turn-check',blue,values('current')),('balanced-velocity',teal,values('joint'))]
    legend(sets,step=.245)
    bars([.088,.30,.39,.353],[0,1],sets,'APE, м   ↓')
    bars([.555,.30,.39,.353],[2,3,4,5],sets,'APE, м   ↓')
    txt(.055,.192,'На летнем FoMo выигрыш составил 2,5 см. На Rosario и Park разница до 2 мм. На Garden ошибка выросла на 0,7 мм.',11.3,navy,True)
    txt(.055,.147,'Для каждого запуска совмещаем траектории одним поворотом и переносом. Масштаб при оценке фиксирован.',10.7,muted)
    end('APE — среднеквадратичное расстояние до эталона. Использованы 100 точек за выбор, 4 итерации CoTracker3 и опора с отставанием 14 кадров.')
def local_errors():
    page(2,'Траектория во времени','Где меняется ошибка положения','Для каждого момента измеряем расстояние до эталонной позиции после совмещения всей траектории.')
    legend([('Исходный профиль',blue,0),('Новое окно',teal,0)],step=.232)
    trajectories('m3ed',[.088,.34,.391,.335],'M3ED · Tree Tunnel, м')
    trajectories('winter',[.553,.34,.391,.335],'FoMo · зима, м')
    call(.055,.224,'Tree Tunnel','За 10 с поперечная ошибка перемещения снизилась\nс 1,19 до 0,96 м. В неё входит отклонение по высоте.')
    call(.525,.224,'FoMo зимой','Средняя ошибка длины перемещения за 10 с\nснизилась с 21,5 до 16,6 см.')
    end('Длина перемещения — расстояние между точками в начале и конце отрезка. Поперечная ошибка рассчитана поперёк эталонного перемещения.')
def grav():
    page(3,'Вертикаль','Когда помогает акселерометр','При разгоне часть показаний вызвана движением. Вычитаем изменение скорости, оценённое по визуальным позам.')
    ct=read('controls.csv')
    sets=[('Без акселерометра¹',gold,values('no_acc',data=ct)),('Исходный профиль',blue,values('current')),('Новая вертикаль',teal,values('vertical'))]
    legend(sets,step=.235)
    bars([.084,.34,.399,.323],[4,5],sets,'ROVER · APE, м   ↓')
    txt(.53,.674,'Оценка направления вверх',13,teal,True)
    txt(.53,.604,r'$u = \mathrm{unit}\left[\int R(t)\, f_m(t)\,dt - \Delta v_{\mathrm{vis}}\right]$',17,navy)
    txt(.53,.49,'R переводит показания в мировые координаты.\nВеличина fₘ — удельная сила от акселерометра.\nСкорость усредняем на концах интервала.',11,navy)
    txt(.53,.333,'На малой скорости используем начальную вертикаль.\nПри быстром движении гироскоп помогает перенести\nоценку к моменту текущего кадра.',11,navy)
    txt(.055,.169,'На Tree Tunnel снятие ограничения по скорости увеличивало APE с 1,52 до 2,28 м. С новой оценкой вертикали получили 1,40 м.',10.9,navy,True)
    end('¹ Контроль отключает вклад акселерометра после графа и фиксирует ось в модуле наклона. Визуальный граф, глубина и показания гироскопа сохранены.')
def window_page():
    page(4,'Совместная оптимизация','Что оцениваем за три секунды','В каждом пакете из двух шагов уточняем поворот, среднюю скорость и длину перемещения.')
    for j,(title,line) in enumerate([('Визуальные точки','Шаг и его разброс'),('Показания IMU','Поворот и ускорение'),('Общее окно','Согласованные шаги'),('Текущая поза','Положение и поворот')]):
        x=.055+j*.233
        s.fig.add_artist(FancyBboxPatch((x,.61),.194,.127,boxstyle='round,pad=.005,rounding_size=.013',transform=s.fig.transFigure,facecolor='#edf6f6' if j>=2 else '#eef4f9',edgecolor='none'))
        txt(x+.097,.709,title,11.4,teal if j>=2 else blue,True,'center');txt(x+.097,.652,line,9.8,navy,False,'center')
        if j==0:txt(x+.214,.703,'+',20,muted,True,'center')
        if j in (1,2):txt(x+.214,.707,'→',21,muted,False,'center')
    txt(.055,.535,r'$E = \sum_i (E_{\mathrm{pose},i} + E_{\mathrm{step},i}) + \sum_i (E_{\mathrm{gyro},i} + E_{\mathrm{acc},i}) + E_{\mathrm{bias}}$',18,navy)
    call(.055,.42,'Согласование с камерой','Первое слагаемое ограничивает поправки поворота\nи масштаба по неопределённости пакета. Второе\nсвязывает скорость с пройденным расстоянием.')
    call(.526,.42,'Согласование с IMU','Гироскоп задаёт изменение ориентации. Интеграл\nудельной силы после вычитания гравитации даёт\nизменение скорости. Смещения датчиков ограничены.')
    txt(.055,.201,'Новые измерения уточняют вклад четырёх предыдущих пакетов в текущую позу. Уже выданные позы сохраняются.',11.3,navy,True)
    txt(.055,.155,'Вектор вертикали и смещения датчиков общие для окна. Смещения вычисляются заново в каждом окне.',10.8,muted)
    end('На выходе используется поправка поворота до 0,02 рад и относительное изменение длины шага до 10%. Новых кадров для публикации не ждём.')
def uncertainty():
    page(5,'Вклад визуальных измерений','На зимнем FoMo важнее всего вес длины шага','Все варианты используют новую вертикаль и одинаковую длительность окна. Меняется только модель неопределённости.')
    items=[('Постоянные веса','fixed',blue),('Меняем вес поворота','angle',sky),('Меняем вес шага','isotropic',teal),('Полная модель','joint',teal)]
    ax=axes([.25,.329,.32,.373],False)
    for i,(l,k,c) in enumerate(items):
        val=values(k)[1];ax.barh(3-i,val,height=.59,color=c)
        ax.text(val+.014,3-i,fmt(val),va='center',weight='bold',color=c,fontsize=10)
    ax.set_yticks(range(4),[r[0] for r in items[::-1]],size=10)
    ax.set_xlim(0,.92);ax.set_xlabel('APE, м   ↓',size=10);ax.xaxis.set_major_formatter(FuncFormatter(lambda x,p:fmt(x,1)))
    txt(.609,.707,'Откуда берётся вес',13,teal,True)
    txt(.609,.644,'Берём разброс поправки масштаба\nиз матрицы задачи по соответствиям\nточек и гироскопу.',11,navy)
    txt(.609,.489,r'$\sigma_s = 0{,}03\,\mathrm{clip}\!\left(\frac{\sigma_{rel}}{0{,}012},\ 0{,}5,\ 2\right)^2$',14.6,navy)
    txt(.609,.384,'При большем разбросе шаг можно\nизменить сильнее. Границы 0,75–12%\nи степень 2 выбраны в экспериментах.',11,navy)
    txt(.055,.186,'С весом шага из более раннего пакета APE выросла с 0,625 до 0,754 м. В этом сравнении вес поворота постоянный.',11,navy,True)
    end('Оценка относится к пакету движений по KLT-соответствиям. Вероятность правильности отдельного трека CoTracker3 здесь не измерялась.')
def cpu():
    page(6,'Повторяемость и затраты','Дополнительная обработка занимает около 0,29 мс на кадр','Время участка от сохранённых выходов визуального графа до публикации позы. По три повтора с 100 и 121 точкой.')
    data=read('stream3.csv')
    def med(k):return np.array([np.median([float(x['ms_per_frame']) for x in data if x['profile']==k and x['ds']==n]) for n in routes])
    sets=[('Исходный профиль',blue,med('balanced-turn-check')),('Новое окно',teal,med('balanced-velocity'))]
    legend(sets,step=.235)
    bars([.084,.318,.861,.338],list(range(6)),sets,'Медиана времени на CPU, мс на кадр   ↓',2)
    txt(.055,.207,'На 12 входах координаты потоковой и контрольной версий совпали с точностью лучше 10⁻⁸ м.',10.9,navy,True)
    txt(.055,.153,'Время нейросетевого трекинга, стереоглубины и графа в эти числа не входит. Полный прогон на GPU показан на стр. 10.',10.5,muted)
    end('Balanced-observer добавляет около 0,14 мс. Все новые профили включаются явно. Пройдено 205 тестов tools/native_joint.')
def assemble():
    global pdf
    with PdfPages(folder/name,metadata={'Title':'TWIG-VIO · вертикаль и скорость','Author':'TWIG-VIO'}) as pdf:
        overview();local_errors();grav();window_page();uncertainty();cpu()
        from profiles_note import pages as more
        more(page,end,call,bars,legend,axes,values,labels)
        if final:
            from closing import pages
            pages(page,end,call,bars,legend,axes)
if __name__=='__main__':assemble()
