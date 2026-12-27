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
    t(.954,'21–22.12.26',10,gray,x=.832)
    t(.909,title,20.5,navy,True)
    t(.043,'CPU    /    TWIG-VIO    /    KLT    /    ¹ UCity — фрагмент от 216 с',9,gray)
    t(.043,f'{i}    /    6',9,gray,x=.858)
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
def legend(y,items):
    for x,label,col in items:
        t(y,'■',11,col,x=x);t(y,label,10.6,navy,x=x+.024)
def rect(box,labels,values,cols,limit,decimals=3):
    ax=fig.add_axes(box);n=len(labels)
    for j,(v,col)in enumerate(zip(values,cols)):
        yp=np.arange(n)+(j-(len(values)-1)*.5)*(.76/len(values))
        ax.barh(yp,v,color=col,height=.64/len(values))
        for pos,x in zip(yp,v):ax.text(x+limit*.016,pos,fmt(x,decimals),fontsize=9.7,va='center',color=navy)
    ax.set_yticks(range(n),labels);ax.set_xticks([]);ax.set_xlim(0,limit);ax.invert_yaxis();ax.tick_params(length=0,pad=7)
def calm(ax):
    ax.set_axisbelow(True);ax.grid(axis='y',color='#dbe6ed');ax.tick_params(length=0,pad=6)
def metric(r):return np.array([float(x[r])for x in data])
data=read('locked_summary.csv')
with PdfPages('TWIG-drift.pdf')as doc:
    page(1,'Поправка курса снизила APE на трёх записях','Итог   /   Проверка на семи записях')
    t(.839,'Добавили к TWIG оценку расхождения с гироскопом. В повороте учитываем\nускорение машины. Если измерения отличаются от калибровочных, влияние\nпоправки уменьшается.')
    h(.73,'Среднеквадратичная ошибка положения, м')
    legend(.689,[(.067,'TWIG',gray),(.29,'TWIG с новой поправкой',green)])
    rect([.224,.263,.706,.397],names,[metric('base'),metric('final')],[gray,green],3.24)
    t(.231,'APE после совмещения без изменения масштаба. Среднее по восьми разбиениям\nтреков одной поездки. На Tree Tunnel ошибка снизилась на 9,3%, на Ponds —\nна 7,4%, на Sand — на 7,6%. На UCity она выросла на 0,13%.',10.9)
    t(.134,'На FoMo и Rosario новая поправка почти не влияла на результат. Перенос\nвыигрыша пока не подтверждён. Рабочая версия не менялась.',11.1,rust,True)
    finish()
    page(2,'На Sand мешало ускорение в повороте','Sand   /   Причина расхождения')
    t(.836,'При усреднении акселерометра ускорение автомобиля смещало оценку\nвертикали. Ошибка наклона попадала в проекцию вращения на вертикаль.\nОсобенно заметно это между 60-й и 80-й секундами.')
    for j,k in enumerate([512,576,632]):
        x=.067+.292*j
        ax=fig.add_axes([x,.59,.276,.143])
        ax.imshow(plt.imread(f'example/{k:05d}-0.png'),cmap='gray');ax.set_axis_off()
        t(.582,fmt(.12*k)+' с',10,gray,x=x+.093)
    h(.524,'Отклонение оценки вертикали от эталона, градусы')
    legend(.481,[(.067,'Среднее ускорение',rust),(.44,'С учётом изменения скорости',green)])
    rows=read('trace/sand-axis.csv');time=np.array([float(r['t'])for r in rows])
    ax=fig.add_axes([.12,.253,.79,.185]);calm(ax)
    ax.axvspan(60,80,color='#e7edf1')
    for k,color in [('orig_tilt',rust),('comp_tilt',green)]:ax.plot(time,[float(r[k])for r in rows],lw=1.6,color=color)
    ax.set_xlim(0,160);ax.set_xlabel('Время, с',color=gray,fontsize=10)
    t(.172,'За эти 20 с было 12 обновлений. Среднее отклонение снизилось с 8,78° до 1,55°.\nВ предыдущем опыте компенсация ускорения при неизменных визуальных\nпоправках уменьшила APE всей записи с 2,308 до 1,556 м. С фиксацией одного\nлишь масштаба оставалось 2,270 м.',10.9)
    finish()
    page(3,'Как получается оценка курса','Модель   /   Формулы')
    h(.833,'1    Уточняем вертикаль по изменению скорости')
    t(.786,r'$u\;=\;\mathrm{normalize}\left(\int_{t_0}^{t_1}R(t)f(t)\,dt - (v_1-v_0)\right)$',16.5)
    t(.708,'Акселерометр измеряет удельную силу f. Ориентация R переводит её в общую\nсистему координат. Вычитаем изменение скорости по траектории. Для снижения\nшума сравниваем средние на отрезках 0,5 с, разнесённых примерно на 6,5 с.',10.9)
    h(.593,'2    Уточняем поворот по изображениям')
    t(.548,'Сопоставляем SIFT между кадрами с интервалом в восемь шагов графа.\nПри заданном переносе глубина сдвигает проекцию вдоль линии. Поперечное\nотклонение помогает уточнить поворот. Для отбора дальних точек используем\nприближённую обратную глубину и границу 20 м.',10.9)
    h(.409,'3    Разделяем быструю и накопленную поправки')
    t(.36,r'$y_i=(\Delta\psi_{g,i}-\Delta\psi_{T,i})/\Delta t_i + c\,\omega_i$',15.3)
    t(.303,r'$\Theta_t=\sum_{i\leq t}m_i\,[y_i\,\Delta t_i + K_i(d_i-c\,\omega_i\,\Delta t_i)]-\hat I_t$',15.3)
    t(.235,'Индексы g и T обозначают гироскоп и TWIG. ω — угловая скорость, c —\nкалибровочная поправка масштаба гироскопа, d — визуальная поправка к углу.\nКоэффициент K получен из смеси двух нормальных распределений ошибок.\nВес m уменьшается при расхождении сигналов. Состояние I описывает часть\nсуммы, которую можно объяснить систематическим расхождением датчиков.',10.9)
    t(.1,'Веса подобраны на шести других записях M3ED. Прошлые позы сохраняются.',10.5,gray)
    finish()
    page(4,'Как отделить дрейф от разового выброса','Модель   /   Память')
    h(.832,'Гипотеза о расхождении двух оценок')
    t(.78,r'$y_i=b_i+k_i\omega_i+\epsilon_i,\qquad I_i=I_{i-1}+m_i\Delta t_i(b_i+k_i\omega_i)$',15.8)
    t(.705,'Постоянная часть b проявляется и на прямой. При повороте добавляется\nошибка, пропорциональная угловой скорости. Состояния b и k описывают\nразность показаний двух методов. В неё могут входить ошибки обоих.',11)
    t(.598,'Фильтр сравнивает постоянное смещение и 12 вариантов случайного блуждания\nс разной скоростью изменения. Каждое новое наблюдение меняет вес гипотез\nпо вероятности измеренного расхождения и уточняет накопленный вклад I.',11)
    h(.479,'Реакция на скачок на Sand, APE в метрах')
    rect([.323,.259,.592,.19],['TWIG','Без пересмотра','С пересмотром'],[[1.625793,float(next(r['ape']for r in read('blind.csv')if r['route']=='sand'and float(r['bias'])==.05)),float(next(r['ape']for r in read('memory.csv')if r['route']=='sand'and r['model']=='full'and float(r['bias'])==.05))]],[ [gray,rust,green] ],3.96)
    t(.213,'После первой трети поездки к одной оси гироскопа добавили +0,05°/с. Изменяли\nтолько вход дополнительного модуля. Выход основного TWIG оставался тем же.\nПроверка проведена на одном разбиении треков.',10.9)
    t(.109,'При плавном нарастании смещения до +0,1°/с на Ponds APE выросла на 6,4%\nотносительно TWIG. Устойчивость ко всем ошибкам IMU не подтверждена.',10.6,gray)
    finish()
    page(5,'Что даёт поправка по изображениям','Контроль   /   Вклад изображений')
    t(.839,'Сравнили два варианта с одинаковыми кадрами и весами доверия. В контроле\nобнулили только слагаемое K·(d − cωΔt). Поиск соответствий и проверка\nкачества остались в обоих вариантах.')
    h(.725,'Ошибка положения на M3ED, м')
    legend(.677,[(.067,'Без визуального слагаемого',gray),(.52,'С визуальным слагаемым',green)])
    rect([.224,.387,.706,.26],names[:4],[metric('gyro')[:4],metric('final')[:4]],[gray,green],3.08)
    t(.347,'На Sand визуальное слагаемое снизило APE на 13,8% относительно контроля,\nна Ponds — на 2,6%. На Tree Tunnel оно ухудшило результат на 0,6%. Там\nосновной выигрыш уже давал вариант с гироскопом и проверкой качества.')
    h(.231,'Насколько важен момент поправки?')
    t(.191,'Циклически сдвигали во времени знаковые визуальные поправки, сохраняя\nпоследовательность весов. На Sand 8 из 39 сдвигов дали меньшую APE, чем\nпоправка на своём кадре, на Ponds — 36 из 39. На каждом маршруте проверили\nодно разбиение треков. Сдвиги зависимы. Уверенно приписать выигрыш\nправильной привязке к отдельным кадрам пока нельзя.',10.9)
    finish()
    page(6,'Почему рано менять рабочую версию','Проверка устойчивости   /   CPU')
    h(.835,'Изменение APE при сдвиге ключевых кадров, %')
    t(.793,'Те же поездки и одно разбиение треков. Меняем только начальный кадр\nпоследовательности обновлений. Отрицательные значения означают улучшение.',10.8)
    ax=fig.add_axes([.225,.507,.668,.194]);ax.axvline(0,color=gray,lw=1)
    for i,n in enumerate(ROUTES):
        x=[float(r['pct'])for r in read('locked.csv')if r['route']==n and float(r['start'])==0 and int(r['seed'])==421 and r['model']!='control']
        assert len(x)==8
        ax.plot([min(x),max(x)],[i,i],color='#c8d7e1',lw=3)
        ax.scatter(x,[i]*8,color=[green if v<0 else rust for v in x],s=28,zorder=3)
    ax.set_yticks(range(4),names[:4]);ax.invert_yaxis();ax.set_ylim(3.55,-.55);ax.set_xlim(-13,16)
    ax.set_xticks([-10,-5,0,5,10,15]);ax.tick_params(length=0,pad=6)
    t(.451,'На Sand результат меняется от −9,7% до +14,6%. При четырёх перекрывающихся\nпоследовательностях обе проверенные фазы дали выигрыш на трёх лесных\nзаписях. Для этого нужно обрабатывать вчетверо больше пар изображений.',10.9)
    t(.35,'При старте с 25%, 50% и 75% записи пересчитали 21 отрезок. Среднее изменение\nAPE составило −0,07%. Худший случай — рост на 4,3% на Ponds при старте\nс четверти записи. Граф до модуля курса использовался из сохранённого прогона.',10.9)
    h(.239,'Стоимость новой ветки')
    t(.199,'На Mac ARM64 обработка ключевого кадра в среднем заняла 58,1 мс, остальных\nшагов — 0,028 мс. Среднее по 4 958 шагам M3ED составило 7,31 мс. Время\nвключает поиск и сопоставление SIFT, без чтения файлов и исходного TWIG.\nНа бортовом компьютере Scout замеров пока нет.',10.9)
    t(.091,'Следующая проверка — новые маршруты с непрерывной выдачей поз.',10.7,green,True)
    finish()
