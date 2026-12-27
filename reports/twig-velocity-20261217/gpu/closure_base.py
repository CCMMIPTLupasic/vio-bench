"""Standalone evidence pages. All curves use linked saved measurements."""
import style as s
from style import plt,navy,teal,muted,blue,light,gold,red,sky,fmt,txt,PdfPages,Line2D
from common import *
names=['Tree Tunnel','FoMo · зима','FoMo · лето','Rosario','Park','Garden','Grass01','Grass02','Rough Road','Sand','Ponds','UCity']
all_routes=routes+['grass1','grass2','rough','sand','ponds','city']
def table(name):return read('gpu/'+name+'.csv')
def vec(rows,key='ape',**kw):
    d={r['ds']:float(r[key]) for r in rows if all(r.get(k)==v for k,v in kw.items())}
    return np.array([d.get(n,np.nan) for n in all_routes])
def grouped(axes,box,idx,groups,title,digits=2):
    ax=axes(box)
    x=np.arange(len(idx));top=max(m[idx].max() for _,_,m in groups)
    for k,(label,col,m) in enumerate(groups):
        xi=x+.8/len(groups)*(k-.5*(len(groups)-1))
        ax.bar(xi,m[idx],width=.73/len(groups),color=col)
        for t,val in zip(xi,m[idx]):
            ax.text(t,val+.026*top,fmt(val,digits),color=col,ha='center',size=9.5,weight='bold')
    ax.set_xticks(x,[names[i] for i in idx],size=10)
    ax.set_title(title,loc='left',size=12,pad=12)
    ax.tick_params(axis='y',labelsize=9)
    ax.set_ylim(0,top*1.17)
def pages(page,end,call,bars,legend,axes):
    data=table('gpu')
    def live(k,metric='ape'):return vec(data,metric,profile=k,mode='max')
    base=live('turn-check');new=live('observer');v=live('velocity')
    sets=[('Turn-check',blue,base),('Velocity',sky,v),('Observer',teal,new)]
    page(9,'Перенос на другие записи','Новые профили на трёх RGB-D и трёх стереозаписях','Параметры обоих профилей зафиксировали на первых шести записях. Здесь использовали те же настройки.')
    legend(sets,step=.205)
    grouped(axes,[.083,.328,.405,.326],[6,7,8],sets,'M3DGR · готовая глубина · APE, м')
    grouped(axes,[.549,.328,.395,.326],[9,10,11],sets,'M3ED · стереоглубина · APE, м')
    txt(.055,.218,'На Grass01 снижение APE составило 39%. На Rough Road дополнительный фильтр наклона уступил Velocity на 4 см.',10.9,navy,True)
    txt(.055,.160,'Для M3ED сохраняли поправку диспаратности +1,5 пикселя. У UCity своя калибровка. Плечо антенны M3DGR принято нулевым.',10.5,muted)
    end('В этих сериях работали SuperPoint, CoTracker3 и граф. Ранее команда использовала эти же маршруты в других экспериментах.')
    page(10,'Скорость полного конвейера','Хватает ли пропускной способности для всех кадров','NVIDIA GeForce RTX 5060 Ti. Время от начала чтения первого кадра до завершения последней позы, без загрузки модели.')
    fps=live('observer','fps');hz=live('observer','input_hz')
    groups=[('Частота записи',blue,hz),('Пропускная способность Observer',teal,fps)]
    legend(groups,step=.245)
    ax=axes([.084,.317,.86,.35])
    for i,(_,c,x) in enumerate(groups):
        p=np.arange(12)+(i-.5)*.37
        ax.bar(p,x,color=c,width=.345)
        if i:
            for j,k in zip(p,x):ax.text(j,k+.35,fmt(k,1),ha='center',size=9.5,weight='bold',color=c)
    ax.set_ylim(0,18);ax.set_ylabel('Кадры в секунду')
    ax.set_xticks(range(12),['Tunnel','FoMo\nзима','FoMo\nлето','Rosario','Park','Garden','Grass01','Grass02','Rough\nRoad','Sand','Ponds','UCity'],size=9.4)
    t=live('observer','peak_mib');u=live('observer','reserved_mib')
    txt(.055,.204,f'Пик памяти тензоров PyTorch составил {min(t):.0f}–{max(t):.0f} МиБ. С учётом резерва аллокатора — до {max(u):.0f} МиБ.',11,navy,True)
    txt(.055,.151,'В замер входят трекинг, работа с глубиной и обе стадии оценки позы. Контекст CUDA и память других библиотек в счётчик PyTorch не входят.',10.3,muted)
    end('Один запуск на профиль и маршрут без ограничения скорости. Запас пропускной способности сам по себе не определяет задержку выдачи позы.')
    page(11,'Задержка публикации','Когда робот получает позу','В отдельном прогоне кадры поступали по часам камеры. Для 95% сообщений задержка не превышала высоту столбца.')
    a=table('latency')
    groups=[('Подтверждённая поза',blue,vec(a,'p95')),('Прогноз по IMU и скорости',teal,vec(a,'p95_prediction'))]
    grouped(axes,[.085,.325,.392,.342],list(range(6)),groups[:1],'Подтверждение · мс',0)
    grouped(axes,[.555,.325,.39,.342],list(range(6)),groups[1:],'Прогноз · мс',2)
    for ax in s.fig.axes:ax.set_xticks(range(6),['Tunnel','FoMo\nзима','FoMo\nлето','Rosario','Park','Garden'],size=9.4)
    txt(.055,.207,'На Tree Tunnel APE прогноза составила 1,316 м против 1,278 м после подтверждения на тех же метках. В начале нет 34 поз.',10.8,navy,True)
    txt(.055,.149,'Максимум в очереди составил 4 кадра. После первого прогноза пропущена одна выдача на зимнем FoMo. Все подтверждения на FoMo получены.',10.2,muted)
    end('Время до первой подтверждённой позы на Tree Tunnel — 4,22 с. Прогноз использует последнюю оценку скорости и гироскоп до текущей метки.')
    page(12,'Роль акселерометра','Как отличить пользу измерения от сглаживания скорости','Сохраняем одну оценку вертикали. В окне скорости меняем только вклад удельной силы. Меньшая APE лучше.')
    a=table('force')
    sets=[('Без фактора ускорения',blue,vec(a,model='no_force')),('Постоянная сила в окне',gold,vec(a,model='const_force')),('Измерения IMU',teal,vec(a,model='observer'))]
    legend(sets,step=.302)
    grouped(axes,[.084,.336,.396,.32],[9,10],sets,'M3ED · APE, м')
    grouped(axes,[.55,.336,.39,.32],[6,8],sets,'M3DGR · APE, м')
    call(.055,.242,'Sand и Ponds','При сглаживании теряется информация об ускорении.\nЗапаздывание IMU на пакет тоже ухудшает результат.')
    call(.526,.242,'Grass01 и Rough Road','Связь соседних скоростей помогает. Постоянная сила\nв окне даёт меньшую ошибку, чем реальные отсчёты.')
    end('В контроле меняем правую часть линейной системы, сохраняя исходные производные по углу и смещениям. Пакет охватывает два шага.')
    page(13,'Вклад визуальных оценок','Насколько важны веса длины шага и поворота','Сравнение на одних и тех же входах Observer. Вариант с постоянным весом шага сохраняет адаптацию угла.')
    c=table('contrast')
    sets=[('Постоянный вес шага',blue,vec(c,model='fixed_length')),('Постоянный вес угла¹',gold,vec(c,model='fixed_angle')),('Оба веса меняются',teal,vec(c,model='observer'))]
    legend(sets,step=.297)
    grouped(axes,[.085,.325,.396,.328],[1,2],sets,'FoMo · APE, м',3)
    grouped(axes,[.55,.325,.394,.328],[6,7,8],sets,'M3DGR · APE, м')
    txt(.055,.201,'На Grass01 при постоянном весе шага APE выросла с 1,49 до 2,19 м. Постоянный вес угла дал 1,45 м.',11,navy,True)
    txt(.055,.151,'По этим опытам главный выигрыш связан с оценкой надёжности длины шага. Вклад адаптивного веса угла зависит от маршрута.',10.6,muted)
    end('¹ Для угла использовали одинаковую дисперсию по всем осям и убрали корреляции со шкалой. Дисперсия длины шага продолжает меняться.')
    page(14,'Проверки с помехами','В 84% парных испытаний APE у Observer ниже исходной','Сравнение с Turn-check на 6 записях. Для каждой помехи взяли 64 реализации и 2 варианта графа на тех же кадрах.')
    out=table('observer-pairs')
    assert len(out)==7680
    mapping={'acc':'Смещение акселерометра','noise':'Шум координат точек','patch':'Смещение группы точек','vibration':'Вибрация','mixed':'Несколько помех сразу','gyro_residual':'Смещение гироскопа','clock':'Сдвиг времени IMU','burst':'Потеря точек на отрезке','drop':'Выпадение зон кадра','drift':'Изменение глубины'}
    ax=axes([.249,.217,.289,.494],False)
    for i,(tag,label) in enumerate(mapping.items()):
        g=np.mean([float(r['ogain']) for r in out if r['case']==tag])
        ax.barh(9-i,g,height=.59,color=teal)
        ax.text(g+.16,9-i,fmt(g,1),va='center',color=teal,size=9.6,weight='bold')
    ax.set_yticks(range(10),list(mapping.values())[::-1],size=9.6)
    ax.set_xlim(0,11.5);ax.set_xlabel('Среднее снижение APE, %',size=10);ax.tick_params(axis='x',labelsize=9)
    call(.59,.686,'Как считали','Одинаковую помеху подавали в обе версии.\nДля каждой пары считали относительное\nснижение APE, затем усредняли проценты.')
    call(.59,.455,'Граница эксперимента','Меняли данные KLT и IMU после графа.\nОшибки, которые появились бы в самом\nграфе, здесь не воспроизводятся.')
    txt(.59,.224,'Среднее снижение по 7 680 парам — 8,5%.',11.1,navy,True)
    end('В 6 468 парах APE стала меньше. Все повторы основаны на тех же поездках и зависимы. По ним нельзя оценить долю побед на новых маршрутах.')
    page(15,'Старт посреди маршрута','Как влияет накопленная история','Для каждого отрезка отдельно совмещали траекторию с эталоном. Положительные значения означают снижение APE у Observer.')
    a=table('intervals')
    def avg(sec,key):
        return np.array([np.mean([float(r[key]) for r in a if r['ds']==n and r['seconds']==str(sec)]) for n in routes])
    cols=[('Непрерывная обработка',teal,'gain'),('Сброс наклона и окна скорости',sky,'warm_gain'),('Сброс всей обработки после графа',blue,'cold_gain')]
    legend(cols,step=.29)
    for sec,left in ((45,.082),(90,.555)):
        ax=axes([left,.33,.396,.33])
        for i,(_,col,field) in enumerate(cols):
            y=avg(sec,field)
            ax.bar(np.arange(6)+(i-1)*.251,y,color=col,width=.233)
        ax.axhline(0,color=navy,lw=.7)
        ax.set_xticks(range(6),['Tunnel','FoMo\nзима','FoMo\nлето','Rosario','Park','Garden'],size=9.4)
        ax.set_ylim(-7.3,15.2)
        ax.set_title('Окна по '+str(sec)+' с · снижение APE, %',loc='left',size=11.8,pad=10)
        ax.tick_params(axis='y',labelsize=9)
    txt(.055,.218,'При равном весе маршрутов выигрыш на 90 с сократился с 5,9% до 3,2% после полного сброса. На Rosario APE выросла на 6%.',10.7,navy,True)
    txt(.055,.153,'Если усреднять сами окна по 90 с, получим +1,15% и −0,59%. На Park и Garden приходится 242 из 322 таких окон.',10.7,muted)
    end('Шаг между стартами — 5 с. Измерения зависимы. Из 752 перекрывающихся отрезков каждый проверен с двумя вариантами сброса и без сброса.')
    page(16,'Согласованная ошибка глубины','Когда все точки ошибаются в одну сторону','Меняли глубину всех опор KLT или трети опор в одной части кадра на ±3%. Визуальный граф сохраняли.')
    cases=table('coherent-events')
    def medians(events,k,m,field='sensitivity'):
        vals=[]
        for sec in (1,4,12,30):
            obs=[abs(float(r[field])) for r in events if r['model']==m and r['case']==k and float(r['seconds'])==sec and np.isfinite(float(r['sensitivity']))]
            vals.append(np.nanmedian(obs))
        return np.array(vals)
    def duration_plot(groups,box,title):
        ax=axes(box)
        for k,(_,col,vals) in enumerate(groups):
            pos=np.arange(4)+(k-.5*(len(groups)-1))*.36
            ax.bar(pos,vals,color=col,width=.333)
            for x,h in zip(pos,vals):ax.text(x,h+.035,fmt(h,2),ha='center',color=col,size=10,weight='bold')
        ax.set_xticks(np.arange(4),['1 с','4 с','12 с','30 с'],size=10)
        ax.tick_params(axis='y',labelsize=9)
        ax.set_ylim(0,1.22*max(1.,max(max(v) for _,_,v in groups)))
        ax.set_title(title,loc='left',size=12,pad=11)
    styles=[('Все опоры',gold,'whole'),('Треть кадра по числу опор',teal,'patch')]
    legend(styles,step=.25)
    for left,key,title in [(.082,'sensitivity','Чувствительность длины пути'),(.552,'noise_ratio','Оценка шума масштаба к исходной')]:
        duration_plot([(name,c,medians(cases,tag,'observer',key)) for name,c,tag in styles],[left,.333,.39,.322],title)
    txt(.055,.218,'Коэффициент 1 означает, что при сдвиге глубины на 3% длина пути меняется примерно на те же 3%.',11.1,navy,True)
    txt(.055,.155,'При общей ошибке разброс между точками почти не растёт. Оценка неопределённости пропускает такое смещение.',10.8,muted)
    end('Observer. Медианы по интервалам с движением более 0,5 м. Длину измеряли до публикации и учитывали ещё четыре пакета после возмущения.')
    page(17,'Плавность масштаба','Continuity ограничивает скачки между соседними пакетами','К решению Observer добавили одну связь. Она сопоставляет изменение длины после уточнения движения с исходным графом.')
    txt(.055,.724,'Два измерения в пакете i',13,teal,True)
    txt(.055,.659,r'$x_i=\ln g_i,\qquad y_i=\ln(\ell_i^{\rm refined}/\ell_i^{\rm graph}),\qquad m_i=(x_i+y_i)/2$',17,navy)
    txt(.055,.573,'g — оценка масштаба по KLT и гироскопу. ℓ — расстояние между началом и концом пакета до и после уточнения.',10.6,muted)
    txt(.055,.494,'Добавка к функции потерь',13,teal,True)
    txt(.055,.422,r'$E_{ij}=\frac{[(s_j-s_i)+(m_j-m_i)]^2}{0{,}015^2+(x_j-x_i)^2}$',20,navy)
    txt(.524,.437,'s — поправка логарифма масштаба в окне скорости.\nЧем сильнее скачок самого g, тем слабее связь.\nПостоянное смещение в разностях сокращается.',11.1,navy)
    part=table('link-pairs')
    gain=np.array([float(r['change']) for r in part])
    txt(.055,.226,'В '+str(int((gain>0).sum()))+' из '+str(len(gain))+' пар с помехами Continuity улучшил APE относительно Observer.',11.5,navy,True)
    txt(.055,.159,'Среднее дополнительное снижение APE — '+fmt(gain.mean(),2)+'%. Все параметры общие. Коэффициент 0,015 выбран на этих же данных.',10.6,muted)
    end('Требуются две доступные ковариации и две исходные хорды длиннее 5 см. Для x и y используем ограничение от −0,25 до +0,25.')
    page(18,'Проверка ограничения','Насколько плавность защищает от общей ошибки глубины','В каждой паре сравниваем Observer и Continuity при одинаковых возмущениях всех опор. Сдвиг задаётся в обе стороны.')
    q=table('linkwhole-events')
    sets=[('Observer',blue,medians(q,'whole','observer')),('Continuity',teal,medians(q,'whole','continuity'))]
    legend(sets,step=.21)
    duration_plot(sets,[.084,.326,.398,.334],'Чувствительность длины пути')
    call(.548,.662,'Что измеряем','Берём разность пройденных расстояний при\nсдвигах глубины +3% и −3%. Делим на 6%\nдлины без возмущения.')
    call(.548,.446,'Что ограничивает метод','Если все точки стабильно дают одинаковую\nошибку, для исправления масштаба нужна\nнезависимая информация.')
    txt(.055,.19,'Длительное смещение сохраняется. Улучшение APE на реальных записях не доказывает устойчивость к ошибке калибровки.',10.65,navy,True)
    end('Шесть записей, два варианта графа, 24 момента начала и четыре длительности. Из расчёта чувствительности исключены отрезки короче 0,5 м.')
    page(19,'Эталонные траектории','Два пика на M3DGR требуют осторожной интерпретации','В основной APE сохранены все пары. Вне спорных интервалов использовали то же совмещение с эталоном.')
    rr=table('reference')
    def grass_values(model,k):return np.array([float(next(r for r in rr if r['route']==n and r['model']==model)[k]) for n in ('grass1','grass2')])
    legend([('Полный маршрут',blue,0),('Вне интервала',teal,0)],step=.257)
    for j,left in enumerate([.086,.558]):
        ax=axes([left,.33,.386,.327])
        for k,(metric,color) in enumerate([('ape',blue),('outside_same_fit',teal)]):
            p=np.arange(2)+.36*(k-.5)
            val=[grass_values(m,metric)[j] for m in ['turn-check','continuity']]
            ax.bar(p,val,color=color,width=.334)
            for x,vv in zip(p,val):ax.text(x,vv+.016*(3 if j==0 else 1),fmt(vv,3),color=color,size=10,ha='center',weight='bold')
        ax.set_ylim(0,3 if j==0 else .95)
        ax.set_xticks([0,1],['Turn-check','Continuity'])
        ax.set_title(('Grass01' if j==0 else 'Grass02')+' · APE, м',loc='left',size=12,pad=10)
    call(.055,.249,'Grass01  /  03:23–03:37','На развороте эталон похож на линейную интерполяцию.\nОриентация по гироскопу изменилась на 162°.')
    call(.527,.249,'Grass02  /  01:49–01:55','Эталонная высота за 0,2 с упала на 1,88 м.\nЧерез шесть секунд она выросла на 2,02 м.')
    end('На эти интервалы приходится около 31% суммы квадратов ошибок Continuity в каждом заезде. Кадры и траектории есть в Grass01-Grass02.pdf.')
    all_live=data+table('link-gpu')
    link=vec(all_live,profile='continuity',mode='max')
    assert np.isfinite(link).all()
    horizons=table('horizons')
    page(20,'Длина и направление','На отрезках по 10 секунд длина стала точнее','Сравниваем Observer с Turn-check на полных GPU-прогонах. Положительные значения означают снижение ошибки.')
    motion=[('Ошибка длины хорды',teal,'step10'),('Ошибка вектора перемещения',blue,'vector10')]
    legend(motion,step=.30)
    ax=axes([.085,.325,.85,.348])
    def labels12(ax):
        ax.set_xticks(np.arange(12),['Tree\nTunnel','FoMo\nзима','FoMo\nлето','Rosario','Park','Garden','Grass01','Grass02','Rough\nRoad','Sand','Ponds','UCity'],size=9.4)
    for i,(_,col,measure) in enumerate(motion):
        d=100*(1-vec(horizons,measure,model='observer')/vec(horizons,measure,model='turn-check'))
        ax.bar(np.arange(12)+.36*(i-.5),d,width=.335,color=col)
    labels12(ax);ax.axhline(0,color=navy,lw=.7)
    ax.tick_params(axis='y',labelsize=9);ax.set_ylabel('Снижение ошибки, %',size=10)
    txt(.055,.218,'Ошибка длины снизилась на всех 12 записях, в среднем на 9,3%. Ошибка вектора снизилась на 9 из 12, в среднем на 5,9%.',10.7,navy,True)
    txt(.055,.152,'На UCity поперечная ошибка выросла с 0,29 до 0,59 м, хотя APE за весь маршрут уменьшилась с 9,96 до 9,74 м.',10.7,muted)
    end('Для длины и вектора усредняли абсолютные ошибки. Для поперечной компоненты считали RMS на хордах длиннее 0,5 м. Окна перекрываются.')
    page(21,'Проверка вертикали','Почему на UCity выросла поперечная ошибка','Сохраняем окно скорости и связь масштаба Continuity. Меняем только способ уточнения наклона после графа.')
    tc=table('tiltcheck');tm=table('tiltmatch')
    def axis_models(measure):
        return [('Медленная поправка',blue,vec(tc,measure,model='low_only',variant='main')),('Continuity',gold,vec(tc,measure,model='deployed',variant='main')),('С проверкой по IMU',teal,vec(tm,measure,model='dv-4-20-0.01',variant='main'))]
    legend(axis_models('ape'),step=.275)
    grouped(axes,[.084,.329,.396,.331],[11,0],axis_models('across10'),'Поперечная ошибка за 10 с · RMS, м')
    grouped(axes,[.551,.329,.391,.331],[11,0],axis_models('ape'),'Весь маршрут · APE, м')
    txt(.055,.22,'При слабом согласии с вертикальным ускорением уменьшаем быструю поправку наклона и вклад дополнительного фильтра.',10.45,navy,True)
    txt(.055,.155,'На UCity это убрало большую часть роста поперечной ошибки. На Tree Tunnel она выросла на 3%, при этом APE снизилась на 4 мм.',10.35,muted)
    end('На 480 повторах с помехами APE улучшилась в 177 парах. Средний выигрыш 0,01%. Проверка по IMU осталась экспериментальной.')
    page(22,'Итоговые прогоны на GPU','Базовой архитектурой остаётся Observer','Снижение APE относительно Turn-check. Оценки по опубликованным позам, с совмещением без изменения масштаба.')
    sets=[('Velocity',sky,v),('Observer',blue,new),('Continuity',teal,link)]
    legend(sets,step=.205)
    ax=axes([.086,.329,.86,.351])
    for i,(_,col,values) in enumerate(sets):
        gain=100*(1-values/base);ax.bar(np.arange(12)+.248*(i-1),gain,width=.23,color=col)
    labels12(ax);ax.axhline(0,color=navy,lw=.7);ax.set_ylim(-2.,46)
    ax.tick_params(axis='y',labelsize=9);ax.set_ylabel('Снижение APE, %',size=10)
    improve=100*(1-link/base)
    txt(.055,.218,'Среднее снижение APE у Observer — 9,92%, у экспериментального Continuity — '+fmt(improve.mean(),2)+'%. На Rosario Continuity уступил исходному на '+fmt((link[3]-base[3])*1000,1)+' мм.',10.4,navy,True)
    speed=vec(all_live,'fps',profile='continuity',mode='max')
    txt(.055,.153,'Continuity на RTX 5060 Ti — '+fmt(speed.min(),2)+'–'+fmt(speed.max(),2)+' кадра/с при входе до 10 Гц. Задержку с частотой камеры измеряли у Observer.',10.55,muted)
    end('В среднем каждый маршрут имеет одинаковый вес. Результаты на лабораторной видеокарте требуют отдельной проверки на бортовом компьютере Scout.')
