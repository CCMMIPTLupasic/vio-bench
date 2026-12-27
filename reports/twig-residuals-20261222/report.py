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
names=dict(m3ed='Tree Tunnel',ponds='Ponds Short',sand='Sand 1',city='UCity',summer='FoMo · лето',winter='FoMo · зима',rosario='Rosario 03',spot_easy='Spot Easy 1',spot_hard='Spot Hard',easy2='Spot Easy 2',road1='Spot Road 1',plaza='Spot Penno',mh05='EuRoC · MH 05')
cars=list(names)[:4];other=list(names)[4:7];spot=list(names)[7:12]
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
    tx(.062,.044,'Диагностика ошибок     /     KLT, гироскоп и скорость',S,8.5)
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
def panel(z,title):
    z.set_title(title,pad=10,fontsize=11)
def page1():
    start('01   /   ПИКСЕЛИ','Как трекер ошибается на 11 пикселей','На этой паре из Grove3 трекер KLT вернулся почти точно в исходную точку. При этом\nна втором кадре он нашёл пиксель в 11,44 пикселя от размеченного положения.')
    pt=next(r for r in read('middle') if r['scene']=='Grove3'and float(r['x'])==445 and float(r['y'])==182)
    for j in range(2):
        a=ax(.062+.45*j,.519,.425,.244);a.imshow(plt.imread(f'panels/Grove3{j}.png'),cmap='gray',interpolation='nearest')
        a.set_xlim(417,480);a.set_ylim(209,160);a.axis('off');panel(a,['Первый кадр  ·  исходная точка','Второй кадр  ·  две позиции'][j])
        def mark(x,y,c,shape):
            for col,lw in [('black',4),(c,2.1)]:a.scatter(float(pt[x]),float(pt[y]),s=173,marker=shape,linewidth=lw,**({'c':col}if shape=='+'else {'edgecolor':col,'facecolor':'none'}))
        if not j:mark('x','y','white','o')
        else:
            a.plot([float(pt['gx']),float(pt['vx'])],[float(pt['gy']),float(pt['vy'])],color='white',ls='--',lw=1)
            mark('gx','gy','#0affe1','+');mark('vx','vy','#ff802e','o')
    tx(.062,.499,'Белый круг   •   старт трека',S,10);tx(.513,.499,'+   разметка',G,10,True);tx(.72,.499,'○   ответ KLT',O,10,True)
    note(.443,'Почему обратная проверка пропустила ошибку','KLT ищет похожий участок изображения. Если алгоритм дважды выбрал согласованную\nпару участков, ошибка возврата может быть мала даже при неверном соответствии.\nЗдесь она составила 0,030 пикселя при пороге 0,5.')
    tx(.062,.319,'Что осталось после проверки в восьми сценах Middlebury',N,13,True)
    metric(.062,.268,'0,085 px','медиана ошибки');metric(.365,.268,'2,64 px','95-й процентиль');metric(.665,.268,'9,2 %','ошибка больше 1 px',O)
    tx(.062,.161,'Из 4 242 размеченных точек 4 023 прошли проверку. У 371 ошибка превысила 1 px,\nу 181 — 3 px. Это измерение на парах кадров Middlebury. Частоту таких промахов\nна наших маршрутах без разметки движения пикселей определить нельзя.',S,10.6)
    finish()
def page2():
    start('02   /   РАСПРЕДЕЛЕНИЕ','У ошибки есть длинный хвост','Координаты ошибки равны разности между ответом KLT и разметкой. Расстояние\nдо центра облака показывает величину промаха в пикселях.')
    d=[r for r in read('middle')if r['accepted']=='1']
    for j,r in enumerate([.6,17]):
        a=ax(.118+.45*j,.527,.357,.251);a.set_aspect('equal')
        x=arr(d,'dx');y=arr(d,'dy');a.scatter(x,y,s=4,alpha=.29,color=[G,O][j],lw=0,rasterized=True)
        a.set(xlim=(-r,r),ylim=(-r,r),xlabel='Ошибка по горизонтали, px',ylabel='По вертикали, px')
        panel(a,['Крупный план','Все 4 023 точки'][j]);a.axhline(0,color=S,lw=.6);a.axvline(0,color=S,lw=.6)
    a=ax(.257,.231,.624,.154);d=read('laws')[:-1];cc=read('conditional')
    vals=[arr(d,k).mean()for k in ('normal','laplace','mix','student')]+[arr([r for r in cc if r['scene']!='all'and r['model']=='both'],'nll').mean()]
    a.barh(range(5),vals,height=.55,color=[S,S,B,B,G]);a.set_yticks(range(5),['Гаусс','Лаплас','Две гауссианы','Стьюдент','С учётом риска']);a.invert_yaxis();a.axvline(0,color=N,lw=.8);a.set_xlim(-1.35,3.35);a.grid(axis='y',visible=False)
    for k,v in enumerate(vals):a.text(v+(.07 if v>0 else -.07),k,fmt(v),ha='left' if v>0 else 'right',va='center',weight='bold')
    tx(.063,.43,'Средний штраф за прогноз на новой сцене   ·   меньше лучше',N,12,True)
    tx(.062,.165,'Обучение на семи сценах, проверка на восьмой. Итог — среднее по восьми сценам.\nШтраф равен −log плотности двумерной ошибки в пикселях и может быть отрицательным.\nИз четырёх моделей с постоянными параметрами Стьюдент выиграл на всех восьми сценах.',S,10.4)
    finish()
def page3():
    start('03   /   РИСК ОШИБКИ','Какие точки вызывают сомнения','Берём два числа, доступные во время трекинга. Первое показывает, насколько изменилась\nяркость участка. Второе — как далеко трекер вернулся от исходной точки.')
    d=read('forecasts');g=np.array_split(np.argsort(arr(d,'p1')),5)
    a=ax(.12,.522,.8,.237)
    for off,col,lab,v in [(-.18,B,'Прогноз модели',arr(d,'p1')),(.18,G,'По разметке',arr(d,'error')>1)]:
        y=[100*v[k].mean()for k in g];x=np.arange(5)+off
        a.bar(x,y,width=.326,color=col,label=lab)
        for u,w in zip(x,y):a.text(u,w+.6,fmt(w,1),ha='center',color=col,weight='bold')
    a.set_xticks(range(5),['Низкий риск','2','3','4','Высокий риск']);a.set_ylim(0,37);a.grid(axis='x',visible=False)
    a.legend(frameon=False,loc='upper left');panel(a,'Доля треков с промахом больше 1 px, %')
    tx(.062,.467,'В каждой группе примерно 805 точек. Для каждой использован прогноз модели, которая\nне видела эту сцену при обучении. В самой рискованной группе модель недооценивает\nчастоту крупных ошибок примерно на 5 процентных пунктов.',S,10.5)
    note(.357,'Как получить вероятность промаха','Модель описывает вектор ошибки e двумерным распределением Стьюдента с центром\nв нуле. Масштаб s зависит от яркостной ошибки H и ошибки возврата F в пикселях.')
    tx(.085,.253,r'$\log s = a + b\,\log(1+H) + c\,\log(1+100\,F)$',B,14)
    tx(.085,.205,r'$P(\Vert e\Vert > r) = (1 + r^2/(\nu s^2))^{-\nu/2}$',B,14)
    tx(.062,.143,'При обучении на всех сценах ν ≈ 1,23. У такой модели нет конечной дисперсии.\nПоэтому вес 1/s² дальше проверяется как эвристика. Средняя квадратичная ошибка\nвероятности промаха на новых сценах снизилась с 0,0784 до 0,0607.',S,10.3)
    finish()
def page4():
    start('04   /   ПАРЫ M3ED','Когда весь кадр выглядит ненадёжным','Две пары кадров из UCity. Цвет каждой точки показывает перенесённую с Middlebury\nоценку риска. На этих кадрах мы можем проверить геометрию и ошибку поворота.')
    cmap=LinearSegmentedColormap.from_list('risk',['#00ffe1','#ffc745','#fc4618'])
    for j,key in enumerate(['city_856','city_229']):
        y=.566-j*.291;d=read('panels/'+key)
        for k in range(2):
            a=ax(.061+.45*k,y,.427,.214)
            a.imshow(plt.imread(f'panels/{key}{k}.png'),cmap='gray')
            a.scatter(arr(d,'xu'[k]),arr(d,'yv'[k]),s=17,c=arr(d,'score'),vmin=0,vmax=1,cmap=cmap,edgecolors='black',lw=.45)
            a.axis('off')
        tx(.062,y+.24,['Типичная пара  ·  102,78 с  ·  100 точек','Высокий риск  ·  27,54 с  ·  41 точка'][j],N,10.5,True)
        tx(.52,y+.24,['Ошибка поворота 0,15°   /   скорости +0,09 м/с','Ошибка поворота 0,50°   /   скорости +0,91 м/с'][j],S,9.3)
    a=ax(.281,.237,.437,.011);a.imshow(np.linspace(0,1,160)[None,:],aspect='auto',cmap=cmap);a.axis('off')
    tx(.262,.251,'Низкий риск',S,9.5,ha='right');tx(.736,.251,'Высокий риск',S,9.5)
    note(.204,'Что здесь можно проверить','Поворот оцениваем по точкам с глубиной методом PnP, скорость — по траектории TWIG\nза секунду вокруг пары. В нижнем примере осталось мало опор. У движения камеры,\nглубины и синхронизации тоже есть вклад в итоговую ошибку.')
    finish()
def page5():
    start('05   /   ПЕРЕНОС','От ошибки точки до ошибки траектории','На M3ED сравнили риск с геометрией 860 539 соответствий. На каждом маршруте\nу самой рискованной пятой части треков медианное отклонение от линии выше.')
    labels=[names[n]for n in cars+spot]
    for j in range(2):
        a=ax(.213,.538-.346*j,.688,.226);x=np.arange(9)
        for shift,k,c in [(-.18,0,G),(.18,1,O)]:
            if j:
                d=[r for r in read('ape')if r['model']==['soft','invscale'][k]]
                v=arr(d,'pct');lab=['Вес 1 − P(ошибка > 1 px)','Вес 1/s²'][k]
            else:
                d=read('frame_summary');v=arr(d,['pnp_deg_rho','dv_rho'][k]);lab=['Ошибка поворота PnP','Ошибка скорости TWIG / KLT'][k]
            a.barh(x+shift,v,height=.32,label=lab,color=c)
        a.set_yticks(x,labels);a.invert_yaxis();a.grid(axis='y',visible=False);a.axvline(0,color=N,lw=.7)
        a.legend(loc='lower left',bbox_to_anchor=(-.01,1),frameon=False,ncol=2,fontsize=9)
    tx(.062,.818,'Связь среднего риска кадра с модулем ошибки   ·   корреляция Спирмена',N,11.6,True)
    tx(.062,.474,'Изменение APE на ветке KLT, %   ·   слева от нуля лучше',N,11.6,True)
    tx(.062,.139,'На Ponds Short и UCity риск связан с ошибкой поворота. На Spot Hard связь близка\nк нулю. Дополнительные веса изменили среднюю геометрическую APE на +0,05% и +0,37%.\nИнициализация, поправка поворота и синхронизация во всех вариантах одинаковые.',S,10.2)
    finish()
def get(n,k):
    with np.load(f'series/{n}.npz')as v:return v[k]
def graphs(routes,title,sub,kind,caption,small=False):
    speed=kind=='v10';gap=kind=='gap'
    start('СКОРОСТЬ'if speed else 'ВРАЩЕНИЕ',title,sub)
    unit='м/с' if speed else '°/с'
    tx(.123,.806,('Расхождение' if gap else 'Ошибка')+', '+unit+'   ×   время, с',G,10.5,True)
    tx(.648,.806,('По гироскопу'if gap else 'По эталону')+', '+unit+'   →',B,10.5,True)
    h=.625/len(routes)
    for j,n in enumerate(routes):
        d=get(n,kind);x=d[:,0];y=d[:,3];v=d[:,1]
        top=.751-h*j
        a=ax(.124,top-h+.064,.443,h-.064)
        b=ax(.649,top-h+.064,.277,h-.064)
        a.plot(x,y,color=G,lw=.66,alpha=.87)
        b.scatter(v,y,s=4.2,lw=0,alpha=.38,c=B,rasterized=True)
        if not speed and not gap:
            z=get(n,'long');a.plot(z[:,0],z[:,3],color=O,lw=1.2)
            if n=='mh05':
                z=get(n,'shortbias');a.plot(z[:,0],z[:,3],color=P,lw=.7)
                b.scatter(z[:,1],z[:,3],s=4,alpha=.4,c=P,lw=0,rasterized=True)
        else:
            for g in [a,b]:g.axhline(np.nanmedian(y),color=O,ls='--',lw=1)
        for g in (a,b):
            g.axhline(0,lw=.68,color=S);g.yaxis.set_major_locator(MaxNLocator(4));g.xaxis.set_major_locator(MaxNLocator(5))
            g.tick_params(labelsize=8);g.margins(x=.016)
        b.set_ylim(a.get_ylim());b.set_yticks(a.get_yticks());b.set_ylim(a.get_ylim())
        tx(.124,top+.025,names[n],N,10.3,True)
        z='медиана '+fmt(np.nanmedian(y),3)if gap else '95% |Δv| ≤ '+fmt(np.percentile(abs(y),95),3)if speed else 'среднее '+fmt(np.mean(y),3)+'   ·   MAE '+fmt(np.mean(abs(y)),3)
        tx(.93,top+.025,z+' '+unit,S,9.4,ha='right')
    tx(.062,.161,caption,N,10.4)
    finish()
def plots():
    graphs(cars,'Гироскоп на автомобиле M3ED','Бирюзовая линия показывает ошибку за 0,1 с, рыжая — за 1 с. Справа те же короткие\nинтервалы в зависимости от угловой скорости поворота вокруг вертикали.','short','На UCity заметно устойчивое смещение около −0,066 °/с. На Sand 1 среднее ближе\nк нулю, но разброс больше. В каждой строке своя шкала. MAE — средний модуль ошибки.\nРасхождение с эталоном включает ошибки привязки времени и самого эталона.')
    graphs(['spot_easy','spot_hard','road1','mh05'],'Где заметно смещение гироскопа','Бирюзовый — исходные показания за 0,1 с, рыжий — за 1 с. На EuRoC фиолетовым\nпоказан отдельный расчёт за 0,1 с после вычитания смещения из эталонного файла.','short','EuRoC MH 05 даёт контрольный пример. Средний модуль ошибки снизился с 1,634 до\n0,061 °/с. Так выглядит эффект известной поправки. В реальном времени её ещё нужно\nоценить. На Spot Hard среднее почти нулевое при большом разбросе.')
    graphs(other,'Когда нет эталона ориентации','В сохранённых данных FoMo и Rosario доступны позиции. Для поворота сравниваем\nгироскоп с визуальной оценкой PnP. Рыжая линия показывает медиану разности.','gap','Летом и зимой на FoMo медианы близки, −0,457 и −0,433 °/с. Наблюдается устойчивое\nрасхождение двух оценок. По нему одному нельзя установить, ошибается ли гироскоп,\nвизуальный метод или привязка времени. Интервалы без решения PnP пропущены.')
    graphs(cars,'Скорость на автомобиле M3ED','Слева ошибка скорости TWIG во времени, справа — та же ошибка в зависимости от\nэталонной скорости. Положительные значения означают завышение. Пунктир — медиана.','v10','На UCity самый большой промах приходится на первую секунду фрагмента, −2,68 м/с.\nНа Sand 1 у 5% окон ошибка превышает 0,68 м/с. Для каждого окна сравниваем длины\nпрямых отрезков между позициями с интервалом 1 с. Шаг графика 0,1 с.')
    graphs(other,'Скорость на FoMo и Rosario','На каждой записи использована основная траектория TWIG. Слева ошибка по времени,\nсправа — зависимость от эталонной скорости. Пунктир показывает медиану.','v10','На зимнем FoMo 95-й процентиль модуля ошибки почти вдвое выше летнего. В окне\nоколо 107,6 с оценка составила 1,54 м/с при эталоне 1,05 м/с. В соседних окнах много\nобщих данных, поэтому один эпизод создаёт целую группу точек.')
    graphs(['spot_easy','spot_hard','easy2','road1'],'Скорость в ветке KLT на M3ED Spot','Для Spot использованы траектории отдельной ветки KLT с синхронизацией. Пунктир\nпоказывает медиану. Обратите внимание, сколько точек лежит ниже нуля.','v10','На Spot Hard в 98% секундных окон скорость занижена. Похожая картина на остальных\nзаписях Spot. Стоит проверить масштаб и восстановление длины шага. Этот результат\nотносится к ветке KLT. На страницах 9–10 использована основная ветка.')
def page12():
    start('ВРЕМЕННАЯ СВЯЗЬ','Что сохраняется между измерениями','Для каждого ряда сравниваем соседние интервалы без перекрытия. Знак корреляции\nпоказывает, склонна ли ошибка повторяться или менять направление.')
    d=read('dependence')
    for j in range(2):
        a=ax(.236,.548-.286*j,.665,.211);r=[v for v in d if v['kind']in (['short','shortbias']if j==0 else ['v10'])]
        r=sorted(r,key=lambda t:float(t['lag_signed']))
        vals=arr(r,'lag_signed');a.barh(range(len(r)),vals,color=[G if v>=0 else B for v in vals],height=.62)
        a.set_yticks(range(len(r)),[names[v['route']]+(' с поправкой' if v['kind']=='shortbias' else '')for v in r],fontsize=8.6)
        a.set_xlim(-.54,1.05);a.axvline(0,color=N,lw=.8);a.grid(axis='y',visible=False)
        panel(a,['Гироскоп  ·  0,1 с','Скорость  ·  1 с'][j])
        for y,v in enumerate(vals):a.text(v+(.018 if v>0 else -.018),y,fmt(v),va='center',ha='left' if v>0 else 'right',fontsize=8.3)
    note(.198,'Единой постоянной времени пока не видно','На EuRoC после поправки корреляция упала с 0,87 до 0,35. У Sand 1 она близка к нулю.\nСоседние интервалы имеют общую крайнюю позу. Ошибка этой позы может попасть\nв две разности с противоположными знаками, даже если у самого датчика нет памяти.')
    finish()
def scalar_page():
    from scipy.stats import norm,laplace,t
    start('РАСПРЕДЕЛЕНИЯ','Для скорости часто подходит Лаплас','На каждом маршруте по очереди откладываем один из пяти отрезков. На остальных\nчетырёх оцениваем параметры и проверяем плотность ошибок на отложенном отрезке.')
    tx(.125,.799,'Наблюдения',S,10,True);tx(.335,.799,'Гаусс',B,10,True);tx(.494,.799,'Лаплас',O,10,True);tx(.677,.799,'Стьюдент',G,10,True)
    for j,(n,k) in enumerate([('sand','short'),('spot_hard','short'),('sand','v10'),('winter','v10')]):
        x=.124+.446*(j%2);y=.573-.248*(j//2)
        a=ax(x,y,.345,.155);v=get(n,k)[::10 if k=='v10'else 1,3]
        a.hist(v,bins=24,density=True,color='#C8D6DE')
        for law,c in [(norm,B),(laplace,O),(t,G)]:
            p=law.fit(v);u=np.sort(np.r_[np.linspace(min(v),max(v),700),p[-2]])
            a.plot(u,law.pdf(u,*p),color=c,lw=1.35)
        panel(a,names[n]+('   /   гироскоп, °/с' if k=='short' else '   /   скорость, м/с'))
        a.yaxis.set_major_locator(MaxNLocator(4));a.xaxis.set_major_locator(MaxNLocator(5))
    tx(.062,.276,'По горизонтали — ошибка со знаком. По вертикали — плотность. Для наглядности\nлинии построены на всех данных записи. Оценки ниже получены с отложенной частью.',S,10.4)
    note(.204,'У скорости и поворота разные результаты','Для скорости Лаплас дал наименьший штраф на 8 из 12 записей. Для гироскопа на M3ED\nСтьюдент выиграл на 7 из 9. На Ponds Short его преимущество над Гауссом всего 0,002\nна наблюдение. Это ориентир для выбора модели, перенос на новую запись не проверен.')
    finish()

def page13():
    start('МЕТОДИКА','Как воспроизвести измерения','В архиве лежат код, исходные значения графиков, покадровые оценки и выбранные\nпары изображений. Полные исходные видеозаписи хранятся отдельно.')
    note(.787,'Пиксельный остаток','На Middlebury выбран один переход 10 → 11 на каждую из восьми сцен. KLT использует\nокно 17 × 17 и до четырёх уровней пирамиды. Оставлены точки внутри границ с возвратом\nменее 0,5 px. Разметку потока используем для оценки промаха. Лаплас здесь радиальный,\nс плотностью, пропорциональной exp(−‖e‖/b). Все четыре модели центрированы в нуле.')
    note(.634,'Проверка треков M3ED','Для неподвижной точки известный поворот и перенос задают линию на втором кадре.\nИзмеряем расстояние поперёк линии. Промах вдоль неё может остаться незамеченным.\nОтбираем пары с переносом более 2 см и хотя бы 25 точками с параллаксом более 1 px.\nРиск кадра — среднее по этим точкам. На M3ED его численное значение не калибровано.')
    note(.48,'Гироскоп','Вращения интегрируем с исходной частотой IMU. Для эталонной ориентации Q и поворота\nгироскопа G берём вектор вращения log(Qᵢ Gᵢⱼ Qⱼ⁻¹), проецируем на вертикаль и делим\nна время. На M3ED вертикаль оценена по средней удельной силе в мировой системе.\nЭталонная ориентация может зависеть от данных IMU. Для EuRoC взята мировая ось Z.')
    note(.33,'Скорость и траектория','Сравниваем модули перемещений за одинаковые интервалы. Эталон интерполируем\nпо времени. В HTML доступны окна 0,5, 1 и 2 с. APE — корень из средней квадратичной\nошибки положения после жёсткого совмещения без подгонки масштаба. Эффект весов\nусреднён по отношениям APE геометрически с равным весом девяти записей.')
    tx(.062,.175,'Данные и документация',G,12,True)
    for x,label,url in [(.062,'Middlebury Flow','https://vision.middlebury.edu/flow/data/'),(.33,'M3ED','https://m3ed.io/data_overview/folderst/'),(.53,'EuRoC MAV','https://projects.asl.ethz.ch/datasets/euroc-mav/'),(.77,'Зеркало MH 05','https://huggingface.co/datasets/GlowBond/EuRoC_MAV_Dataset')]:
        tx(x,.132,label+' ↗',B,10.5,True,url=url)
    finish()
def preview():
    global f
    f=plt.figure(figsize=(11.4,6.65));tx(.044,.971,'Ошибка гироскопа вокруг вертикали, °/с',N,17,True)
    tx(.045,.908,'Исходные показания за 0,1 с',G,11,True);tx(.345,.908,'За 1 с',O,11,True);tx(.444,.908,'С поправкой из эталона EuRoC за 0,1 с',P,11,True)
    for j,n in enumerate(['sand','spot_hard','mh05']):
        top=.782-.241*j;a=ax(.082,top-.168,.529,.168);b=ax(.694,top-.168,.276,.168)
        d=get(n,'short');e=get(n,'long');a.plot(d[:,0],d[:,3],lw=.62,c=G,alpha=.78);a.plot(e[:,0],e[:,3],lw=1.4,c=O)
        b.scatter(d[:,1],d[:,3],s=5,lw=0,c=G,alpha=.46)
        if n=='mh05':
            y=get(n,'shortbias');a.plot(y[:,0],y[:,3],lw=.72,c=P);b.scatter(y[:,1],y[:,3],s=4,alpha=.5,lw=0,c=P)
        for g in (a,b):
            g.axhline(0,c=S,lw=.65);g.margins(x=.015);g.yaxis.set_major_locator(MaxNLocator(4))
        b.set_ylim(a.get_ylim());tx(.082,top+.036,('M3ED · 'if j<2 else '')+names[n],N,10.5,True)
        tx(.695,top+.036,'Средний модуль ошибки   '+fmt(np.mean(abs(d[:,3])),3)+' °/с',S,9.3)
    tx(.343,.066,'Время от начала фрагмента, с',S,10,ha='center');tx(.832,.066,'Эталонная угловая скорость, °/с',S,10,ha='center')
    f.savefig('TWIG-gyro.png',dpi=151);plt.close(f)
if __name__=='__main__':
    i=0
    with PdfPages('TWIG-residuals.pdf',metadata={'Title':'TWIG-VIO · Ошибки трекера, гироскопа и скорости'})as pdf:
        page1();page2();page3();page4();page5();plots();page12();scalar_page();page13()
    preview()
