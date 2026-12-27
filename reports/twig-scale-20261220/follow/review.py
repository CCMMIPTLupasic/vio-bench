from setup_exp import *
import plan as p
from plan import text,para,note,rule,rect,end,green,blue,grey,navy,ochre,mint,ice
names={n:e.labels[n]['name'] for n in e.routes}
def num(x,d=2,sign=True):
    return format(float(x),('+' if sign else '')+'.'+str(d)+'f').replace('.',',').replace('-','−')
def bar(x,y,w,h,c):
    p.pdf.setFillColor(p.HexColor(c));p.pdf.rect(x+min(0,w),p.H-y-h,abs(w),h,stroke=0,fill=1)

def read(f):
    with open(f+'.csv') as stream:return list(csv.DictReader(stream))
def idx(f):return {(r['route'],r['tag']):r for r in read(f)}
def summary():
    base=idx('../results')
    cases=idx('coherent');split=idx('split');stress=idx('stability')
    outrows=[];agg=[]
    for n in e.routes:
        c=cases[n,'agree']
        outrows.append(dict(route=n,observer_m=base[n,'observer']['ape'],new_m=c['ape'],change_pct=c['pct_ape'],along10_change_pct=c['pct_along10'],restart_change_pct=split[n,'restart']['pct_ape'],response_pct=np.mean([float(stress[n,k]['response_pct']) for k in ('plus','minus')])))
    for src in ('coherent','stability','split'):
        data=idx(src)
        for tag in dict.fromkeys(k for n,k in data):
            a=np.array([float(data[n,tag]['pct_ape']) for n in e.routes])
            agg.append(dict(source=src,tag=tag,better=(a<0).sum(),median_pct=np.median(a),worst_pct=max(a),best_pct=min(a)))
    save('overview.csv',outrows);save('aggregate.csv',agg)
    print('median response',np.median([r['response_pct'] for r in outrows]))
def start(title,sub):
    text(36,32,'TWIG-VIO    /    OBSERVER                                 ТРЕКИ И МАСШТАБ',10,green,True)
    text(806,32,'20.12.2026    /    %02d'%p.pdf.getPageNumber(),10,grey,right=True)
    text(35,73,title,22,navy,True)
    assert para(36,101,sub,770,12,17,grey)<141
def comparison(reset=False):
    if reset:
        start('После перезапуска выигрыш есть на 6 из 12 записей','Начинаем расчёт окна скорости с середины записи. Сбрасываем накопленную поправку, вертикаль окна и перенос поправки на текущую позу. Предыдущие этапы используют сохранённые результаты.')
        a=idx('split')
    else:
        start('Согласование двух окон снизило APE на 9 из 12 записей','Медианное изменение ошибки по записям составило −3,14%. Для всех маршрутов использовали один набор параметров. На Park и Garden разница меньше миллиметра.')
    text(36,154,'Маршрут',10,grey,True);text(195,154,'Observer → новая версия, м',10,grey,True)
    text(420,154,'Изменение APE',10,grey,True);text(803,154,'Δ, %',10,grey,True,True)
    for i,r in enumerate(sorted(read('overview'),key=lambda r:float(r['change_pct']))):
        n=r['route'];u=a[n,'restart'] if reset else r
        x,y,v=[float(u[k]) for k in (('observer','ape','pct_ape') if reset else ('observer_m','new_m','change_pct'))]
        c=green if v<0 else ochre
        h=180+i*21.6
        text(36,h,names[n],11.4);text(207,h,num(x,3,False)+'   →   '+num(y,3,False),11.4)
        bar(606,h-10,v*13.8,11,c);text(803,h,num(v),11.3,c,True,True)
    rule(606,163,606,424,grey)
    if reset:
        note(438,'На Sand результат зависит от предыстории','Если сохранить накопленную историю и оценить вторую половину отдельно, APE на Sand снижается на 47,8%. После перезапуска ошибка выросла на 3,5%. Время начала оценки различается на период ожидания первой опоры.')
    else:
        note(438,'Почему выбран этот вариант','Если использовать только короткий интервал, медиана лучше (−3,85%), но худшее ухудшение достигает 7,06%. Согласование двух интервалов ограничило худшее наблюдаемое ухудшение до 2,68% на летнем FoMo.')
    end('APE RMSE в метрах  /  совмещение в SE(3) без подгонки масштаба  /  отрицательные значения означают улучшение')
def draw():
    p.pdf.setTitle('TWIG-VIO • Проверка длины шага и согласование масштаба')
    comparison()
    start('Что изменилось в оценке масштаба','На UCity в прошлой версии медианный вес предположения о нулевой поправке достигал 91% по всем обновлениям. При остановке накопленная оценка продолжала затухать.')
    p.rows([
      ('01','Сравниваем изменения скорости за последние 3 и 6 секунд','Из визуальных перемещений получаем скорость v, из акселерометра — интеграл f. В обоих рядах убираем постоянную составляющую и линейный тренд. Сравниваем остатки, чтобы уменьшить влияние начальной скорости и гравитации.'),
      ('02','Оцениваем относительное расхождение вдоль движения','Для каждого интервала m = (v + f) / 2. Оценка поправки равна mᵀ(f − v) / ‖m‖². Поперечное расхождение, слабый сигнал и большое отличие оценок двух интервалов уменьшают вес наблюдения.'),
      ('03','Сохраняем информацию во время остановок','Чем слабее измерение, тем медленнее забываем историю. При хорошем сигнале постоянная времени равна 45 с. Накопленная поправка b сдвигает центр ограничения длины шага в решателе. Ограничение ±10% на выходе сохраняется.')],first=146,step=94)
    note(436,'Проверка с искусственным изменением масштаба на ±5%','Медиана компенсированной доли составила 7,40% против 3,82% у прошлой версии. Из добавленных 5% остаётся примерно 4,63%. Даже при улучшении APE механизм исправляет лишь часть ошибки.')
    end('Модель эмпирическая. Вложенные интервалы используют одни датчики. Веса не являются калиброванными вероятностями.')
    start('Что даёт коррекция длины по трекам KLT','Сохранили исходный граф с CoTracker3, поправки вращения, ковариацию и проверку курса. В решателе двух шагов перестали умножать перемещение на оценённый коэффициент длины.')
    text(36,153,'Маршрут',10,grey,True);text(201,153,'Рост APE относительно Observer',10,grey,True);text(804,153,'С коррекцией → без неё, м',10,grey,True,True)
    a=idx('ablation')
    for i,n in enumerate(['rosario','m3ed','summer','garden','winter','park']):
        y=189+i*39
        x,v=[float(a[n,tag]['ape']) for tag in ('observer','no_length')]
        text(36,y,names[n],12);bar(203,y-12,23*v/x,14,ochre);text(211+23*v/x,y,num(v/x,1,False)+'×',11,ochre,True)
        text(804,y,num(x,3,False)+'   →   '+num(v,3,False),11.5,navy,True,True)
    note(427,'Длина шага важна на всех шести записях','При полном пропуске локального уточнения поворота и длины APE на Tree Tunnel выросла ещё сильнее, до 20,58 м. В обоих опытах остались короткие треки для оценки смещения гироскопа и подтверждения поворотов. Для выбора трекера нужен отдельный опыт.')
    end('ablation.csv   /   no_length отключает применение коэффициента длины   /   no_packet отключает локальные наблюдения JointStepper')
    start('Можно ли заменить короткие треки на CoTracker3?','Взяли сохранённые прогнозы CoTracker3 с окном 12 кадров. В текущем Observer окно 10 кадров. В каждом опыте состояние перед локальным обновлением одинаково для обоих вариантов.')
    for i,(h,sub,details,vals) in enumerate([
      ('Tree Tunnel · 141 пакет','Архив содержит глубину в точках KLT. Для 4 788 пар с началом в пределах 1,5 пикселя перенесли вектор смещения CoTracker3 в исходную точку KLT.','Решено 111 и 106 пакетов соответственно. Со всеми исходными точками KLT ошибка составила 2,20 см. Перенос вектора мог ухудшить результат CoTracker3.',(5.966,7.591)),
      ('FoMo летом · 15 пакетов','На доступных кадрах есть карта глубины. Каждый трекер получил глубину в своих точках. Использовали одинаковые направления переходов между кадрами.','Оба варианта решили все 15 пакетов. Три коротких окна одной поездки дают слишком мало данных, чтобы переносить вывод на весь маршрут.',(.487,.319))]):
        x=36+i*393;rect(x,145,377,282,ice)
        text(x+15,174,h,14,blue,True);para(x+15,199,sub,347,11.3,15)
        for jx,(tag,v) in enumerate(zip(['KLT','CoTracker3'],vals)):
            y=285+jx*29;col=blue if jx==0 else green
            text(x+15,y,tag,11.2);bar(x+105,y-11,169*v/max(vals),12,col);text(x+359,y,num(v,2,False)+' см',11,col,True,True)
        para(x+15,349,details,344,11.3,15)
    note(445,'На графиках средняя абсолютная ошибка длины двух шагов','При нехватке опор учитывали выданное резервное решение. Масштаб осей для каждой записи свой. Для полной замены нужны синхронные выходы текущего CoTracker3 и карты глубины на всей записи.')
    end('local.csv и paired_points.csv   /   локальная проверка без накопления поправок между пакетами')
    comparison(True)
if __name__=='__main__':
    summary();p.render('TWIG-tracks-scale.pdf',draw)
