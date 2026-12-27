import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#516374','ytick.color':'#516374','xtick.labelsize':10,'ytick.labelsize':10})
navy='#142D42'; green='#007565';rust='#B54D22'; gray='#50677B';blue='#3269AB'
def read(p):
    with open(p+'.csv') as f:return list(csv.DictReader(f))
data={(r['route'],r['model']):float(r['ape']) for r in read('all-ape')}
paths=['m3ed','ponds','sand','city','summer','winter','rosario']
names=['Tree Tunnel','Ponds Short','Sand','UCity¹','FoMo лето','FoMo зима','Rosario 03']
def text(y,s,size=12,c=navy,b=False,x=.073,**kw):
    return fig.text(x,y,s,ha='left',va='top',fontsize=size,color=c,fontweight='bold' if b else 'normal',linespacing=1.38,**kw)
def page(i,title):
    global fig
    fig=plt.figure(figsize=(9.3,11.7))
    text(.956,'TWIG-VIO     /     ОЦЕНКА МАСШТАБА                                          21 ДЕКАБРЯ 2026',10,green,True)
    text(.912,title,22,navy,True)
    text(.045,'Исследовательская проверка  /  KLT  /  CPU',9,gray)
    text(.045,f'{i}   /   5',9,gray,x=.858)
def finish():
    doc.savefig(fig);plt.close(fig)
def bars(ax,models,col,labels,subset,lim):
    y=np.arange(len(subset)); h=.22
    for j,(m,c,l) in enumerate(zip(models,col,labels)):
        vals=[data[paths[i],m] for i in subset]; yy=y+h*(j-1)
        ax.barh(yy,vals,height=h*.84,color=c,label=l)
        for k,v in zip(yy,vals):ax.text(v+lim*.013,k,f'{v:.3f}'.replace('.',','),va='center',color=c,fontsize=9)
    ax.set_yticks(y,[names[i] for i in subset]);ax.invert_yaxis();ax.set_xlim(0,lim)
    ax.tick_params(length=0,pad=7);ax.set_axisbelow(True);ax.grid(axis='x',color='#DFE8ED')
    ax.legend(loc='lower left',bbox_to_anchor=(-.04,1.005),frameon=False,ncol=3,fontsize=10)
with PdfPages('TWIG-IMU.pdf') as doc:
    page(1,'Может ли IMU измерить ошибку шага?')
    text(.855,'Для текущей версии я бы оставил величину поправки за стерео.\nПо акселерометру можно проверить, в какую сторону менять шаг.',13,green,True)
    text(.77,'Ошибка траектории на M3ED, м  •  меньше лучше',13,navy,True)
    bars(fig.add_axes([.22,.345,.69,.36]),['same','smooth','magnitude'],[green,blue,rust],['Текущий метод','Сглаживание','Ограничение по IMU'],range(4),10.)
    text(.292,'Что меняли',13,navy,True)
    text(.26,'Сглаживали оба сигнала по трём соседним интервалам с весами ¼, ½, ¼.\nНа четырёх записях M3ED сдвиг APE не превысил 5 мм. В третьем варианте\nмодуль сигнала проверки ограничивал величину стереопоправки. На UCity\nэто убрало почти всю нужную коррекцию.',11.6)
    text(.148,'¹ UCity — только отрезок 216–335,88 с. APE — среднеквадратичная ошибка положения\nпосле жёсткого совмещения без изменения масштаба. Повторно решали окно скоростей\nпо сохранённым входам. Треки, повороты и калибровка одинаковы во всех вариантах.',10,gray)
    finish()
    page(2,'Как сопоставить камеру и акселерометр')
    text(.85,'На M3ED частота IMU составляет 397–400 Гц. Визуальный модуль выдаёт\n8,33 позы в секунду. Скорость считаем на интервале в два шага между\nкадрами. За 0,24 секунды поступает обычно 96 измерений ускорения.',11.8)
    text(.748,'1    Приводим два сигнала к одному интервалу',13,green,True)
    text(.7,r'$v_i=\dfrac{p(t_{i+1})-p(t_i)}{\Delta t_i},\qquad F_i=\dfrac{1}{\Delta t_i}\int_{t_i}^{t_{i+1}}\!\left(\int_{t_0}^{u}R(t)f(t)\,dt\right)du$',16)
    text(.615,'Камера даёт среднюю скорость за интервал. Для IMU сначала поворачиваем\nкаждое измерение f в общие оси с помощью ориентации R. Интегрируем\nс реальным шагом времени и усредняем результат на том же интервале.',11.5)
    text(.514,'2    Убираем неизвестную начальную скорость и гравитацию',13,green,True)
    text(.468,r'$F_i\approx (1+\delta)v_i+c+b\,\bar t_i+\epsilon_i,\qquad \sum_i w_i=0,\quad \sum_i w_i\bar t_i=0$',15)
    text(.407,'δ — относительная поправка к длине. Взвешенная сумма убирает постоянный\nсдвиг c и линейный тренд b по времени середины интервала. В остатке есть\nшум, ошибки треков, меняющийся наклон и смещение датчика при поворотах.\nПри равномерном движении по прямой масштаб так определить нельзя.',11.4)
    text(.282,'3    Разделяем сходство формы и величину',13,green,True)
    text(.236,r'$V=Qv,\quad A=QF,\qquad \rho=\dfrac{\langle A,V\rangle}{\Vert A\Vert\Vert V\Vert},\qquad \hat\delta=\dfrac{\Vert A\Vert}{\Vert V\Vert}-1$',16)
    text(.154,'В эксперименте Q выделяет две плавные составляющие за 6 с, квадратичную\nи кубическую, после исключения сдвига и тренда. При удвоении длины всех\nшагов сходство ρ останется тем же. По одной форме нельзя выбрать знак.',11.4)
    finish()
    page(3,'Почему сигнал проверки мал')
    text(.854,'В текущем методе сравниваем изменения скорости за 3 и 6 с. Накапливаем\nоценки с весами, которые падают при слабом движении и расхождении окон.\nНачальное предположение о нулевой ошибке тянет результат к нулю.',11.7)
    text(.746,r'$b_{\rm gate}=\dfrac{\sum_j h_j d_j}{400+\sum_j h_j},\qquad \mu=s\;\mathbf{1}_{s b_{\rm gate}>0}\;\dfrac{b_{\rm gate}^4}{b_{\rm gate}^4+0.005^4}$',16)
    text(.655,'d — расхождение сигналов, h — вес с учётом давности. Число 400 соответствует\nначальному разбросу 5%. Порог 0,5% подобран эмпирически. Цель μ сдвигает\nрешение окна скоростей в сторону стереооценки s.',11.2)
    sub=[r for r in read('blocks') if r['route']=='city']
    ax=fig.add_axes([.135,.338,.77,.193])
    for key,c,l in [('needed',navy,'По эталону'),('stereo',green,'Стерео'),('score',rust,'Сигнал проверки')]:
        xx=[.5*(float(r['start'])+float(r['end'])) for r in sub]
        ax.scatter(xx,[100*float(r[key]) for r in sub],s=36,color=c,label=l)
    ax.set_ylim(-1,23);ax.set_ylabel('Поправка, %');ax.set_xlabel('Секунды от начала фрагмента UCity')
    ax.grid(axis='y',color='#DFE8ED');ax.set_axisbelow(True);ax.tick_params(length=0)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.005),frameon=False,ncol=3,fontsize=10)
    text(.251,'UCity  /  11 пригодных интервалов по 6 секунд',13,green,True)
    text(.207,'Медиана поправки по эталону составила 15,24%, по стерео 16,52%, а сигнал\nпроверки дал 1,74%. Для сравнения брали расстояние между концами участка,\nучитывая смещение антенны. Отбрасывали короткие и сильно изогнутые\nучастки. Эталон использовали только для оценки.',11.5)
    finish()
    page(4,'Проверка на ошибках обоих знаков')
    text(.85,'В 57 из 86 пригодных окон M3ED ошибка длины превышала 2%. Во всех 57\nшаг требовалось удлинить. На таком наборе даже постоянный ответ «плюс»\nвыглядит безошибочным.',11.8)
    text(.74,'Контрольный опыт',13,green,True)
    text(.698,'Отобрали окна с исходной ошибкой меньше 5%. Весь визуальный сигнал\nумножали на 0,9 и 1,1. IMU и ориентации оставили прежними. Измеряли знак\nсигнала проверки в конце каждого окна, без повторного запуска трекера.',11.5)
    ax=fig.add_axes([.28,.431,.60,.135]);ax.set_xlim(0,106);ax.set_ylim(-.5,1.5)
    for i,(l,c,vals) in enumerate([('Укоротили',green,[57,60]),('Удлинили',blue,[57,48])]):
        for j,(n,total) in enumerate(zip(vals,[57,60])):
            y=1-j+.16-.32*i
            ax.barh(y,n/total*100,color=c,height=.26,label=l if j==0 else None)
            ax.text(n/total*100-2,y,f'{n} из {total}',va='center',ha='right',color='white',fontsize=10,fontweight='bold')
    ax.set_yticks([1,0],['M3ED','FoMo и Rosario']);ax.tick_params(length=0)
    ax.set_xticks([0,25,50,75,100],['0','25','50','75','100%'])
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.),frameon=False,ncol=2,fontsize=10)
    text(.376,'Число 57 в двух опытах совпало случайно. Выборки различаются. Слабый\nсигнал тоже считался верным, если совпадал знак. Для FoMo и Rosario вместе\nпорог 0,5% с верным знаком прошли 9 из 60 при укорочении и 7 из 60 при удлинении.',10.7,gray)
    text(.265,'Зачем менять ошибку в середине записи',13,green,True)
    text(.223,'Здесь ошибка постоянна на всей записи, поэтому метод успевает накопить\nнаблюдения. Соседние оценки связаны общей историей. Следующий опыт\nпоказывает, как эта история влияет на скорость реакции.',11.6)
    text(.116,'Проверены 19 вариантов на 7 записях, по 8 156 соответствий для каждого варианта.\nПараметры неопределённости пока не откалиброваны для реального датчика.',10,gray)
    finish()
    page(5,'Память помогает, пока ошибка стабильна')
    text(.848,'На Sand до середины записи укоротили визуальные шаги на 10%, затем\nудлинили на 10% относительно исходных. В 12 пригодных окнах после смены\nдлину по эталону нужно уменьшать. Смотрим только сигнал проверки.',11.6)
    z=np.load('cache/sand-curves.npz')
    ax=fig.add_axes([.145,.542,.76,.17]);ax.axhspan(-.5,.5,color='#E7EDF0');ax.axhline(0,color=gray,lw=.8);ax.axvline(0,color=navy,ls='--',lw=1)
    for k,c,l in [(0,green,'Текущий метод'),(45,blue,'Память 45 с'),(15,rust,'Память 15 с')]:
        ax.plot(z['t'],100*z[f'b{k}_1.1'],color=c,label=l,lw=2)
    ax.set_xlim(-26,77);ax.set_xlabel('Время от смены ошибки, с');ax.set_ylabel('Сигнал проверки, %')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.005),frameon=False,ncol=3,fontsize=10)
    ax.grid(axis='y',color='#DFE8ED');ax.set_axisbelow(True);ax.tick_params(length=0)
    text(.462,'Серая полоса соответствует слабому сигналу, от −0,5 до +0,5%. В текущем\nметоде при слабом движении прошлые оценки почти не забываются. За 77 с\nдо конца записи сигнал так и не перешёл устойчиво в минус.',11.4)
    text(.355,'Цена быстрой реакции',13,green,True)
    text(.309,'Заменили накопление на экспоненциальное затухание с постоянной времени\n15 с. Три отрицательные оценки подряд получили через 40,56 с. На исходной\nзаписи Sand APE при этом выросла с 3,18 до 4,20 м, на Ponds с 3,85 до 4,70 м.',11.4)
    text(.202,'Следующий опыт',13,green,True)
    text(.158,'Уменьшать вес истории, когда несколько новых участков с заметным\nизменением скорости противоречат накопленной оценке. Проверять отдельно\nна стабильном масштабе и на сменах знака, сохраняя исходную калибровку.',11.3)
    finish()
