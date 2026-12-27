from compare_noise import read
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from scipy.special import erfc
from matplotlib.patches import Rectangle
from matplotlib.colors import ListedColormap
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#52687B','ytick.color':'#52687B','xtick.labelsize':9.8,'ytick.labelsize':9.8,'axes.labelcolor':'#52687B'})
navy='#142D42'; green='#007565';rust='#B54D22'; gray='#50677B';blue='#3269AB'
paths=['m3ed','ponds','sand','city','summer','winter','rosario']
names=['Tree Tunnel','Ponds','Sand','UCity¹','FoMo лето','FoMo зима','Rosario 03']
routes={(r['group'],r['route']):r for r in read('routes.csv')}
ape={(r['route'],r['model']):float(r['ape']) for r in read('ape.csv')+read('control.csv')}
def text(y,s,size=11.7,c=navy,b=False,x=.067):
    fig.text(x,y,s,ha='left',va='top',fontsize=size,color=c,fontweight='bold' if b else 'normal',linespacing=1.38)
def page(i,title):
    global fig
    fig=plt.figure(figsize=(9.4,11.8))
    text(.956,'TWIG-VIO    /    ОШИБКИ ИЗМЕРЕНИЙ                                                       21 ДЕКАБРЯ 2026',10,green,True)
    text(.914,title,22,navy,True)
    text(.044,'CPU   /   KLT   /   7 записей   /   одна конфигурация на всех маршрутах',9,gray)
    text(.044,f'{i}    /    4',9,gray,x=.858)
def finish():
    doc.savefig(fig);plt.close(fig)
def block(y,title,body):
    text(y,title,12.6,green,True)
    text(y-.035,body,11.1)
def tail(ax,key,title):
    for n,color in [('ponds',blue),('sand',green)]:
        keys=[key+'_-'] if key in ['innovation','disp'] else [key+'_'+k for k in ('x','y','z')]
        data=np.load('samples/'+n+'-noise.npz');x=[]
        for k in keys:
            v=data[k][:,1];a=abs(v-np.median(v));x.extend(a/np.median(a))
        s=np.sort(x)
        ax.plot(s,(len(s)-np.arange(len(s)))/len(s),color=color,lw=2,label='Ponds' if n=='ponds' else 'Sand')
    z=np.arange(.01,13,.02)
    ax.plot(z,erfc(z*.67448975/np.sqrt(2)),color=gray,lw=1.6,ls=':',label='Нормальное')
    ax.plot(z,2**(-z),color=rust,lw=1.7,ls='--',label='Лаплас')
    ax.set_yscale('log');ax.set_title(title,fontsize=11.1,fontweight='bold',color=navy,pad=8)
    ax.set_xticks([0,2,4,6,8,10,12]);ax.set_xlim(0,12);ax.set_ylim(.001,1.1)
    ax.set_yticks([.001,.01,.1,1],['0,1%','1%','10%','100%']);ax.grid(axis='y',color='#dfe6ea');ax.tick_params(which='both',length=0,pad=4)
with PdfPages('TWIG-noise.pdf') as doc:
    page(1,'Где подходит распределение Лапласа')
    text(.851,'Для расхождений поворота и изменения скорости Лаплас обычно точнее\nнормальной модели. У ошибок точек и стереоглубины крупные выбросы\nвстречаются ещё чаще, чем предсказывает Лаплас.',12.1,green,True)
    text(.751,'Какая модель лучше предсказывает отложенные данные',13,navy,True)
    keys=['KLT','disp','rotation','velocity','innovation','gyro_hf','acc_hf']
    labels=['Проекция KLT','Диспаратность','Поворот','Скорость','Проверка масштаба','Гироскоп, ВЧ','Акселерометр, ВЧ']
    legend=[('L','Лаплас',green),('T','Стьюдент',blue),('T4','Стьюдент, ν = 4','#6580ac'),('N','Нормальное',rust)]
    ax=fig.add_axes([.277,.416,.645,.262]);ax.set_xlim(0,7);ax.set_ylim(7,0)
    for i,k in enumerate(keys):
        for j,n in enumerate(paths):
            win=routes.get((k,n),{}).get('win','—')
            ax.add_patch(Rectangle((j+.025,i+.04),.95,.92,facecolor=dict((a,c) for a,b,c in legend).get(win,'#e7ecef'),edgecolor='none'))
            ax.text(j+.5,i+.5,{'L':'Л','N':'Н','T':'t','T4':'t₄'}.get(win,'—'),color='white' if win!='—' else gray,ha='center',va='center',fontsize=12,fontweight='bold')
    ax.set_xticks(np.arange(7)+.5,['Tree','Ponds','Sand','UCity¹','Лето','Зима','Rosario'])
    ax.set_yticks(np.arange(7)+.5,labels);ax.tick_params(length=0,pad=6);ax.xaxis.tick_top()
    text(.388,'Л   Лаплас',10.2,green,True)
    text(.388,'t   Стьюдент, ν по данным',10.2,blue,True,x=.241)
    text(.388,'t₄   Стьюдент, ν = 4',10.2,'#597397',True,x=.528)
    text(.388,'Н   Нормальное',10.2,rust,True,x=.766)
    block(.323,'Как читать сравнение','В каждой записи по очереди откладывали четверть временной шкалы. На остальных\nчастях оценивали центр и ширину распределения по каждой оси. Выбирали модель\nс меньшей средней потерей −log p на отложенных данных. Цвет показывает первое\nместо, даже если различие мало. Лето и зима относятся к FoMo.')
    text(.171,'ВЧ — быстрые колебания сигнала, включая вибрацию. В строке глубины использован\nлидарный эталон M3ED. Прочерк означает отсутствие этого сравнения. Ни одна строка\nне позволяет напрямую определить распределение шума отдельного датчика.',10.4,gray)
    text(.092,'¹ UCity — фрагмент 216–335,88 с для одометрии. Для глубины использован отдельный архив M3ED.',9.4,gray)
    finish()
    page(2,'Какая ошибка попадает в какой расчёт')
    block(.849,'1    Координаты трека и глубина в основном графе','Трекер может сдвинуться на несколько пикселей. Тогда глубина считывается\nв соседней точке. В профиле Balanced Observer для ошибки обратной глубины ρ\nиспользуется связь с ошибкой пикселя u. Совместный штраф — Стьюдент с ν = 4.')
    text(.719,r'$e_\rho\approx \nabla\rho^\mathsf{T} e_u+\epsilon_\rho,\qquad \rho=1/Z,\quad \rho_{\rm stereo}=d/(fB)$',15,navy)
    block(.647,'2    Короткие треки KLT и остаточная ошибка диспаратности','Проверка возврата точки отсекает расхождения от 0,5 пикселя. При уточнении\nглубины и движения локальная модель использует 0,6 пикселя для смещения и 0,3\nдля диспаратности. Крупные невязки получают малый вес. Медиана за 10 с снижает\nвлияние отдельных сбоев. Данные KLT не измеряют ошибку CoTracker3 напрямую.')
    block(.485,'3    Гироскоп и поворот','Показания содержат движение, смещение нуля и быстрые колебания. Гироскоп\nучаствует в оценке ориентации, коррекции курса и совместной оценке двух шагов.\nВ окне скоростей расхождение поворотов получает квадратичный штраф с масштабом\n0,0015 рад. Априорный масштаб остаточного смещения нуля равен 0,003 рад/с.')
    block(.322,'4    Акселерометр и изменение скорости','Ускорение переносится в общие оси и интегрируется. Изменение скорости сравнивают\nс визуальным. В окне 3 с совместно уточняют вертикаль, смещения нуля обоих датчиков,\nповорот, скорость и длину шага. Вес зависит от интервала времени Δt в секундах.')
    text(.198,r'$\sigma_{\Delta v}=0.12\sqrt{\Delta t}\ \mathrm{m/s},\qquad \sigma_{b_a}=0.15\ \mathrm{m/s^2}$',14)
    text(.12,'Числа — настройки алгоритма. У робота с RGB-D величину шума глубины нужно измерить\nдля конкретной камеры. Распределение стереодиспаратности на неё переносить нельзя.',10.3,gray)
    finish()
    page(3,'Насколько часто бывают крупные ошибки')
    text(.848,'По горизонтали — размер отклонения от медианы в единицах MAD. По вертикали —\nдоля наблюдений с ещё большим отклонением. Оси каждого сигнала приведены\nк одному масштабу отдельно. Кривые показывают форму распределения.',11.4)
    for i,(k,l) in enumerate([('rotation','Поворот до оптимизации'),('velocity','Изменение скорости'),('disp','Диспаратность относительно LiDAR'),('innovation','Невязка проверки масштаба')]):
        ax=fig.add_axes([.128+(i%2)*.435,.56-(i//2)*.234,.347,.161]);tail(ax,k,l)
        if i==0:fig.legend(*ax.get_legend_handles_labels(),loc='center',bbox_to_anchor=(.50,.272),ncol=4,frameon=False,fontsize=10)
    text(.22,'Как интерпретировать невязку масштаба',12.6,green,True)
    text(.183,'В экспериментальном фильтре сравниваем наблюдение с прогнозом до его обновления.\nДля Sand граница 1% самых крупных отклонений равна 16,2 MAD. Для нормального\nраспределения она составила бы 3,82 MAD, для Лапласа — 6,64. Слабое ускорение\nделает оценку масштаба нестабильной. Этот эффект входит в измеренный разброс.',11.1)
    text(.079,'MAD — медиана абсолютного отклонения от медианы. Участки за правым краем учтены в долях.',9.5,gray)
    finish()
    page(4,'Помогает ли замена штрафа')
    text(.85,'Заменили квадратичные штрафы поворота и изменения скорости в окне 3 с\nна сглаженный L1. Для остальных частей TWIG оставили исходные настройки.\nСравниваем APE после жёсткого совмещения траекторий без смены масштаба.',11.6)
    ax=fig.add_axes([.227,.45,.67,.316])
    delta=[100*(ape[n,'Lboth']/ape[n,'base']-1) for n in paths]
    yy=np.arange(7)
    ax.barh(yy,delta,height=.58,color=[green if x<0 else rust for x in delta])
    ax.axvline(0,color=navy,lw=1)
    for i,v in enumerate(delta):ax.text(v+(.14 if v>0 else -.14),i,f'{v:+.2f}%'.replace('.',','),ha='left' if v>0 else 'right',va='center',fontsize=10.4,color=navy)
    ax.set_xlim(-5.3,10.2);ax.set_axisbelow(True);ax.grid(axis='x',color='#e4ebee');ax.set_yticks(yy,names);ax.invert_yaxis();ax.tick_params(length=0,pad=5)
    ax.set_xlabel('Изменение APE, %     /     левее нуля — лучше',labelpad=9)
    block(.36,'Выигрыш зависит от маршрута','На Ponds ошибка снизилась с 3,854 до 3,729 м, на зимней FoMo с 0,626 до 0,605 м.\nНа Sand она выросла с 3,179 до 3,246 м. На летней FoMo рост на 8% соответствует\nпримерно 1,7 см. Единая замена штрафа пока не оправдана.')
    block(.229,'Что проверено','Сохранённые шаги и треки, 8 156 совпадений по времени с эталоном. Пересчитаны\nокно скоростей и выходные позы. Увеличение числа итераций с 8 до 20 меняет\nAPE менее чем на 1 мм на каждой записи. Это проверка конкретной функции потерь.')
    text(.097,'¹ Для UCity использован только фрагмент. Окна перекрываются, поэтому оценки связаны во времени.',9.5,gray)
    finish()
