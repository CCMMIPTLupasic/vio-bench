from fit_conditional import read,routes
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#50677b','ytick.color':'#50677b','xtick.labelsize':10,'ytick.labelsize':10,'axes.labelcolor':'#50677B'})
navy='#142D42'; green='#007565';rust='#B54D22'; gray='#50677B';blue='#3269AB'
names=['Tree Tunnel','Ponds','Sand','UCity¹','FoMo лето','FoMo зима','Rosario 03']
R={(r['route'],r['model']):r for r in read('results.csv')}
def text(y,s,size=11.7,c=navy,b=False,x=.067):
    fig.text(x,y,s,ha='left',va='top',fontsize=size,color=c,fontweight='bold' if b else 'normal',linespacing=1.38)
def page(i,title):
    global fig
    fig=plt.figure(figsize=(9.4,11.8))
    text(.956,'TWIG-VIO    /    ПЕРЕМЕННАЯ ДИСПЕРСИЯ                                              21 ДЕКАБРЯ 2026',10,green,True)
    text(.914,title,21.5,navy,True)
    text(.044,'CPU   /   KLT   /   7 записей   /   проверка на отложенных маршрутах',9,gray)
    text(.044,f'{i}    /    4',9,gray,x=.858)
def finish():
    doc.savefig(fig);plt.close(fig)
def block(y,title,body):
    text(y,title,12.5,green,True)
    text(y-.037,body,11.2)
def style(ax):
    ax.tick_params(length=0,pad=6);ax.set_axisbelow(True);ax.grid(axis='x',color='#dce6ec')
def fmt(a,d=1):return f'{a:.{d}f}'.replace('.',',')
with PdfPages('TWIG-conditional.pdf') as doc:
    page(1,'Меняется ли шум во время движения?')
    text(.853,'Да. В течение одной секунды быстрые колебания IMU часто близки\nк нормальному распределению. Если смешать спокойные и шумные\nучастки, большие отклонения встречаются чаще.',12.3,green,True)
    text(.755,'Где нормальная модель точнее Лапласа',13,navy,True)
    text(.72,'Число побед из 21 сравнения для каждого датчика  ·  7 записей × 3 оси',10.6,gray)
    ax=fig.add_axes([.337,.404,.561,.244]);y=np.arange(4)
    for i,(tag,label,col) in enumerate([('acc_hf','Акселерометр',green),('gyro_hf','Гироскоп',blue)]):
        a=[sum(float(r[k])<0 for r in read(file) if r['task']==tag) for file,k in [('mixture.csv','global_N_minus_L'),('mixture.csv','local_N_minus_L'),('packets.csv','local'),('packets.csv','rolling')]]
        yy=y+(i-.5)*.34
        ax.barh(yy,a,height=.29,color=col,label=label)
        for u,v in zip(yy,a):ax.text(v+.32,u,str(v),color=col,va='center',fontsize=10,fontweight='bold')
    ax.set_yticks(y,['Вся запись','Отдельные секунды','Текущая пара шагов','Пара шагов и история'])
    ax.set_xlim(0,22);ax.set_xticks([0,5,10,15,21]);ax.invert_yaxis();style(ax)
    ax.legend(loc='lower left',bbox_to_anchor=(-.05,1),frameon=False,ncol=2,fontsize=10)
    block(.347,'Как оценивали разброс','В каждой тройке отсчётов сравнивали центральное значение с интерполяцией\nмежду крайними. На одной половине троек оценивали центр и ширину распределения,\nна другой проверяли прогноз. В последнем режиме добавляли завершённые пары\nшагов за последнюю секунду. На M3ED пара шагов занимает 0,24 с.')
    block(.187,'Что это говорит о смеси распределений','На акселерометре граница 1% крайних отклонений снизилась с 6,35 до 4,13 MAD\nпосле локальной нормировки, на гироскопе с 5,71 до 4,12. У нормального закона\nэтот показатель равен 3,82, у Лапласа 6,64. Экспоненциальный закон для самой\nдисперсии однозначно не подтвердился.')
    finish()
    page(2,'Что помогает предсказывать ошибки')
    text(.853,'Для быстрого шума датчиков полезнее знать недавние вибрации. Для разницы\nмежду визуальной и инерциальной скоростью полезнее признаки движения.',12.1,green,True)
    text(.772,'Сколько записей выиграли от учёта каждого набора признаков',12.4,navy,True)
    tasks=['rotation','velocity','innovation','KLT','gyro_hf','acc_hf']
    data={(r['task'],r['features']):int(r['better']) for r in read('summary.csv') if r['hold']=='route'}
    ax=fig.add_axes([.302,.443,.606,.25])
    arr=np.array([[data[k,tag] for tag in ('motion','vibration','scene','all')] for k in tasks])
    from matplotlib.colors import LinearSegmentedColormap
    ax.imshow(arr,cmap=LinearSegmentedColormap.from_list('teal',['#f0f3f6','#b0d7d4','#007565']),vmin=0,vmax=7,aspect='auto')
    ax.set_xticks(range(4),['Движение','Вибрации','Сцена','Вместе']);ax.xaxis.tick_top()
    ax.set_yticks(range(6),['Поворот','Скорость','Проверка масштаба','Проекция KLT','Гироскоп, ВЧ','Акселерометр, ВЧ'])
    for i,row in enumerate(arr):
        for j,val in enumerate(row):ax.text(j,i,f'{val} / 7',ha='center',va='center',color='white' if val>5 else navy,fontweight='bold',fontsize=11)
    ax.set_xticks(np.arange(4)-.5,minor=True);ax.set_yticks(np.arange(6)-.5,minor=True)
    ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='both',length=0,pad=7)
    text(.412,'Критерий — меньшая средняя потеря −log p на отложенной записи по сравнению\nс постоянной шириной распределения Стьюдента при ν = 4. ВЧ — быстрые колебания.',10.1,gray)
    block(.321,'Что входит в модель','Движение описывают скорость, модуль средней угловой скорости и отклонение\nмодуля среднего ускорения от g. Для сцены берём медианную глубину, разброс\nобратной глубины и число направленных соответствий. Вибрации оцениваем\nпо быстрым колебаниям обоих датчиков.')
    block(.166,'Почему остаются тяжёлые хвосты','Разброс зависит от условий, но в разности двух оценок движения остаются ошибки\nориентации, привязки точек и глубины. С учётом всех признаков Лаплас всё ещё\nточнее нормального закона для поворота и скорости на семи записях из семи.')
    finish()
    page(3,'Когда масштаб легче проверить')
    text(.85,'На Sand при сильном вращении разброс невязки масштаба примерно втрое\nменьше, чем при слабом. При близких скоростях разница сокращается.',12.2,green,True)
    text(.768,'Разброс невязки при движении быстрее 0,5 м/с, п. п.',12.7,navy,True)
    rows={r['route']:r for r in read('angular.csv') if r['subset']=='moving'}
    ax=fig.add_axes([.215,.377,.681,.314]);y=np.arange(7)
    for i,(k,l,col) in enumerate([('low','Нижняя четверть по вращению',gray),('high','Верхняя четверть',green)]):
        a=[float(rows[n][k])*100 for n in routes];yy=y+(i-.5)*.35
        ax.barh(yy,a,height=.302,color=col,label=l)
        for u,v in zip(yy,a):ax.text(v+.43,u,fmt(v),color=col,va='center',fontsize=9.4)
    ax.set_xlim(0,42);ax.set_xticks([0,10,20,30,40]);ax.set_yticks(y,names);ax.invert_yaxis();style(ax)
    ax.legend(loc='lower left',bbox_to_anchor=(-.05,1),frameon=False,ncol=2,fontsize=9.7)
    text(.332,'Измеряем медианное абсолютное отклонение (MAD) разности между наблюдением\nмасштаба и прогнозом фильтра диспаратности. Модуль вращения учитывает три оси.\nЧетверти определены отдельно для каждой записи.',10.1,gray)
    block(.225,'Проверка с учётом скорости','В пяти диапазонах близких скоростей сравнили сильное и слабое вращение.\nМедианное отношение разбросов оказалось ниже единицы на 6 из 7 записей.\nНа Sand оно составило 0,60, на UCity 1,06. Это связь внутри записей. Она сама\nпо себе не доказывает, что поворот повышает точность оценки масштаба.')
    text(.084,'¹ UCity — отрезок 216–335,88 с. Это разброс сигнала проверки, а не процент ошибки траектории.',9.4,gray)
    finish()
    page(4,'Как переменные веса влияют на APE')
    text(.853,'При обучении на других записях выигрыш составил до 2,42%. Когда исключили\nвесь проверяемый датасет, улучшение сохранилось на 3 из 7 записей.',12,green,True)
    text(.769,'Изменение APE относительно TWIG strict, %   /   левее нуля лучше',12.3,navy,True)
    ax=fig.add_axes([.23,.406,.669,.289]);y=np.arange(7)
    for i,(m,l,col) in enumerate([('combo_rv','Исключена запись',green),('combo_family','Исключён датасет',blue)]):
        a=[float(R[n,m]['delta_pct']) for n in routes];yy=y+(i-.5)*.35
        ax.barh(yy,a,height=.28,color=col,label=l)
        for u,v in zip(yy,a):ax.text(v+(.065 if v>0 else -.065),u,fmt(v,2),ha='left' if v>0 else 'right',color=col,va='center',fontsize=9.2)
    ax.set_xlim(-4.05,2.1);ax.set_xticks(np.arange(-4,3));ax.set_yticks(y,names);ax.invert_yaxis();style(ax)
    ax.axvline(0,color=navy,lw=.8);ax.legend(loc='lower left',bbox_to_anchor=(-.03,1),frameon=False,ncol=2,fontsize=10)
    block(.353,'Как меняли веса','Снижали вес при росте ожидаемого разброса. Для поворота сравнивали с постоянной\nмоделью, для скорости и проверки масштаба — с медианой прогноза за последние\n6 с. Множитель ограничен диапазоном от ¼ до 4. Сочетание выбрали после сравнения\nвариантов на этих же данных. Для подтверждения нужны новые поездки.')
    block(.193,'Почему оставляем исходную конфигурацию','На Ponds APE снизилась с 3,854 до 3,761 м, но 95-й процентиль ошибки вырос\nс 6,283 до 6,701 м. На Tree Tunnel и обеих FoMo разница по APE меньше 1 мм.\nВ расчёте сохранены треки, ориентации до окна и исходная калибровка.')
    text(.081,'¹ UCity — фрагмент. APE — среднеквадратичная ошибка положения после совмещения без смены масштаба.',9.2,gray)
    finish()
