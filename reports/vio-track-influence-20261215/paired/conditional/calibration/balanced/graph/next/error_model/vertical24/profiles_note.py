from common import *
import style as s
from style import fmt,txt,teal,blue,navy,gold,muted,sky
def pages(page,end,call,bars,legend,axes,values,labels):
    def val(profile,variant='main'):
        u=read('stream3.csv')
        return np.array([float(next(r for r in u if r['profile']==profile and r['ds']==n and r['variant']==variant)['ape']) for n in routes])
    page(7,'Дополнительный профиль','Фильтр наклона помогает на летнем FoMo',
         'В balanced-observer добавили оценку дрейфа наклона и смещений датчиков. В остальном оба профиля одинаковы.')
    orig=val('balanced-turn-check');prior=val('balanced-velocity');new=val('balanced-observer')
    sets=[('balanced-velocity',blue,prior),('balanced-observer',teal,new)]
    legend(sets,step=.235)
    bars([.085,.325,.385,.335],[1,2],sets,'FoMo · APE, м   ↓')
    txt(.538,.681,'Как меняется вес фильтра',13,teal,True)
    txt(.538,.605,r'$w=\dfrac{v^2}{v^2+0{,}5^2}\,\dfrac{1}{1+(n/2)^2}$',17,navy)
    txt(.538,.470,'v — скорость за последние 5 с, м/с. Величина n\nпоказывает, как сильно меняются соседние\nизмерения акселерометра за 3 с, м/с².',10.9,navy)
    txt(.538,.316,'На малой скорости и при сильной вибрации\nбольше доверяем исходной поправке наклона.',11,navy)
    txt(.055,.175,'У дополнительного профиля APE на Tree Tunnel выше на 2,5 мм. На Park ошибка снизилась на 2,5 мм. На Rosario и Garden разница до 1 мм.',10.45,navy,True)
    end('Вес интерполирует медленные поправки наклона. Наблюдатель использует окно 6,5 с. Коэффициенты выбирали на этих маршрутах.')
    page(8,'Устойчивость к выбору точек','Оба профиля сохраняют выигрыш на Tree Tunnel и FoMo',
         'Столбцы показывают снижение APE в процентах относительно balanced-turn-check с тем же числом точек.')
    ax=axes([.094,.33,.833,.334])
    groups=[]
    for i,(tag,c,k,v) in enumerate([('Velocity · 100',blue,'balanced-velocity','main'),('Velocity · 121',sky,'balanced-velocity','wide'),('Observer · 100',teal,'balanced-observer','main'),('Observer · 121','#6abeb5','balanced-observer','wide')]):
        change=(1.-val(k,v)/val('balanced-turn-check',v))*100.
        ax.bar(np.arange(6)+(i-1.5)*.182,change,color=c,width=.17)
        groups.append((tag,c,0))
    legend(groups,step=.225)
    ax.axhline(0,color=navy,lw=.8);ax.set_xticks(np.arange(6),labels,size=10)
    ax.set_ylabel('Снижение APE, %',size=10);ax.set_ylim(-1.5,23)
    txt(.055,.203,'На Garden знак эффекта зависит от настроек. С 121 точкой у Observer ошибка выросла на 0,2 мм, у Velocity снизилась на 3,3 мм.',10.65,navy,True)
    txt(.055,.151,'При смене числа точек меняется визуальный граф. Записи, калибровка и условия оценки остаются теми же.',10.5,muted)
    end('Это повторная проверка на тех же маршрутах. Она не позволяет оценить качество на новой местности.')
