"""Extend the existing experiment topic from saved transfer results."""
import html
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR','/tmp/vio-scale-freeze-mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/scale-freeze-transfer-20261205'
CASES=('park','garden','rosario','terrasentia')
COLORS=dict(raw='#777777',g035_dynamic='#b54a3d',g035_first_proposal='#2871ac',g035_freeze_after5='#228165')
LABELS=dict(raw='Без коррекции',g035_dynamic='Динамика',g035_first_proposal='Первая оценка → const',g035_freeze_after5='5 обновлений → const')


def data():
    p=OUT/'summary.json'
    return json.loads(p.read_text()) if p.exists() else None


def summary():
    if not data():return None
    return 'Масштаб: 28 CPU-replay на Park/Garden/Rosario/Terra завершены. Постоянная поправка достаточна в части маршрутов; универсального улучшения нет. Порог 1м блокирует все обновления на трёх датасетах.'


def plot():
    allrows=data()['runs'];stats={}
    plt.rcParams['svg.fonttype']='none'
    for case in CASES:
        fig,axes=plt.subplots(2,2,figsize=(12,8));ax=axes.ravel()
        zero=None;stats[case]={}
        for policy in COLORS:
            folder=OUT/case/policy
            gain=np.loadtxt(folder/'gain.csv',delimiter=',',skiprows=1,ndmin=2)
            matched=np.loadtxt(folder/'matched_aligned.txt',ndmin=2)
            windows=json.loads((folder/'windows.json').read_text())
            if zero is None:zero=gain[0,0]
            color=COLORS[policy];label=LABELS[policy]
            ax[0].step(gain[:,0]-zero,gain[:,1],where='post',color=color,label=label)
            good=[w for w in windows if w['valid']];values=[w['required_scale_GT_diagnostic'] for w in good]
            ax[1].plot([w['center_s']-zero for w in good],values,'.-',ms=2,lw=.8,color=color,label=label)
            if values:ax[2].hist(values,bins=np.linspace(.5,1.5,41),histtype='step',color=color,label=label)
            ax[3].plot(matched[:,0]-zero,np.linalg.norm(matched[:,1:4]-matched[:,4:7],axis=1),color=color,label=label,lw=.9)
            stats[case][policy]=dict(windows=len(windows),valid_windows=len(values),
                median=float(np.median(values)) if values else None,
                p10=float(np.quantile(values,.1)) if values else None,p90=float(np.quantile(values,.9)) if values else None,
                values_outside_display_histogram=sum(v<.5 or v>1.5 for v in values))
        ax[0].set_title('Применённая поправка: данные метода');ax[0].set_ylabel('Коэффициент для будущих перемещений')
        ax[1].set_title('GT-диагностика: требуемый локальный масштаб');ax[1].set_ylabel('GT chord / estimated chord')
        ax[2].set_title('Гистограмма локального масштаба, 3с окна');ax[2].set_xlabel('GT chord / estimated chord');ax[2].set_ylabel('Число окон')
        ax[3].set_title('Ошибка положения после одного SE(3), scale=1');ax[3].set_ylabel('Ошибка, м')
        for i in (0,1,3):ax[i].set_xlabel('От первой опубликованной позы, с')
        for i in (0,1):ax[i].axhline(1,color='black',ls=':',lw=.7)
        for a in ax:a.spines[['top','right']].set_visible(False)
        ax[0].legend(fontsize=8);fig.suptitle(case+' · одинаковые SP/CT3 + gyro-heading · порог хорды 0,35м');fig.tight_layout()
        fig.savefig(OUT/f'{case}-scale.svg');fig.savefig(OUT/f'{case}-scale.png',dpi=120);plt.close(fig)
        fig,ax=plt.subplots(figsize=(7,5))
        base=np.loadtxt(OUT/case/'raw/matched_aligned.txt',ndmin=2)
        ax.plot(base[:,4],base[:,5],color='black',lw=1,label='GT')
        for policy in COLORS:
            m=np.loadtxt(OUT/case/policy/'matched_aligned.txt',ndmin=2)
            ax.plot(m[:,1],m[:,2],color=COLORS[policy],lw=.8,label=LABELS[policy])
        ax.set_aspect('equal');ax.set_xlabel('X системы оценки, м');ax.set_ylabel('Y системы оценки, м')
        ax.set_title(case+' · отдельное единое SE(3) для каждого выхода');ax.legend(fontsize=8);fig.tight_layout()
        fig.savefig(OUT/f'{case}-trajectory.svg');plt.close(fig)
    (OUT/'window-statistics.json').write_text(json.dumps(stats,indent=2))


def section():
    d=data()
    if not d:return ''
    lookup={(r['case'],r['policy']):r for r in d['runs']}
    h='<section id="scale-freeze-transfer-20261205"><h2>05.12: постоянный масштаб — проверка переноса на остальные датасеты</h2>'
    h+='<p><b>'+summary()+'</b></p><p>Это причинное воспроизведение сохранённых полных траекторий, а не новый GPU-прогон. Исходный метод — SP/CT3, BA со всеми доступными глубинами и gyro-heading, акселерометр выключен. Никакой выбор коэффициента или момента фиксации не использует GT. Камерная калибровка постоянна; меняется только выходной множитель будущих перемещений.</p>'
    h+='<p>Два порога пригодности стереохорды были заданы до расчёта: исходный 1м и ранее исследованный 0,35м. В таблице — 0,35м. Первый const напрямую принимает первую допустимую оценку с прежним ограничением [0,8;1,25]. Второй сохраняет динамический разогрев и фиксирует коэффициент после пяти обновлений. Динамика использует прежнее сглаживание в log-space, α=0,5.</p>'
    h+='<table><tr><th>Датасет</th><th>Без коррекции,м</th><th>Динамика,м</th><th>Первый const,м</th><th>5 → const,м</th><th>Обновлений / GT / входных кадров</th></tr>'
    for case in CASES:
        rs=[lookup[case,p] for p in COLORS]
        h+='<tr><td>'+case+'</td>'+''.join(f'<td>{r["APE_m"]:.4f}</td>' for r in rs)+f'<td>{rs[1]["accepted_windows"]} / {rs[0]["GT"]} из {rs[0]["GT_total"]} / {rs[0]["input_frames"]}</td></tr>'
    h+='</table><p>Один глобальный SE(3), фиксированный масштаб 1, одинаковые отметки GT внутри каждого датасета и штатный рычаг до GT-точки. n=1 на маршрут. Порядок чисел сам по себе не доказывает устойчивость небольших различий.</p>'
    h+='<p><b>Вывод:</b> на Rosario первая постоянная оценка уменьшает ошибку относительно исходной, но её преимущество над динамикой около 3% требует независимой проверки. На Park постоянный вариант сохраняет качество, а динамический ухудшает. На Garden фиксация после пяти обновлений даёт умеренное улучшение. На Terra улучшения нет; пяти пригодных обновлений вообще не накопилось, поэтому последний столбец там остаётся динамическим.</p>'
    h+='<table><tr><th>Датасет</th><th>Первый коэффициент</th><th>Доступен через,с от первой позы</th><th>Коэффициент после 5</th><th>Фиксация через,с</th><th>Пригодно окон при 1м</th></tr>'
    for case in CASES:
        a=lookup[case,'g035_first_proposal'];b=lookup[case,'g035_freeze_after5'];strict=lookup[case,'g100_dynamic']
        h+=f'<tr><td>{case}</td><td>{a["final_gain"]:.6f}</td><td>{a["freeze_time_from_first_pose_s"]:.2f}</td><td>{b["final_gain"]:.6f}</td><td>'+ (f'{b["freeze_time_from_first_pose_s"]:.2f}' if b['frozen'] else 'не зафиксирован')+f'</td><td>{strict["accepted_windows"]}</td></tr>'
    h+='</table><p>На Terra в исходном CSV всего 6 из 40 стереоокон получили метрическую оценку; остальные 34 не прошли сам стереотрекер, с min_inliers=0. После порога 0,35м и доступности осталось 3 обновления. Причина отсутствия выигрыша не установлена одной этой статистикой; слабое покрытие ограничивает выводы.</p>'
    for case in CASES:
        h+='<details><summary>'+case+' — масштаб по времени, гистограмма и траектория</summary>'
        for name in ('scale','trajectory'):
            s=(OUT/f'{case}-{name}.svg').read_text();h+=s[s.index('<svg'):].replace('<svg ','<svg style="max-width:1200px;width:100%;height:auto" ',1)
        h+='</details>'
    h+='<p>Локальный масштаб на графике и в гистограмме — только GT-диагностика: отношение хорд в неперекрывающихся 3с окнах, GT-хорда ≥1м, оценённая ≥0,1м. Это не внутреннее состояние метода. Все окна, включая значения вне показанного диапазона [0,5;1,5], сохранены в windows.json. Временная ось начинается с первой опубликованной позы.</p>'
    h+='<details><summary>Все варианты, включая исходный порог 1м</summary><table><tr><th>Датасет</th><th>Политика</th><th>APE,м</th><th>Пригодно окон</th><th>Конечный gain</th><th>Фиксация состоялась</th></tr>'
    for r in d['runs']:h+=f'<tr><td>{r["case"]}</td><td>{r["policy"]}</td><td>{r["APE_m"]:.6f}</td><td>{r["accepted_windows"]}</td><td>{r["final_gain"]:.6f}</td><td>{r["frozen"]}</td></tr>'
    h+='</table></details><details><summary>Протокол, ресурсы и воспроизведение</summary><p>Источник поз: results/depth-scale-trials-20261203/gpu/jobs/&lt;case&gt;/all/full. Источник метрических окон: anchor-inputs/*-p9-c240-phase0.csv, сохранённый upstream 2b11bb72. Доставка окна моделируется как конец окна + измеренное время его CPU-обработки; центрированная опорная поза ждёт доступного правого соседа. Это модель доступности сохранённых данных, не измерение задержки живого конвейера. Геометрия исходного frontend сохранена. Окна не пересчитаны новым трекером. Для M3ED прежняя отдельная проверка была с другой фазой окон и rig-specific поправкой диспаратности; числа не объединяются в один рейтинг.</p>'
    walls=[r['filter_CPU_wall_s'] for r in d['runs']]
    h+=f'<p>CPU только применение фильтра: {1000*min(walls):.2f}–{1000*max(walls):.2f}мс на сохранённую траекторию. Это не время обработки камеры/стерео/SP/CT3/BA; измерений нового GPU-пика нет (N/A). Пик RAM процесса: {max(r["CPU_process_peak_RSS_MiB"] for r in d["runs"]):.1f}MiB. Подтверждены воспроизведение baseline, неизменность поз префикса, независимая сумма приращений, единые GT и рычаг. Настройки записаны в граф до расчёта; код, source/setup SHA и полные траектории сохранены.</p></details>'
    h+='<p><b>Следующая проверка:</b> проспективный потоковый вариант с фиксированным общим правилом инициализации и проверкой пригодности стереоопоры; не выбирать число обновлений отдельно по GT каждого маршрута. Текущие результаты не доказывают, что одного стереоокна достаточно в любых условиях.</p></section>'
    return h


if __name__=='__main__':plot()
