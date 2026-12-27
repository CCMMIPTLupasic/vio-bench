from pathlib import Path
p=Path("report.py")
lines=p.read_text().splitlines()
for i,line in enumerate(lines):
    if 'page(4,' in line:
        lines[i+1]="         'На M3ED у 2 333 из 31 255 наблюдений отклонение от эталонной эпиполярной линии превысило 3 пикселя.')"
    if 'page(5,' in line:
        lines[i+1]="         'Один и тот же сдвиг на последнем кадре мог появиться сразу или нарастать при каждом уточнении.')"
    if 'page(6,' in line:
        lines[i+1]="         'После трекинга смещали четверть точек на 10 пикселей. Начальные координаты и видимость сохраняли.')"
    if 'page(7,' in line:
        lines[i+1]="         'В замер входят SuperPoint, CoTracker3, расчёт стереоглубины и оценку позы. Запуски выполнялись по одному.')".replace("оценку","оценка")
    if "end('02-ape'" in line:
        lines[i]="    end('02-ape','CT3 добавляет к Student-t вес от трекера. TWIG добавляет к Student-t разброс и группы движения. Прочие этапы оценки позы сохранены.')"
p.write_text('\n'.join(lines)+'\n')
