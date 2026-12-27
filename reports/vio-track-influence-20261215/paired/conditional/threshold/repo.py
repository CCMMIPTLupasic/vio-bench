from pathlib import Path
src=Path(__file__).absolute().parent
repo=src.parents[4]/'vio-track-influence'/'tools'/'track_influence'
p=repo/'THRESHOLD.md'
p.write_text('''# TWIG-VIO. Сила подавления ненадёжных треков

Изменения изолированы от Balanced. Пример для отдельной сессии из [описания двух решателей](CONDITIONAL.md)

```python
from tools.track_influence import shared_hook

shared_hook.install("shared", reference="start", cutoff=0.85)
```

В отдельном процессе для мягкого варианта укажите `power=8` без cutoff. По умолчанию остаётся линейный вес q.

На выбранной записи M3ED линейный вес даёт 1,9205 м APE, степень 8 даёт 1,8522 м, порог 0,85 даёт 1,8086 м. Средняя ошибка длины за 2,04 с снижается с 25,48 до 20,26 см. Перестановка весов при 0,85 даёт 1,9442 и 1,9204 м, доля выключенных наблюдений увеличивается с 11,9% до 14,3%. У второго решателя самого по себе при 0,85 APE составляет 3,77 м. Выигрыш относится к объединённому выходу.

Единый порог 0,85 ухудшает APE на четырёх из пяти остальных записей по сравнению с линейным q. На Park APE уменьшается, при этом сильнее ошибается длина перемещения. Данные не дают оснований включать порог по умолчанию. Полные метрики сохранены в threshold-20261215.csv и threshold-transfer-20261215.csv.

Архив с кодом и исходными выходами лежит на проектной ВМ в `results/track-influence-20261215/paired/conditional/threshold/twig-threshold-sources.zip`. Дальше приведены инструкции для распакованного архива.

'''+Path('README.md').read_text().split('\n',1)[1])
for k,tag in [('results','threshold'),('transfer','threshold-transfer')]:
 (repo/(tag+'-20261215.csv')).write_text(Path(k+'.csv').read_text())
p=repo/'CONDITIONAL.md'
s=p.read_text()
if 'THRESHOLD.md' not in s:p.write_text(s.rstrip()+'\n\nПродолжение с проверкой степеней веса и жёстких порогов приведено в [THRESHOLD.md](THRESHOLD.md).\n')
