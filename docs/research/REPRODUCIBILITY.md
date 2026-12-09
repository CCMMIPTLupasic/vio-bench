# Воспроизводимость и состояние кода

## Что проверяется из чистого clone

В `main` есть ранние OpenVINS/ORB-SLAM3/DBA-Fusion адаптеры и общий оценщик. Из этой документационной ветки также доступны все 210 строк CPU transfer, выбранные KG claims и агрегаты остальных исследований. Для чтения JSON/CSV не нужны модели, GPU или доступ к KG.

```bash
python3 - <<'PY'
import csv, json
from pathlib import Path
p = Path('docs/research/evidence')
rows = list(csv.DictReader((p / 'transfer/all-metrics.csv').open()))
assert len(rows) == 210
assert len({(r['case'], r['backbone'], r['heading'], r['scale']) for r in rows}) == 210
print('replays:', len(rows))
print('source checks:', json.loads((p / 'transfer/verification.json').read_text()))
PY
```

Для синтетической проверки исторического оценщика: `pixi install`, затем `pixi run test-eval`. Это не проверка свежего SP+CT3 runtime. Документационная правка не меняет численный код методов.

## Что требует архивов

Полный повтор CPU replay требует готовых TUM-потоков, matched-GT, stereo anchors и recorded TF из соответствующего source archive. Bias-пробы дополнительно требуют сохранённых окон треков, depth и IMU. В [archives.json](evidence/archives.json) сохранены названия и SHA256 локальных архивов проекта; публичного URL для них здесь нет.

CSV/JSON в Git позволяют проверить таблицу и агрегацию, но не заменяют эти входы. Пересчёт APE для всех 210 сохранённых выходов и хеши 103 исходных файлов выполнены при подготовке [transfer verification](evidence/transfer/verification.json). Наличие verification — запись выполненной проверки, а не утверждение, что raw inputs доступны каждому читателю GitHub.

## Граница опубликованного runtime

Проверены `main 45dcb48`, `device-sync c30a9ec`, `m3ed-direction d3c3587` и ветки механизмов глубины. [Карта кода](METHODS.md#где-лежит-код) отделяет:

- baseline адаптеры в `main`;
- ранний LEAP stereo-wrapper и дополнительные baseline в device-sync;
- OnlineHeading / native-LK / joint-gate генераторы в поздней ветке;
- актуальный SP+CT3 RGB-D core и некоторые tight-gyro runners в отдельном рабочем комплекте VM.

Свежий generator не гарантирует, что весь численный runtime опубликован рядом. Самодостаточный перенос позднего core в Git ещё требуется. При нём нужно сохранить исходный tree/hash, сторонние лицензии, imports, параметры/веса, CPU preflight и парное воспроизведение archived controls. Эта документационная правка не подменяет такой перенос копированием произвольной старой версии.

## Контракт честного сравнения

1. Идентификатор записи, source timestamps, кадры, source/depth hashes и калибровка фиксируются до запуска. `garden_small` не заменяет `garden_large`.
2. Фиксируются реально использованные потоки: cam0/cam1, stereo или registered depth, gyro/accel, рамки камеры/body и плечо до GT-маркера.
3. Метрическая APE: одинаковые GT times, одна SE(3), scale1. Sim(3), oracle-scale и GT rotation substitutions — отдельная диагностика.
4. Сбои и покрытие публикуются вместе с качеством. Короткий удачный префикс не считается полным прогоном.
5. Prefix-causal output replay, fixed-lag backend и frontend с окном/lookahead обозначаются отдельно. Старую позу, исправленную после поездки, нельзя выдавать за ранее опубликованный онлайн-выход.
6. Cached VO time не равно полному SP+CT3 inference time. GPU/CPU, разрешение, число точек, network inference, BA, setup и запись файлов должны иметь явные границы измерения.
7. Bias prior, шум stereo и thresholds — предположения модели, пока их доверие не откалибровано. GT не выбирает параметры метода.

## Следующий benchmark FoMo

Первый case: `data/2025-10-14/green_2025-10-14-13-51/`, native stereo около10Гц + VectorNav200Гц. Контроли: visual, H, H+S1, C10+S1; оба режима all/late, без dataset-specific выбора победителя. Кандидаты сезонного переноса — Green/Jan29 и Green/Jun26; пока не тестировались.

До APE нужно подтвердить origin GT, lever, направление TF и уже применённую коррекцию задержек. Quaternion GT — заглушка. Полный native SP+CT3 требует готового runtime и вычислительного исполнителя; текущая CPU-проба этой зависимости не снимает.
