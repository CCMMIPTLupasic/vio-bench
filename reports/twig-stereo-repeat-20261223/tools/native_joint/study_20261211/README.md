# CPU-пересчёт исследования 11 декабря 2026

Эти скрипты читают сохранённые результаты одного native joint метода. Они не
запускают нейросети, GPU, ClearML job или установку окружения. Полный архив
отчёта содержит `snapshot`, `reference-snapshot`, исходные кадры, GT, настройки,
траектории, логи и прежние causal scale gain.

В существующем CPU-окружении с NumPy, SciPy, PyYAML, evo и Matplotlib:

```bash
python tools/native_joint/study_20261211/evaluate.py --snapshot /path/snapshot --reference-snapshot /path/reference-snapshot --repo . --out /tmp/joint-evaluation
python tools/native_joint/study_20261211/verify_evo.py --snapshot /path/snapshot --reference-snapshot /path/reference-snapshot --repo . --evaluation /tmp/joint-evaluation --out /tmp/joint-evo.json
```

`scale_compatibility.py` отдельно применяет один исторический ряд поправок
масштаба к visual и joint. Он не оценивает новые gain. `make_report.py` строит
PDF и исходные PNG; `error_diagnostic.py` — ошибки положения и двухсекундные
отношения перемещений к GT. Полные команды есть в `REPRODUCE.md` архива.
`reproduce_archive.py` проверяет SHA256 и пересобирает все CPU-метрики и графики.
Это воспроизведение анализа, а не новый онлайн-прогон метода.

Охват: одна M3ED tree_tunnel по всей длительности, камеры каждый третий кадр;
двухминутные подготовленные FoMo winter/summer; подготовленные Rosario/Garden;
Park — длинный префикс, ограниченный временем GPU. Это не весь корпус датасетов.
