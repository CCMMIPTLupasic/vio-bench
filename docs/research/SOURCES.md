# Источники и уровень доказательств

Срез документации: **09.12.2026**. Свежий clone кода не содержит приватный живой KG: он хранится отдельно от истории runtime. Экспорт выбранных метаданных находится в [kg-records.json](evidence/kg-records.json). Там 32 карточки с ID, датой, status, review, claim и SHA256 исходного текста. Поле `metadata_author` не подтверждает авторство пользователя.

## На что опирается каждый раздел

| Материал | Источник | Что действительно проверено |
|---|---|---|
| Текущие методы и ветки | Деревья Git с pinned SHA в [METHODS](METHODS.md) | Наличие названных файлов/каталогов; свежие VM runners не выданы за опубликованные |
| Пятизаписный transfer | [210 metrics CSV](evidence/transfer/all-metrics.csv), [results](evidence/transfer/results.json), [summary](evidence/transfer/summary.json), [protocol](evidence/transfer/protocol.md) | Полные replay фиксированных потоков, source reconstruction, prefix и rescore checks |
| Bias / история точки | [Сводка](evidence/bias/summary.json), [проверки](evidence/bias/verification.json) | CPU-оптимизация восьми M3ED окон и noise sensitivity; не full-route APE |
| Joint uncertainty / model selection | [Сводка](evidence/bias-refinement/summary.json), [проверки](evidence/bias-refinement/verification.json) | Реальные окна + синтетика; отрицательный fresh-query transfer и контрпример bias сохранены |
| Поздние native результаты | Findings в [KG snapshot](evidence/kg-records.json) | В этой правке читаются датированные claims; новые native jobs не выполнялись |
| FoMo | [CPU probe](evidence/fomo.json), [verification](evidence/fomo-verification.json), [статья](https://journals.sagepub.com/doi/full/10.1177/02783649261491481) | Доступность входов, position-only GT, классический smoke; SP+CT3 APE отсутствует |
| Ранние baseline | README commit45dcb48 → [legacy-baselines](../legacy-baselines.md) | Исторические цифры сохранены, в этой правке не пересчитаны |

## Происхождение идей автора

- Октябрьская линия tall-grass / stereo-speed и уточнение «это классическая схема» восстановлены из датированной агентской заметки `memory/far-landmarks-grass.md` общего контекста проекта. Это пересказ сохранённого разговора; исходный chat log к Git не приложен.
- Требования online-выхода, sensor provenance и синхронизированного видео явно записаны как пожелания пользователя в KG decision-карточках.
- Предложения о минимальном bias-окне, координации ошибок и широком transfer взяты из доступного текущего диалога. Короткие первичные выдержки включены в [IDEAS](IDEAS.md). Даты исходных старых сообщений не придуманы: при отсутствии timestamp указан день фиксации.
- History weighting, joint covariance, competing bias/clock/disparity и C10 — исследовательские предложения агента в ответ, а не автоматически мысли автора.

## Как читать статусы

`supported` в KG означает поддержку конкретной формулировки в конкретном опыте; `refuted` — неудачу заявленного критерия, а не всего научного подхода. `review: draft` сохраняется как статус источника и не превращается в «проверено человеком». Результаты этой документации также остаются исследовательскими.

Не смешиваются: измеренная APE и локальная ошибка вращения; native GPU job и CPU replay; shape после Sim(3) и метрическая точность; гипотеза и физически идентифицированная причина. `proj://...` в исходных материалах — внутренний locator, не публичная download-ссылка.

Новые CPU transfer / refinement / FoMo результаты здесь опираются на их файлы и отчёты. Наличие соответствующих карточек в живом KG не предполагается: в рамках этой уборки KG не изменялся.
