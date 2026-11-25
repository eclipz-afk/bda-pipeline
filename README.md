# Риск прекращения активности абонентов по CDR и обращениям в поддержку

Итоговый проект по Big Data для практики 6.1. Пайплайн обучает Random Forest и XGBoost на готовой витрине абонентов, выбирает модель и порог по validation и оценивает результат на более позднем срезе.

## Что предсказывает модель

Метка `churn` равна `1`, если у абонента, активного в предыдущие 30 дней, отсутствуют CDR-события в следующие **14 дней**. Это прокси оттока из Homework07. Бизнес-горизонт курса составляет 30 дней. Переход на него требует новых меток, проверки полноты будущего окна и повторной оценки.

## Установка и запуск

Нужен Python 3.12. Готовый синтетический датасет лежит в `data/modeling_dataset.parquet` и используется при запуске по умолчанию.

PowerShell

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py --config config.json
```

Linux и macOS

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python train.py --config config.json
```

В `config.json` заданы пути, даты срезов, доля validation, seed и параметры моделей. Относительные пути отсчитываются от расположения конфига.

### Docker

Команды для PowerShell из корня проекта.

```powershell
docker build -t bda-churn:practice-6.1 .
New-Item -ItemType Directory -Force artifacts | Out-Null
docker run --rm `
  --mount "type=bind,source=$($PWD.Path)/data,target=/app/data,readonly" `
  --mount "type=bind,source=$($PWD.Path)/artifacts,target=/app/artifacts" `
  bda-churn:practice-6.1 --config config.json
```

## Входная витрина

[Входной Parquet](data/modeling_dataset.parquet) содержит 188 425 строк, по одной на абонента. В Homework05 при очистке CDR в Spark удалили повторы и отфильтровали дефектные записи. После соединения с агрегатами обращений и телеметрии сохранились все 9 227 082 очищенные записи CDR. Из этих источников сформировали десять типов признаков на абонента.

В эксперименте Homework03 salting для десяти самых частых ключей сократил медиану времени агрегации с 0,1106 до 0,0828 с на Spark `local[2]`. Счётчики по абонентам совпали.

| Признак | Смысл | Тип Parquet |
|---|---|---|
| `events_count_30d` | Число CDR-событий за 30 дней | `int64` |
| `active_days_30d` | Число дней с CDR за 30 дней | `int64` |
| `recency_days` | Дни с последнего CDR-события | `int32` |
| `traffic_gib_30d` | Объём передачи данных в GiB | `double` |
| `voice_minutes_30d` | Минуты голосовых вызовов | `double` |
| `charge_sum_30d` | Сумма начислений по CDR | `double` |
| `tickets_count_30d` | Число уникальных обращений | `int64` |
| `quality_tickets_share_30d` | Доля обращений по качеству связи | `double` |
| `traffic_change_ratio_30d` | Относительное изменение трафика между половинами окна | `double` |
| `node_error_rate_mean_30d` | Средняя доля ошибок узлов по доступной телеметрии | `double` |

`subscriber_key` (`string`) идентифицирует абонента, `sample` (`string`) задаёт ранний или поздний срез, `cutoff` (`date32`) хранит дату среза, `churn` (`int32`) хранит бинарную метку. Модель получает только десять столбцов из таблицы. Будущие CDR использованы при подготовке метки.

Перед разбиением оба среза сортируются по `subscriber_key`. Ранний `sample=train` от 2025-11-15 делится стратифицированно по метке с `seed=143`. Поздний `sample=test` от 2025-12-01 сохраняется целиком. Абоненты между выборками не пересекаются.

| Выборка | Срез | Строк |
|---|---|---:|
| Train | 2025-11-15 | 120 913 |
| Validation | 2025-11-15 | 30 229 |
| Test | 2025-12-01 | 37 283 |

Random Forest заполняет пропуски медианами, рассчитанными на train. XGBoost обрабатывает пропуски внутри модели. Оба кандидата обучаются на train. Для каждого порог выбирается по максимуму F1 на validation. Победителя определяет ROC-AUC на validation. На test рассчитываются ROC-AUC и F1 с уже выбранными порогами.

## Результаты запуска

Метрики проверенного запуска в Docker на `modeling_dataset.parquet`. В тестовой выборке 37 283 абонента.

| Модель | ROC-AUC validation | Порог | ROC-AUC test | F1 test |
|---|---:|---:|---:|---:|
| **XGBoost** | **0,76851** | 0,21558 | **0,76412** | 0,46062 |
| Random Forest | 0,76551 | 0,20064 | 0,76078 | **0,46715** |

Для сохранения выбран XGBoost по ROC-AUC на validation. У Random Forest выше F1 на test.

### Артефакты

| Файл | Содержимое |
|---|---|
| `artifacts/metrics.json` | Победитель, его порог, размеры выборок, метрики и матрицы ошибок обеих моделей, пути к файлам запуска |
| `artifacts/runs/<hash>/model.joblib` | Выбранная модель, порядок признаков и порог. Для Random Forest здесь же сохранён обученный `SimpleImputer` |
| `artifacts/runs/<hash>/test_scores.csv` | Одна строка на тестового абонента. Столбцы `subscriber_key`, `cutoff`, `churn`, `score`, `prediction` |

Повторный запуск обновляет `metrics.json` и переиспользует каталог с теми же артефактами. Путь к актуальной таблице скоров указан в `artifacts.test_scores` внутри JSON. Скоры служат для ранжирования риска, их калибровка не проверялась.

```powershell
$metrics = Get-Content artifacts/metrics.json -Raw | ConvertFrom-Json
$metrics | ConvertTo-Json -Depth 7
Get-Content (Join-Path artifacts $metrics.artifacts.test_scores) -TotalCount 6
```

[Схема архитектуры](architecture.md)
