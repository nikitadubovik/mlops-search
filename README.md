# Semantic Question Search — итоговый проект MLOps

Сервис ищет пять наиболее близких по смыслу вопросов в каталоге из 100 000 заголовков Stack Exchange. Пользователь вводит вопрос на английском, клиент вычисляет эмбеддинг, Triton возвращает ID пяти соседей, клиент показывает заголовки.

## Архитектура

```text
Offline: Stack Exchange → catalog.json → MiniLM → embeddings.npy → FAISS index
Online:  Text → MiniLM (client) → HTTP FP32[384] → Triton / FAISS
                                      ← INT64[5] ←
         IDs → catalog.json → question titles
```

Сервер содержит одну модель Python backend (`search`), которая при инициализации загружает индекс. Нейросеть на сервере не запускается. Поиск выполняется на CPU а не GPU, так как 100 тыс
итераций.
## Данные и эмбеддинги

- Датасет: [sentence-transformers/stackexchange-duplicates](https://huggingface.co/datasets/sentence-transformers/stackexchange-duplicates), конфигурация `title-title-pair`, split `train`.
- Ревизия: `1c9657aec12d9e101667bb9593efcc623c4a68ff` (`dataset_revision.txt`).
- Правило отбора: последовательно обходим пары в зафиксированном порядке, удаляем внешние пробелы, пропускаем пустые и одинаковые заголовки, пары, пересекающиеся с уже выбранным каталогом или исключёнными запросами. Первый заголовок принятой пары входит в каталог, его ID равен порядковому номеру (с нуля). Вторые заголовки первых 20 принятых пар сохраняются как запросы и исключаются из каталога. Остальные вторые заголовки не добавляются на данном шаге. Дедупликация основана на точном совпадении текста после strip, а не на семантическом сходстве.
- Для каждого из 20 запросов ожидаемый ID задан до поиска: соответствующая пара отмечена как дубликат в датасете. Это один известный релевантный объект, а не исчерпывающая разметка всех релевантных вопросов.
- Модель: [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), ревизия `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (`model_revision.txt`).
- Предобработка: заголовок передаётся в SentenceTransformer; используются штатные токенизация, ограничение длины и pooling модели. Эмбеддинги нормализуются до единичной длины (`normalize_embeddings=True`). При построении индекса batch size = 32; клиент использует ту же ревизию и нормализацию.
- Индекс: `faiss.IndexFlatIP(384)`, точный поиск по скалярному произведению. Для нормализованных векторов оно равно косинусному сходству. Порядок векторов соответствует ID каталога. Результаты возвращаются по убыванию сходства.

## Воспроизведение (Windows PowerShell, Docker Desktop в режиме Linux containers)

Команды выполняются из корня репозитория. Нужен Python 3.13 и доступ к Hugging Face и реестру NVIDIA. Модель и датасет публичные, токен HF не обязателен. Файлы данных и индекс генерируются локально, в Git не хранятся.

### 1. Установить зависимости

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Версии окружения зафиксированы в `requirements.txt`. Основные: PyTorch 2.15.0+cpu, sentence-transformers 6.3.0, transformers 5.27.1, datasets 5.2.0, faiss-cpu 1.16.1, NumPy 2.5.5, requests 2.34.2. Triton: `nvcr.io/nvidia/tritonserver:25.08-py3`; версия FAISS в контейнере передаётся из локального окружения при сборке.

### 2. Построить каталог и индекс

```powershell
.\.venv\Scripts\python.exe prepare_data.py
.\.venv\Scripts\python.exe build_embeddings.py
.\.venv\Scripts\python.exe build_index.py
```

Полный каталог: `SIZE = 100000` в `prepare_data.py`. Для прототипа ранее использовалось 1000 объектов. При повторном запуске сохраняются ревизии из файлов проекта.

### 3. Запустить сервер

```powershell
$version = .\.venv\Scripts\python.exe -c "import faiss; print(faiss.__version__)"
docker build --build-arg "FAISS_VERSION=$version" -t mlops-search .
docker run -d --name search-server -p 127.0.0.1:8010:8000 --shm-size=1g --mount "type=bind,source=$PWD/model_repository,target=/models,readonly" --mount "type=bind,source=$PWD/data,target=/data,readonly" mlops-search tritonserver --model-repository=/models
curl.exe -i http://127.0.0.1:8010/v2/models/search/ready
```

После загрузки модели ожидается HTTP 200. Если контейнер с таким именем уже существует, удалите старый контейнер командой `docker rm -f search-server` перед новым `docker run`. Если готовность ещё не достигнута, проверьте `docker logs search-server` и повторите запрос готовности.

### 4. Клиент и тесты

```powershell
.\.venv\Scripts\python.exe client.py
```

Пример запроса: `How to install Python packages?`. Пустая строка завершает клиент.

```powershell
.\.venv\Scripts\python.exe test_server.py
.\.venv\Scripts\python.exe evaluate.py
.\.venv\Scripts\python.exe evaluate_server.py
.\.venv\Scripts\python.exe final_check.py
```

Последняя команда также записывает фактические результаты проверок и сетевой ответ с ID в этот README. Для повторного запуска в отдельном чистом окружении используйте копию репозитория без `.venv` и `data`, удалите прежний контейнер и пройдите шаги 1–4 с начала.

## Результаты полного каталога

| Параметр | Результат |
|---|---:|
| Векторов | 100 000 |
| Размерность | 384 |
| Размер прототипа (1000 векторов) | 1,536 МБ |
| Размер полного индекса | 153,600 МБ |
| Время добавления векторов и записи полного индекса | 0,142 с |
| Эмбеддинги на диске | 153 600 128 байт |
| Индекс на диске | 153 600 045 байт |
| Каталог и запросы на диске | 6 526 827 байт |
| Всего файлов в `data/` | 313 727 000 байт (~313,7 МБ) |
| Память контейнера в покое (`docker stats --no-stream`) | 193,7 МиБ |

Время построения не включает загрузку датасета, чтение массива эмбеддингов и их вычисление. Память — одиночный замер после запуска, не пиковое потребление. Размеры диска не включают Docker-образ, Python-окружение и кэш Hugging Face.

### Проверка качества

На 20 заранее отложенных запросах локальный FAISS и Triton дали одинаковый Hit@5: **60% (12/20)**. Малый размер выборки и неполная разметка ограничивают интерпретацию этой оценки.

Пример промаха:

- Запрос: `Can anyone explain all these Developer Options?`
- Ожидаемый заголовок: `what is the advantage of using the GPU rendering options in Android?`
- Полученная пятёрка: `SharePoint Web Developer`; `What's the difference between dev package and ordinary package?`; `What do gameplay programmers do?`; `What are the advantages of building tools/libs from source?`; `Which word can describe programmer, coder and developer in computer science?`.

Вероятная причина: без упоминания Android заголовок неоднозначен, а модель связывает developer с разработкой ПО. Использование полного текста вопроса могло бы дать дополнительный контекст. FAISS всегда возвращает ближайшие пять объектов, даже если они нерелевантны. Порог сходства не реализован: текущий контракт предусматривает ровно пять ID.

### Задержка HTTP

20 последовательных запросов; эмбеддинги вычислены заранее. Таймер включает отправку и получение HTTP-ответа, но не вычисление эмбеддинга на клиенте.

| Адрес | Средняя задержка | P95 |
|---|---:|---:|
| localhost | 2090,98 мс | 2117,16 мс |
| 127.0.0.1 | 18,63 мс | 37,91 мс |

При переходе на IPv4-адрес задержка снизилась примерно в 112 раз. Точная причина задержки при `localhost` не установлена. Это небольшой последовательный замер, не нагрузочный тест и не оценка пикового throughput.

## Финальная проверка запущенного сервера

<!-- CHECKS_START -->
- Каталог: 100 000 уникальных заголовков и ID; индекс: 100 000 × 384.
- Все 20 отложенных запросов отсутствуют в каталоге.
- Неверная размерность: HTTP 400; следующий корректный запрос успешен.
- Поиск себя: 10/10. Проверенные ID: 83810, 14592, 3278, 97196, 36048, 32098, 29256, 18289, 96530, 13434.
- Hit@5 через Triton: 12/20 (60.0%).
- Сетевые ответы проверены на тип, размерность, допустимость ID и соответствие локальному FAISS (с допуском для равных оценок).

Запрос: `How to install Python packages?`

Ответ `NEIGHBOR_IDS` (INT64[5]): `[81104, 26301, 74179, 68609, 40394]`

1. ID 81104: Python package in ubuntu
2. ID 26301: install python packages for qgis?
3. ID 74179: Problem while installing python modules
4. ID 68609: How do I automatically install missing python modules?
5. ID 40394: Python : Need help in installing it in ubuntu 12.04
<!-- CHECKS_END -->

Воспроизводимость подтверждена в отдельном чистом окружении. Повторно построен индекс из 100 000 векторов, запущен Triton, пройдены все тесты. Hit@5 — 60%.
