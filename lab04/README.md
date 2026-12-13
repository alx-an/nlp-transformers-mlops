# REST API для определения тональности

Сервис использует обученную в лабораторной №2 модель BERT для коротких англоязычных отзывов о фильмах. Веса и токенизатор находятся в model. Swagger UI 5.27.1 загружается из static. После сборки доступ в интернет не требуется.

## Запуск в Docker

Выполните из каталога lab04 с установленным Docker Engine или Docker Desktop в режиме Linux.

```bash
docker build -t itmo-bert:1.0 .
docker run -d --name lab4 -p 127.0.0.1:8000:8000 itmo-bert:1.0
docker logs lab4
```

Дождитесь сообщения Application startup complete. Откройте [Swagger UI](http://localhost:8000/docs) или [проверьте состояние](http://localhost:8000/health). Для повторного запуска существующего контейнера используйте `docker start lab4`, для остановки — `docker stop lab4`.

## Запрос

В Swagger UI раскройте POST /predict, нажмите Try it out, введите тело запроса и нажмите Execute.

```json
{"text":"The jokes fall flat and the story drags."}
```

Сервис принимает одну строку длиной от 1 до 2 000 символов после удаления крайних пробелов. Токенизатор оставляет до 80 токенов, включая специальные. Пустая строка, число и лишние поля дают HTTP 422.

При HTTP 200 поле label содержит класс, confidence — его вероятность, p_positive — вероятность положительного класса. Поле inference_ms включает токенизацию и вычисление прогноза на CPU. Вероятности отражают оценку модели и не гарантируют правильность ответа.

## Проверка с хоста

```bash
python -m pip install requests==2.32.5
python test_api.py
python client.py
```

Первый скрипт сравнивает вероятности с результатами лабораторной №2 и проверяет ограничения схемы. Второй отправляет три запроса для прогрева и измеряет 30 последовательных запросов в одной HTTP-сессии.

## Запуск без контейнера

Для Python 3.12 на x86-64 можно установить зависимости и запустить сервер из того же каталога при свободном порте 8000.

```bash
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Модель основана на [BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) и дообучена на [Rotten Tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes). Статические файлы [Swagger UI](https://github.com/swagger-api/swagger-ui/tree/v5.27.1) распространяются с лицензией в каталоге static.
