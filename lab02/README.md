# Обработка текста и классификация отзывов

Для запуска из каталога lab02 нужен Python 3.12. Для повторения эксперимента использованы CPU-сборка PyTorch и три потока.

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader punkt_tab brown wordnet names movie_reviews stopwords
python nlp.py
python reviews.py
python verify_bert.py
```

При первом запуске scikit-learn загружает 20 Newsgroups. Для локальных копий можно задать NLTK_DATA и SCIKIT_LEARN_DATA. В nlp-results.json хранятся результаты заданий 1–9, в bag-of-words.csv — полная матрица Brown. У матрицы ошибок в задании 6 строки соответствуют истинным меткам, столбцы — прогнозам, порядок задаёт массив classes.

## Дообучение BERT

Скрипт reviews.py загружает недостающие файлы разбиений. Для проверки сохранённых весов на загруженных данных достаточно verify_bert.py. Чтобы обучить модель заново и перезаписать bert-model и bert-results.json, выполните следующую команду.

```bash
python bert.py --data reviews
```

Файлы в reviews соответствуют трём исходным разбиениям [Rotten Tomatoes](https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes). Из них с seed 32 выбраны 1200, 240 и 400 примеров с равными долями классов. Исходные веса [BERT](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2) загружаются при обучении. Параметр --model позволяет указать локальный каталог.

Лучшая эпоха по F1 на валидации — четвёртая. На тесте верно классифицированы 280 из 400 отзывов. F1 положительного класса равен 0,7087. Веса и токенизатор в bert-model используются также в лабораторной №4.

