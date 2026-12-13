# Генерация реплик на Tiny Shakespeare

Для всех трёх запусков использованы Python 3.12 и CPU. Корпус [Tiny Shakespeare](https://huggingface.co/datasets/karpathy/tiny_shakespeare) взят из [char-rnn](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt). Во всех опытах обучение проходит на первых 66 221 символах, валидация — на следующих 7 507.

## Проверка готовых моделей

Из каталога lab03 выполните команды ниже. После установки зависимостей проверка работает без сети. Сценарий загружает веса, пересчитывает ошибку валидации и печатает продолжения для четырёх способов декодирования.

```bash
python -m pip install -r requirements.txt
python train.py --experiment scratch --check
python train.py --experiment bpe --check
python train.py --experiment transfer --check --prompt "My lord, "
```

| Режим | Модель | Параметры | PPL |
|---|---|---:|---:|
| scratch | Символьный Transformer | 241 789 | 8,882 |
| bpe | Собственный Transformer с BPE | 3 470 865 | 232,246 |
| transfer | Дообученный GPT-Neo | 3 745 984 | 175,634 |

Напрямую сопоставимы последние две строки. У них общий словарь и 2 368 одинаковых целевых токенов. В первой строке единица предсказания — символ.

## Обучение

```bash
python train.py --experiment scratch
python train.py --experiment bpe --model tokenizer
python train.py --experiment transfer
```

Для дообучения нужны исходные веса [TinyStories-1M](https://huggingface.co/roneneldan/TinyStories-1M). Они загружаются автоматически, локальную копию можно указать через --model. Папка tokenizer содержит конфигурацию и файлы токенизатора.

Запуск без --check обновляет результаты. Файлы *-weights.pt содержат только веса для оценки. Полные контрольные точки с состояниями оптимизатора и расписания создаются во время обучения. В JSON записаны параметры, время, пиковая память процесса, история и все продолжения. Поля token_d1 и token_d2 содержат среднее разнообразие токенов внутри продолжений. Дополнительные поля distinct1 и distinct2 относятся к объединённому набору фрагментов, разделённых пробелами. Графики сохранены в PNG.
