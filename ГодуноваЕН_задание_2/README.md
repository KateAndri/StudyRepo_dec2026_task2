# Годунова Е. Н. Задание 2

Локальный поиск по документам. Таблица из пяти вопросов и вывод находятся в разделах 6 и 7 ноутбука.

## Документы

К [материалам семинара](https://github.com/KateAndri/StudyRepo_dec2026_task2) добавлены четыре документа.

- `календарь_эпидсезона.txt` — пиковые недели по [данным задания 1](данные/peak_forecast.csv).
- `анемия.txt` — памятка по материалам [ВОЗ об анемии](https://www.who.int/ru/news-room/fact-sheets/detail/anaemia).
- `мигрень.txt` — памятка по материалам [ВОЗ о головных болях](https://www.who.int/ru/news-room/fact-sheets/detail/headache-disorders).
- `проверка_слуха.txt` — памятка по материалам [ВОЗ о потере слуха](https://www.who.int/ru/news-room/fact-sheets/detail/deafness-and-hearing-loss).

Из семинара взяты клинические рекомендации Минздрава России `орви_мз.pdf` и три учебных текста `артериальная_гипертензия.txt`, `сахарный_диабет_2_типа.txt`, `хобл.txt`.

## Запуск

В папке задания выполните команды для Python 3.11 или 3.12.

```bash
python -m venv .venv
source .venv/bin/activate  # в Windows вместо этой команды запустите .venv\Scripts\activate
python -m pip install -r requirements.txt
jupyter notebook задание_2_локальный_rag_СТУДЕНТ.ipynb
```

Запустите все ячейки сверху вниз. При первом запуске скачаются две модели, около 3 ГБ. Раздел 3 заново собирает базу. После этого для диалога в терминале можно запустить `python спросить_бота.py` в том же окружении.
