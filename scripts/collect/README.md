# Polotno — збір датасету українського мистецтва

Кожен етап — окремий скрипт: читає результат попереднього з диска і пише свій.
Усі дані лягають у `polotno_data/`.

## Встановлення
```bash
pip install -r requirements.txt
```
У `settings.py` вкажи свій `CONTACT` — Wikimedia вимагає email в User-Agent.

## Запуск
```bash
python collect_artists.py    # artists.csv — автори, QID, національність
python collect_wikiart.py    # wikiart_works.csv — твори, стиль, жанр, рік
python collect_wikidata.py   # wikidata_works.csv — рух, дата
python collect_texts.py      # texts.csv — біографії з Wikipedia та UArtLib
python build_dataset.py      # artworks.csv / .parquet + зображення
```

Або все разом:
```bash
python main.py               # обсяг за SAMPLE_MODE
python main.py --full        # повний збір
```

`collect_artists.py` запускається першим. Наступні три незалежні між собою,
`build_dataset.py` потребує щонайменше `collect_wikiart.py`.

## Обсяг
- Тест: `SAMPLE_MODE = True` у `settings.py` — береться `SAMPLE_SIZE` авторів.
- Повний: `SAMPLE_MODE = False` або прапорець `--full`.
- Частково: `python collect_wikiart.py --limit 20`.

## Продовження після збою
Скрипти збору пишуть кожного автора на диск одразу і ведуть чекпойнт `*.done`.
Якщо зникла мережа — просто запусти той самий скрипт ще раз, він продовжить з місця
зупинки. `build_dataset.py` пропускає вже завантажені зображення.

Щоб почати етап з нуля, видали його `.csv` і `.done`.

Якщо WikiArt часто рве з'єднання, збільш `REQUEST_DELAY` у `settings.py`.

## Ліцензії
WikiArt — лише академічне використання; Wikidata/Commons — CC; Wikipedia — CC BY-SA.
