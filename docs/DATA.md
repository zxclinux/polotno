# Polotno — дані

Сирі дані лежать у `data/raw/` (2 ГБ, не в git). Скрипти, якими їх зібрано, — у
`scripts/collect/` (у git). Артефакти для застосунку (`app/data/`) будуються з сирих даних
у T0 і далі, див. «Що треба зробити з даними».

## Розкладка `data/raw/`
```
data/raw/
├── polotno_data/
│   ├── artists.csv           # 102 автори
│   ├── wikiart_works.csv     # 9053 твори з WikiArt (до злиття й дедуплікації)
│   ├── wikidata_works.csv    # 1600 творів з Wikidata
│   ├── texts.csv             # біографії 80 авторів (Wikipedia, UArtLib)
│   ├── artworks.csv          # 8026 творів після злиття й дедуплікації (результат build_dataset.py)
│   ├── artworks.parquet      # те саме в parquet
│   ├── artworks_clean.csv    # 8026 творів після чистки в ноутбуці (+ nationality) — основне джерело
│   ├── clip_embeddings.npz   # CLIP-ембедінги зображень
│   ├── images/               # 10460 jpg, ім'я = N.jpg
│   └── *.done                # чекпойнти скриптів збору
├── survey/survey_responses.csv   # опитування (містить імена й email — лише локально)
└── notebooks/polotno_analysis.ipynb  # EDA, чистка, CLIP, кластеризація (K-Means/HDBSCAN/GMM)
```
Шляхи в CSV і в `clip_embeddings.npz` — відносні до `data/raw/` (`polotno_data\images\N.jpg`,
з Windows-слешами).

## Твори — `artworks_clean.csv`
Колонки: `artist_qid, artist_name, title, year, style, genre, image_url, source, image_path, nationality`.

| Поле | Заповненість | Примітка |
|---|---|---|
| `image_path` | 7850 / 8026 | 176 творів без зображення |
| `genre` | 93,3 % | 152 унікальні значення |
| `year` | 87,2 % | 1696–2023, float |
| `style` | 74,6 % | 166 унікальних значень |
| `nationality` | 100 % | з `artists.csv` |
| `source` | — | `wikiart` 7213, `wikidata` 813 |

`movement` прибрано в ноутбуці (майже порожнє). **Стабільного id немає**: номер `N` в імені
файлу — індекс рядка до дедуплікації, тож він є лише в творів із зображенням.

## Ембедінги — `clip_embeddings.npz`
- Модель: `openai/clip-vit-base-patch32`, `get_image_features`, 512d.
- Ключі: `emb` — `(8039, 512) float32`; `paths` — `(8039,)` шлях до зображення.
- **Не нормалізовані** (норма 7,6–12,3) — нормалізувати L2 перед косинусною подібністю.
- 7850 векторів відповідають творам з `artworks_clean.csv` (зв'язок через `image_path`);
  189 зайвих — зображення, викинуті дедуплікацією.
- PCA-50, 2D-координати й палітрових ознак у файлі **немає** — рахуються в T0/T4/T5.

## Опитування — `survey/survey_responses.csv`
23 респонденти × 21 колонка (Google Forms, роздільник множинного вибору `;`):
- час відповіді; ім'я; рівень знань (3 варіанти);
- напрями, жанри, епоха, настрій/колір — множинний вибір (основа для плиток онбордингу T4);
- вільний опис уподобань;
- 12 оцінок творів 1–5 (`Наскільки тобі подобається цей твір?`, `.1` … `.11`) → 276 трійок;
- необов'язковий email.

Оцінені твори — за номером зображення `N` (`polotno_data/images/N.jpg`), у порядку колонок:

| Колонка | N | Твір |
|---|---|---|
| `…цей твір?` | 13 | Ivan Rutkovych — Three Angels (1699) |
| `.1` | 78 | Dmitry Levitzky — Portrait of Alexander Kokorinov… (1769) |
| `.2` | 192 | Vladimir Borovikovsky — Lizanka and Dashenka (1794) |
| `.3` | 393 | Ivan Aivazovsky — The gale on sea is over (1839) |
| `.4` | 1402 | Arkhyp Kuindzhi — View of the Isaac Cathedral at Moonlight Night (1869) |
| `.5` | 2010 | Ilya Repin — A. Pushkin on the act in the Lyceum… (1910) |
| `.6` | 2617 | Kazimir Malevich — Suprematism with Blue Triangle and Black Square (1915) |
| `.7` | 2923 | Aleksandra Ekster — Still life (1910) |
| `.8` | 4284 | Maria Primachenko — Spectacle "Cossack beyond the Danube" (1936) |
| `.9` | 6797 | Pavlo Makov — Utopia. Big Plan (2005) |
| `.10` | 8062 | Vlada Ralko — A Flight (2002) |
| `.11` | 10646 | Tetyana Yablonska — Хліб (1949) |

Усі 12 є в `artworks_clean.csv` і мають зображення та ембедінг.

Імена й email — персональні дані: файл не комітимо, в `app/data/` кладемо лише
знеособлену версію (`respondent_id` замість імені, без email).

## Зображення — Neon Object Storage
- Bucket `artworks` (`public_read`) на гілці `production`, регіон `aws-eu-central-1`.
- Ключі за номером зображення `N`: `thumb/N.webp` (≤400 px, ~19 КБ, для карток каталогу) і
  `full/N.webp` (оригінальний розмір, ~94 КБ, для Detailed View). Завантажено всі 7850 пар,
  разом 0,82 ГБ (full 0,68 + thumb 0,15).
- `Cache-Control: public, max-age=31536000, immutable`; перезаписувати ключ не можна —
  нова версія = новий ключ.
- Публічний URL: `${AWS_ENDPOINT_URL_S3}/artworks/<key>` (змінні — у `.env.local`).
- Завантажує `scripts/upload_images.py` (повторний запуск пропускає вже завантажене).
- Ліміти Free-плану: 5 ГБ сховища, 5 ГБ трафіку на місяць **спільно з Postgres**; при
  перевищенні Neon зупиняє compute (HTTP 402). Тому в каталозі — лише `thumb/`, і перед
  деплоєм (T9) варто поставити CDN (Cloudflare) перед bucket.

## Ідентифікатори й артефакти (зроблено в T0)
- `artists.id` і `artworks.id` — номер рядка (з 1) в `artists.csv` / `artworks_clean.csv`
  (`scripts/dataset.py`). Автори зв'язуються за `name` (унікальне; `qid` у 22 авторів порожній).
- `artworks.image_n` — номер зображення `N` (ключ у bucket і в сирих ембедінгах).
- `app/data/embeddings.npz` (`scripts/build_embeddings.py`, у git, 16 МБ):
  `ids` (7850, int64, зростають), `clip` (7850×512, L2-нормалізовані), `pca` (7850×50).
- БД заповнює `scripts/seed_artworks.py` (повністю перезаписує обидві таблиці).
- Змінились CSV → перебудувати і БД, і `embeddings.npz`.

## Що лишилось (T4)
1. Перевести 12 оцінок опитування на `artwork_id` за таблицею вище (`N → artwork_id`).
2. Знеособити опитування.

## Повторний збір
Див. `scripts/collect/README.md`. Скрипти пишуть у `polotno_data/` відносно поточної теки,
тому запускати з `data/raw/`:
```bash
cd data/raw && python ../../scripts/collect/main.py --full
```
Залежності збору — `scripts/collect/requirements.txt` (окремо від застосунку).
Ліцензії: WikiArt — лише академічне використання; Wikidata/Commons — CC; Wikipedia — CC BY-SA.
