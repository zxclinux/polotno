# Like Counts Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (inline, final reviewer). Steps use `- [ ]`.

**Goal:** Кількість лайків на сторінці твору й на картках, з живим оновленням після кліку.
**Architecture:** `like_counts` в `app/features/artworks/service.py`; роутери каталогу, твору й кластерів передають `likes: dict[int, int]` у шаблон; макрос `card` отримує `likes`; `ReactionOut.likes`; `static/js/reactions.js` оновлює `[data-likes-for]`.
**Spec:** `docs/superpowers/specs/2026-12-16-like-counts-design.md`

## Global Constraints
- Рахуються лише `value == "like"`; N = 0 → лічильник присутній у DOM, але `hidden`.
- Один запит на сторінку, лише для показаних id.
- Іконка — контурне серце SVG (як у кнопці лайка), без емодзі; кольори з токенів.

## Review Focus
1. Лайк від іншого користувача видно в мене (лічильник не лише «мій»).
2. Скасування лайку (PUT null) зменшує N і ховає лічильник при 0.
3. Твір із карусельних picks і зі сторінки одночасно — оновлюються всі копії.
4. Зали кластерів («Показати ще») отримують лічильники й теж оновлюються.
5. «Не моє» не збільшує N.

### Task 1: Counts everywhere
**Files:** `app/features/artworks/{service,schemas,router}.py`, `app/features/clusters/router.py`, `templates/artworks/{_card,artwork,catalog}.html`, `templates/clusters/_works.html`, `static/js/reactions.js`, `static/css/app.css`, `design/DESIGN.md`; tests `tests/test_reactions.py`, `tests/test_reaction_api.py`, `tests/test_catalog_page.py`, `tests/test_artwork_page.py`, `tests/test_clusters_page.py`.
**Interfaces:** `like_counts(session: AsyncSession, ids: Sequence[int]) -> dict[int, int]`; `ReactionOut(value, likes: int)`; `card(work, reaction, index=0, match=none, likes=0)` → елемент `<span class="c-likes" data-likes-for="{id}"[ hidden]>…<span class="n">N</span></span>`; на сторінці твору `<span class="d-count" data-likes-for="{id}"[ hidden]> · <span class="n">N</span></span>` у кнопці лайка.
- [ ] Tests: `test_like_counts_counts_only_likes`; `test_reaction_returns_like_count` (дві людини лайкнули → 2; одна скасувала → 1; dislike не рахується); `test_card_shows_like_count_from_others` (каталог: інший користувач лайкнув → `data-likes-for` з N=1 без `hidden`; N=0 → `hidden`); `test_artwork_button_shows_like_count`; `test_hall_cards_show_like_count` — RED.
- [ ] Implement; GREEN; full suite, ruff, mypy; browser check that the count updates after a click.
- [ ] Commit.

### Task 2: Finish
- [ ] Final reviewer; fixes; merge on Дмитро's go.
