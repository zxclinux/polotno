# Two-Tower in the App Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: superpowers:executing-plans (chosen: inline). Steps use checkbox (`- [ ]`) syntax.

**Goal:** Від 10 реакцій «Для тебе», карусель і куратор ранжують Two-Tower + популярність; до того — теперішній гібрид.

**Architecture:** офлайн-експорт моделі в `app/data/two_tower.npz`; `app/ml/two_tower.py` (numpy) рахує вектор людини; `app/features/recommend/service.py` обирає шлях за кількістю реакцій.

**Spec:** `docs/superpowers/specs/2026-12-17-two-tower-in-app-design.md`

## Global Constraints
- Без torch у `app/`; `mypy --strict` для `app/`.
- `TWO_TOWER_FROM = 10`; лайк +1, дизлайк −1; оцінка `zscore(tower) + POPULARITY_WEIGHT·zscore(popularity)`.
- `load_two_tower` падає на розбіжності `ids` з `embeddings.npz` (`TwoTowerMismatchError` в `app/ml/exceptions.py`).
- Мінімум тестів (лише два з плану).

## Review Focus
1. Людина з ≥ 10 реакціями, але всі на твори без вектора → гібрид, не падіння.
2. Лише дизлайки (смак `None`) з ≥ 10 реакцій → Two-Tower працює, «Для тебе» доступне.
3. `ids` у `two_tower.npz` не збігаються з каталогом → застосунок не стартує з зрозумілою помилкою.

---

### Task 1: Export and runtime forward
**Files:** Create `scripts/export_two_tower.py`, `app/ml/two_tower.py`; Modify `app/ml/exceptions.py`; Test `tests/test_two_tower.py`.
**Interfaces:**
- `app/ml/two_tower.py`: `TWO_TOWER_PATH`; `@dataclass(frozen=True) TwoTower(ids, items, w1, b1, w2, b2)` (numpy, ваги вже транспоновані: `x @ w1 + b1`); `load_two_tower(catalog_ids) -> TwoTower`; `person_vector(model, rows: NDArray[int64], z: NDArray[float32]) -> Vector`; `scores(model, person) -> Vector`.
- `scripts/export_two_tower.py`: `arrays(model: torch TwoTower, clip) -> dict[str, NDArray]`; `main()` пише `TWO_TOWER_PATH` для `load_embeddings()`.
- [ ] Тест `test_numpy_forward_matches_torch` (importorskip): випадкова мала torch-модель → `arrays` → `person_vector`/`scores` ≈ `model.user`/`model.score` (atol 1e-5). FAIL → реалізувати → PASS.
- [ ] `uv run python -m scripts.export_two_tower` → файл у `app/data/`. Commit.

### Task 2: Switch by reaction count
**Files:** Modify `app/features/recommend/service.py`, `app/features/artworks/router.py`, `app/features/chat/service.py`, `app/main.py`; Test `tests/test_recommend.py`.
**Interfaces:**
- `TWO_TOWER_FROM = 10`; `two_tower_scores(model: TwoTower, reactions: Mapping[int, ReactionValue]) -> Vector | None` (None, якщо реакцій < 10 або жоден твір не має вектора); `ranking_scores(embeddings, taste, popularity, tower=None) -> Vector` (tower → `zscore(tower) + w·zscore(pop)`; інакше як було); `personal_scores(embeddings, taste, popularity, tower) -> Vector | None` для каталогу (None, якщо ні смаку, ні tower).
- `app.state.two_tower = load_two_tower(embeddings.ids)` у lifespan.
- [ ] Тест `test_two_tower_starts_at_ten_reactions`: синтетична `TwoTower`, 9 реакцій → None, 10 → вектор довжини каталогу. FAIL → реалізувати → PASS.
- [ ] Каталог: `has_taste = ranking is not None`; куратор: `ranking_scores(..., tower)`. Повний `pytest`. Commit.

### Task 3: Docs
- [ ] `docs/DATA.md` (рядок, що застосунок перемикається), `README.md`, `docs/PROJECT.md`; повні перевірки; commit.
