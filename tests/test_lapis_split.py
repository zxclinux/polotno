import pandas as pd

from scripts.lapis import split_users, with_signal


def ratings(people: int, overlap_per_person: int) -> pd.DataFrame:
    rows = []
    for person in range(people):
        for image in range(10):
            rows.append((person, 100 + image, (person + image) % 7 * 10))
        for image in range(overlap_per_person):
            rows.append((person, image, image * 10))
    return pd.DataFrame(rows, columns=["participant_id", "image_id", "rating"])


def test_constant_rater_gets_zero_signal() -> None:
    flat = pd.DataFrame({"participant_id": [1, 1, 1], "image_id": [1, 2, 3], "rating": [50] * 3})

    signal = with_signal(flat)

    assert (signal["z"] == 0).all()


def test_split_has_no_leak() -> None:
    overlap = set(range(5))
    data = pd.concat(
        [ratings(40, 6), ratings(10, 2).assign(participant_id=lambda d: d.participant_id + 1000)]
    )

    split = split_users(with_signal(data), overlap)

    people = [set(frame.participant_id) for frame in (split.train, split.valid, split.test_targets)]
    assert not (people[0] & people[1] or people[0] & people[2] or people[1] & people[2])
    assert set(split.test_history.participant_id) == people[2]
    assert not overlap & set(split.test_history.image_id)
    assert overlap <= set(split.train.image_id)
    assert set(split.test_targets.image_id) <= overlap
    assert not {p for p in people[2] if p >= 1000}
