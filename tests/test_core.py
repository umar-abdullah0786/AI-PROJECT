import numpy as np, pytest
from src.data import load_dedup, load_raw, tier_of
from src.augment import drop_symptoms, augment
from src.predict import predict


def test_dedup_has_no_label_conflicts():
    X, y, _ = load_dedup()
    assert X.shape == (304, 132)
    assert len({(tuple(r), l) for r, l in zip(X, y)}) == len({tuple(r) for r in X})


def test_published_test_set_leaks():
    tr, te = load_raw()
    seen = {tuple(r) for r in tr.drop(columns="prognosis").to_numpy()}
    assert sum(tuple(r) in seen for r in te.drop(columns="prognosis").to_numpy()) >= 40


def test_dropout_never_empty():
    rng = np.random.default_rng(0)
    x = np.zeros(20, np.uint8); x[[2, 5, 9]] = 1
    for _ in range(200):
        assert drop_symptoms(x, 0.01, rng).sum() >= 1


def test_augment_only_grows_rows():
    X = np.eye(5, dtype=np.uint8); y = np.arange(5)
    Xa, ya = augment(X, y, copies=2)
    assert len(Xa) == 15 and len(ya) == 15


def test_probabilities_sum_to_one_and_ranked():
    r = predict(["high_fever", "headache", "vomiting"])
    probs = [t["prob"] for t in r["top"]]
    assert probs == sorted(probs, reverse=True) and 0 < sum(probs) <= 1.0001


def test_heart_attack_pattern_is_emergency():
    r = predict(["chest_pain", "vomiting", "breathlessness", "sweating"])
    assert r["top"][0]["disease"] == "Heart attack" and r["urgency"] == 2


def test_empty_and_unknown_input_rejected():
    with pytest.raises(ValueError): predict([])
    with pytest.raises(ValueError): predict(["not_a_symptom"])


def test_tiers_cover_all_classes():
    _, y, _ = load_dedup()
    assert {tier_of(c) for c in set(y)} == {0, 1, 2}
