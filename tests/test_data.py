from collections import Counter

from dico.data import Pair, add_swapped_negatives, load_labeled, load_pairs, make_folds


def all_training_rows():
    return [r for t in (1, 2, 3, 4) for r in load_labeled("train", t)]


def test_load_pairs_without_pair_id_or_label(tmp_path):
    f = tmp_path / "t.csv"
    f.write_text(
        'instance_id,text1_lang,text2_lang,text1,text2\n007,es,eu,"niño, feliz","""ume"" bat"\n',
        encoding="utf-8-sig",
    )
    assert load_pairs(f) == [Pair("007", "es", "eu", "niño, feliz", '"ume" bat')]


def test_official_counts():
    assert [len(load_labeled("train", t)) for t in (1, 2, 3, 4)] == [3042, 3042, 3042, 18252]
    assert [len(load_labeled("dev", t)) for t in (1, 2, 3, 4)] == [660, 660, 660, 3960]


def test_swapped_negatives():
    rows = load_labeled("train", 4)
    result = add_swapped_negatives(rows)
    assert result[: len(rows)] == rows
    added = result[len(rows) :]
    negatives = [r for r in rows if r.label == "NEGATIVE_OTHER"]
    assert len(added) == len(negatives) == 2868
    for before, after in zip(negatives, added):
        b, a = before.pair, after.pair
        assert (a.lang1, a.text1, a.lang2, a.text2) == (b.lang2, b.text2, b.lang1, b.text1)
        assert (after.label, after.pair_id) == (before.label, before.pair_id)


def test_folds_keep_related_rows_together():
    rows = all_training_rows()
    folds = make_folds(rows)
    where = {}
    for r in rows:
        key = frozenset((r.pair.text1.strip().lower(), r.pair.text2.strip().lower()))
        where.setdefault(key, set()).add(folds[r.pair_id])
    assert all(len(f) == 1 for f in where.values())


def test_folds_are_balanced_in_size_and_labels():
    rows = load_labeled("train", 1)
    folds = make_folds(all_training_rows())
    sizes = Counter(folds.values())
    assert set(sizes) == set(range(5)) and max(sizes.values()) < 1.2 * min(sizes.values())
    negatives = Counter(folds[r.pair_id] for r in rows if r.label == "NEGATIVE_OTHER")
    assert max(negatives.values()) < 1.2 * min(negatives.values())


def test_folds_do_not_depend_on_row_order():
    rows = all_training_rows()
    assert make_folds(rows) == make_folds(rows[::-1])
