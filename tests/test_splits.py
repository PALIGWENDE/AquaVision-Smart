import pytest

from aquavision.data.splits import (
    UIEBSplits,
    check_no_leakage,
    list_paired_images,
    load_split,
    make_uieb_splits,
    save_splits,
)

NAMES = [f"{i}_img_.png" for i in range(890)]


def test_split_sizes_match_protocol():
    s = make_uieb_splits(NAMES, n_test=150, n_val=90, seed=42)
    assert len(s.test) == 150
    assert len(s.val) == 90
    assert len(s.train_a) + len(s.train_b) == 890 - 240


def test_partitions_are_disjoint_including_domains_a_and_b():
    s = make_uieb_splits(NAMES)
    check_no_leakage(s)  # ne lève pas d'erreur
    assert not set(s.train_a) & set(s.train_b)


def test_split_is_deterministic_and_order_independent():
    s1 = make_uieb_splits(NAMES, seed=42)
    s2 = make_uieb_splits(list(reversed(NAMES)), seed=42)
    assert s1 == s2


def test_leakage_is_detected():
    bad = UIEBSplits(train_a=["x.png"], train_b=["y.png"], val=["z.png"], test=["x.png"])
    with pytest.raises(AssertionError):
        check_no_leakage(bad)


def test_too_few_images_raises():
    with pytest.raises(ValueError):
        make_uieb_splits(NAMES[:100], n_test=80, n_val=20)


def test_save_and_reload_roundtrip(tmp_path, fake_uieb):
    names = list_paired_images(fake_uieb["raw"], fake_uieb["ref"])
    assert len(names) == 20
    s = make_uieb_splits(names, n_test=4, n_val=4)
    save_splits(s, tmp_path / "splits")
    assert load_split(tmp_path / "splits" / "uieb_test.txt") == s.test
    assert load_split(tmp_path / "splits" / "uieb_train_A.txt") == s.train_a
