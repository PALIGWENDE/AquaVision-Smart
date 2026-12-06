import pickle

from torch.utils.data import DataLoader

from aquavision.data.datasets import PairedEvalDataset, UnpairedDataset


def _files(fake_uieb):
    return sorted(p.name for p in fake_uieb["raw"].iterdir())


def test_unpaired_dataset_is_picklable(fake_uieb):
    """Sous Windows, les workers du DataLoader reçoivent une copie sérialisée du dataset."""
    files = _files(fake_uieb)
    ds = UnpairedDataset(fake_uieb["raw"], files[:10], fake_uieb["ref"], files[10:], size=32)
    pickle.loads(pickle.dumps(ds))


def test_unpaired_dataset_with_workers(fake_uieb):
    files = _files(fake_uieb)
    ds = UnpairedDataset(fake_uieb["raw"], files[:10], fake_uieb["ref"], files[10:], size=32)
    batch = next(iter(DataLoader(ds, batch_size=2, num_workers=2)))
    assert batch["A"].shape == (2, 3, 32, 32)
    assert batch["A"].min() >= -1 and batch["A"].max() <= 1


def test_paired_eval_dataset_keeps_alignment(fake_uieb):
    files = _files(fake_uieb)
    item = PairedEvalDataset(fake_uieb["raw"], fake_uieb["ref"], files, size=32)[0]
    assert item["name"] == files[0]
    assert item["raw"].shape == item["ref"].shape == (3, 32, 32)
