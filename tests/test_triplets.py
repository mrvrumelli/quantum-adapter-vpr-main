import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from cosplace_vpr.cache import DescriptorCache
from cosplace_vpr.train_val import PreparedTrain
from cosplace_vpr.triplets import GeographicIndex, TripletDataset


def _points(*east):
    return np.column_stack((east, np.zeros(len(east))))


def test_inclusive_boundaries_disjoint_candidates_and_empty_anchors():
    geo = GeographicIndex(_points(0, 0, 25, 25.001, 49.999, 50, 100))
    assert geo.positives[0].tolist() == [1, 2]
    assert geo.excluded[0].tolist() == [0, 1, 2, 3, 4]
    assert [geo.negative_at(0, k) for k in range(2)] == [5, 6]
    assert geo.validate(0, 2, 5) == (25, 50)
    assert geo.validate(0, 1, 6) == (0, 100)
    for indices in [(0, 0, 5), (0, 3, 5), (0, 2, 4), (0, 2, 0), (0, 2, -1), (0, 2, 7)]:
        with pytest.raises(ValueError):
            geo.validate(*indices)
    with pytest.raises(IndexError):
        geo.negative_at(0, 2)
    assert 6 not in geo.eligible
    assert geo.summary()["without_positives"] == 1
    close = GeographicIndex(_points(0, 1, 2))
    assert close.summary()["without_negatives"] == 3 and not close.eligible.size
    assert not GeographicIndex(_points(0)).eligible.size


def test_complement_matches_brute_force_for_random_and_colocated_points():
    coords = np.random.default_rng(42).integers(0, 50, size=(100, 2))
    coords[1] = coords[0]
    geo = GeographicIndex(coords, positive_radius=4, negative_min_distance=12)
    for i, point in enumerate(coords):
        d = np.linalg.norm(coords - point, axis=1)
        positives = np.flatnonzero((d <= 4) & (np.arange(len(coords)) != i))
        negatives = np.flatnonzero(d >= 12)
        np.testing.assert_array_equal(geo.positives[i], positives)
        assert [geo.negative_at(i, k) for k in range(geo.negative_counts[i])] == negatives.tolist()
    assert geo.positive_counts[0] > 0


@pytest.mark.parametrize("positive,negative", [
    (-1, 5), (25, 25), (25, 10), (0, np.inf), (np.nan, 50),
])
def test_bad_radii(positive, negative):
    with pytest.raises(ValueError, match="radius"):
        GeographicIndex(_points(0, 5), positive, negative)


@pytest.fixture
def cached_train(monkeypatch):
    x = _points(0, 0, 10, 15, 50, 55, 60, 110, 115)
    paths = tuple(map(str, range(len(x))))
    cache = DescriptorCache(paths, paths, torch.eye(512)[:len(x)], {})
    data = PreparedTrain(cache, paths, x)
    monkeypatch.setattr("cosplace_vpr.triplets.load_train", lambda folder: data)
    return cache


def test_triplets_reproducibility_and_dataloader(cached_train):
    dataset = TripletDataset(seed=17, return_distances=True)
    repeat = TripletDataset(seed=17)
    assert len(dataset) == 9
    for i in reversed(range(len(dataset))):
        item = dataset[i]
        assert "distances_m" not in repeat[i]
        assert torch.equal(item["indices"], repeat[i]["indices"])
        for name, row in zip(("anchor", "positive", "negative"), item["indices"], strict=True):
            assert item[name].shape == (512,)
            assert torch.equal(item[name], cached_train.descriptors[row])
        near, far = item["distances_m"]
        assert near <= 25 and far >= 50
    batch = next(iter(DataLoader(dataset, batch_size=4)))
    assert batch["anchor"].shape == (4, 512)
    assert batch["indices"].shape == (4, 3)
    assert batch["distances_m"].shape == (4, 2)
    dataset.set_epoch(1)
    assert any(not torch.equal(dataset[i]["indices"], repeat[i]["indices"]) for i in range(9))
    repeat.set_epoch(1)
    assert all(torch.equal(dataset[i]["indices"], repeat[i]["indices"]) for i in range(9))
    other = TripletDataset(seed=19)
    assert any(not torch.equal(dataset[i]["indices"], other[i]["indices"]) for i in range(9))
    with pytest.raises(IndexError):
        dataset[len(dataset)]


def test_custom_negative_selector_must_return_a_valid_train_row(cached_train):
    def first_allowed(anchor, positive, geo, descriptors, rng):
        assert descriptors is cached_train.descriptors
        return geo.negative_at(anchor, 0)

    assert TripletDataset(negative_selector=first_allowed)[0]["indices"][2] == 4
    invalid = TripletDataset(negative_selector=lambda anchor, *args: anchor)
    with pytest.raises(ValueError, match="Invalid geographic"):
        invalid[0]
