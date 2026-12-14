import numpy as np
import pytest
import torch

from cosplace_vpr.retrieval import CUTOFFS, score_predictions, search_top20
from cosplace_vpr.sf_xl import GroundTruth


def _truth(rows, ndb=21):
    """Provide fixed labels to test scoring independently of the radius search."""
    def split(name, count):
        paths = tuple(f"{name}/@{i}@0@.jpg" for i in range(count))
        return paths, np.array([(i, 0) for i in range(count)], dtype=np.float64)

    db, db_xy = split("database", ndb)
    queries, query_xy = split("queries_v1", len(rows))
    return GroundTruth(
        db, queries, db_xy, query_xy,
        np.cumsum([0, *map(len, rows)], dtype=np.int64),
        np.array([index for row in rows for index in row], dtype=np.int64),
    )


def test_exact_top20_and_deterministic_search():
    rng = torch.Generator().manual_seed(7)
    db = torch.nn.functional.normalize(torch.randn(49, 512, generator=rng))
    queries = torch.nn.functional.normalize(torch.randn(26, 512, generator=rng))
    squared = ((queries[:, None] - db[None]) ** 2).sum(dim=2).numpy()
    expected = np.argsort(squared, axis=1)[:, :20]
    result = search_top20(db, queries)
    np.testing.assert_array_equal(result.database_indices, expected)
    np.testing.assert_allclose(
        result.squared_l2_distances, np.sort(squared, axis=1)[:, :20], atol=3e-6
    )
    repeat = search_top20(db, queries)
    np.testing.assert_array_equal(repeat.database_indices, result.database_indices)
    np.testing.assert_allclose(repeat.squared_l2_distances, result.squared_l2_distances, atol=1e-6)


def test_small_database_and_tied_cosine_scores():
    db = torch.eye(512)[:3].clone()
    db = torch.cat([db, -db[:1]])
    result = search_top20(db, db[:2])
    assert result.database_indices.shape == (2, 4)
    np.testing.assert_array_equal(result.squared_l2_distances[0], [0, 2, 2, 4])
    assert set(result.database_indices[0, 1:3]) == {1, 2}
    cosine = (db[:2] @ db.T).numpy()
    # Compare scores instead of requiring a particular permutation within ties.
    ordered = np.take_along_axis(cosine, result.database_indices, axis=1)
    np.testing.assert_allclose(ordered, np.sort(cosine, axis=1)[:, ::-1])
    np.testing.assert_allclose(result.squared_l2_distances, 2 - 2 * ordered)
    scores = score_predictions(result.database_indices, _truth([[3], []], ndb=4))
    assert scores.first_ranks.tolist() == [4, 0]
    assert scores.summary()["recall_at_k"]["20"]["recall_percent"] == 50


@pytest.mark.parametrize("bad", [
    torch.ones(512), torch.ones(1, 511), torch.ones(1, 513), torch.empty(0, 512),
    torch.zeros(1, 512), torch.eye(512, dtype=torch.float64)[:1],
    torch.full((1, 512), float("nan")),
])
def test_invalid_descriptors_are_rejected(bad):
    good = torch.eye(512)[:1]
    with pytest.raises(ValueError):
        search_top20(bad, good)
    with pytest.raises(ValueError):
        search_top20(good, bad)


def test_all_cutoffs_multiple_positives_empty_query_and_truncation():
    # Positive #20 would rank 21st. It still counts toward the recall ceiling.
    truth = _truth([[14, 0], [9, 4], [9], [19], [20], []])
    scores = score_predictions(np.tile(np.arange(20), (6, 1)), truth)
    assert scores.first_ranks.tolist() == [1, 5, 10, 20, 0, 0]
    np.testing.assert_allclose(scores.reciprocal_ranks, [1, 1/5, 1/10, 1/20, 0, 0])
    metrics = scores.summary()
    assert metrics["mrr_at_20"] == pytest.approx((1 + 1/5 + 1/10 + 1/20) / 6)
    assert metrics["theoretical_max_recall_percent"] == pytest.approx(500 / 6)
    assert metrics["queries_without_positives_count"] == 1
    for k, count in zip(CUTOFFS, (1, 2, 3, 4), strict=True):
        assert metrics["recall_at_k"][str(k)] == {
            "successful_queries": count,
            "failed_queries": 6 - count,
            "recall_percent": pytest.approx(100 * count / 6),
        }


@pytest.mark.parametrize("rows, expected, ceiling", [
    ([[0], [0, 1]], 1, 100),
    ([[20], [20]], 0, 100),
    ([[], []], 0, 0),
])
def test_perfect_or_no_hits(rows, expected, ceiling):
    scores = score_predictions(np.tile(np.arange(20), (2, 1)), _truth(rows))
    summary = scores.summary()
    assert summary["mrr_at_20"] == expected
    assert summary["theoretical_max_recall_percent"] == ceiling
    for record in summary["recall_at_k"].values():
        assert record["recall_percent"] == expected * 100


def test_invalid_prediction_rows_and_indices():
    truth = _truth([[0], [1]], ndb=2)
    for bad in (np.array([[0, 1]]), np.array([[0, 1], [1, -1]]), np.array([[0, 1], [1, 2]])):
        with pytest.raises(ValueError):
            score_predictions(bad, truth)
