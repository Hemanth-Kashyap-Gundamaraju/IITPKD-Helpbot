from backend.utils.batching_utils import split_into_batches


def test_split_into_batches_even_split():
    items = [1, 2, 3, 4, 5, 6]
    assert split_into_batches(items, 2) == [[1, 2], [3, 4], [5, 6]]


def test_split_into_batches_uneven_split():
    items = [1, 2, 3, 4, 5]
    assert split_into_batches(items, 2) == [[1, 2], [3, 4], [5]]


def test_split_into_batches_empty_list():
    assert split_into_batches([], 3) == []


def test_split_into_batches_batch_size_bigger_than_list():
    items = [1, 2]
    assert split_into_batches(items, 10) == [[1, 2]]
