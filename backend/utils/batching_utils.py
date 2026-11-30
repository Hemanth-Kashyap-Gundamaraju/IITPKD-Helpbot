from typing import List, Any


def split_into_batches(items: List[Any], batch_size: int) -> List[List[Any]]:
    """Splits a collection into fixed-size batches."""
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
