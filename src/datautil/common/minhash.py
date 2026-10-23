"""Bounded MinHash updates with one reusable sketch per worker or index."""

from itertools import islice
from typing import Callable, Iterable, Optional

from datasketch import MinHash


class MinHashEncoder:
    """Compute signatures without regenerating permutations for each record.

    Instances are local to one scan, index, or worker; they are not thread safe.
    ``compute`` returns borrowed mutable state, valid until the next call. Use
    ``digest`` or ``copy`` on the returned sketch when retaining a signature.
    """

    def __init__(
        self,
        *,
        num_perm: int = 128,
        seed: int = 1,
        scheme: str = "affine32",
        hashfunc: Optional[Callable[[bytes], int]] = None,
        batch_size: int = 1024,
    ) -> None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        self._sketch = MinHash(
            num_perm=num_perm, seed=seed, scheme=scheme, hashfunc=hashfunc
        )

    def compute(self, features: Iterable[str]) -> MinHash:
        self._sketch.clear()
        encoded = (feature.encode("utf-8") for feature in features)
        while True:
            batch = list(islice(encoded, self.batch_size))
            if not batch:
                return self._sketch
            self._sketch.update_batch(batch)
