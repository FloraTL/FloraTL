"""Work on the texts of a page at the same time. OpenCV and NumPy leave Python free meanwhile."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor

import psutil


# The page reader and the translation model need some of the CPU as well.
_WORKERS = min(4, max(1, (psutil.cpu_count(logical=False) or 2) - 1))
_texts = ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="texts")
# Work inside a text waits for its columns, so these need threads of their own.
_columns = ThreadPoolExecutor(max_workers=_WORKERS, thread_name_prefix="columns")


def in_order[Item, Result](function: Callable[[Item], Result], texts: Iterable[Item]) -> Iterator[tuple[Item, Result]]:
    """Each text with its result, as soon as it and those before it are done. ``function`` must not call this itself."""
    texts = list(texts)
    yield from zip(texts, _texts.map(function, texts))


def for_each[Item, Result](function: Callable[[Item], Result], texts: Iterable[Item]) -> list[Result]:
    return [result for _, result in in_order(function, texts)]


def for_each_column[Item, Result](function: Callable[[Item], Result], columns: Iterable[Item]) -> list[Result]:
    """The same for the parts of one text."""
    return list(_columns.map(function, columns))
