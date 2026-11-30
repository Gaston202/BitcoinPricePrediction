"""Write files atomically: a reader sees the old file or the new one, never half of one.

The dashboard reads results and data files while `make` or a sync may be rewriting them. Every writer in src/ and
scripts/ writes to a temporary file next to the target and renames it over the target (os.replace is atomic on
POSIX and Windows when both paths are on the same file system, which a sibling file always is).
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_path(target: str | os.PathLike) -> Iterator[Path]:
    """Yield a temporary sibling of `target` to write to; on success it replaces `target`, on error it is removed.

    The temporary name ends in `.tmp`, so a reader globbing `*.csv` or `*.parquet` never picks up a half-written
    file. A writer that infers the format from the suffix (matplotlib's savefig) must be given the format.
    """
    target = Path(target)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        yield tmp
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
