"""Route by actual CP rows and request geometry in a P chunk.

The selected key multiset is invariant. The rules only distinguish scheduling
choices for windows or partial chunks and do not adjust the model.
"""

from functools import lru_cache
from .pd_router31 import configured as base
from .pd_ragplan31 import clone


def panels(n, bs, r, small, large):
    if n < 768 or small > 8 * n + 127:
        return False
    if not r:
        return bs > 1
    if large > 8 * n or bs < 2:
        return False
    if 2 * large > 8 * n and bs > 2:
        # A contiguous full-query suffix is cheaper than the masked loop
        # unless almost half the query budget is spread over short requests.
        return bs >= (30 if n > 1024 else (14 if r == 2 else 16))
    if n > 1024:
        return bs >= 5
    return bs >= 4


configured = lru_cache(None)(clone(base.__wrapped__, policy=panels))
