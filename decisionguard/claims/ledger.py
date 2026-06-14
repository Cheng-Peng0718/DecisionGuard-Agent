"""
ClaimsLedger -- an ordered, immutable-ish collection of Claims with lookup.

The ledger is the single source of truth the narrative layer is allowed to draw
numbers from. Gates query it to validate references and to substitute values.
"""

from __future__ import annotations

from typing import Iterable, Iterator, Optional

from .schema import Claim


class ClaimsLedger:
    def __init__(self, claims: Iterable[Claim] = ()):
        self._claims: dict[str, Claim] = {}
        for c in claims:
            self.add(c)

    def add(self, claim: Claim) -> None:
        if claim.claim_id in self._claims:
            raise ValueError(f"duplicate claim_id: {claim.claim_id}")
        self._claims[claim.claim_id] = claim

    def get(self, claim_id: str) -> Optional[Claim]:
        return self._claims.get(claim_id)

    def __contains__(self, claim_id: str) -> bool:
        return claim_id in self._claims

    def __iter__(self) -> Iterator[Claim]:
        return iter(self._claims.values())

    def __len__(self) -> int:
        return len(self._claims)

    def ids(self) -> list[str]:
        return list(self._claims.keys())

    def material(self, *, alpha: float = 0.05) -> list[Claim]:
        """Claims a human would expect to see addressed.

        Used by the (deferred) coverage audit gate to detect omission. A claim
        is 'material' if it is a significant test result or a non-trivial change.
        """
        out = []
        for c in self._claims.values():
            if c.p_value is not None and c.p_value <= alpha:
                out.append(c)
            elif c.direction in ("increase", "decrease"):
                out.append(c)
        return out
