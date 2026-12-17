from __future__ import annotations
import numpy as np
from contracts import CandidateClause, FEATURES, Literal, TrialOutcome, Zoombini

try:
    from pyTsetlinMachine.tm import MultiClassTsetlinMachine
except ImportError as exc:
    raise ImportError(
        "pyTsetlinMachine is required. Install with: pip install pyTsetlinMachine"
    ) from exc


class TsMProposer:
    def __init__(
        self,
        num_clauses: int = 10,
        T: int = 8,
        s: float = 2.5,
        epochs: int = 25,
    ):
        self.num_clauses = num_clauses
        self.T = T
        self.s = s
        self.epochs = epochs
        self._n_features = len(FEATURES)

    def _fit_tm(self, history: list[TrialOutcome]) -> MultiClassTsetlinMachine | None:
        if not history:
            return None

        X = np.array([h.zoombini.to_bits() for h in history], dtype=np.uint32)
        Y = np.array([1 if h.safe_a else 0 for h in history], dtype=np.uint32)

        if len(set(Y.tolist())) < 2:
            return None

        tm = MultiClassTsetlinMachine(self.num_clauses, self.T, self.s)
        tm.fit(X, Y, epochs=self.epochs)
        return tm

    def predict_cliff(self, history: list[TrialOutcome], z: Zoombini) -> str:
        if not history:
            return "A"

        y_vals = [1 if h.safe_a else 0 for h in history]
        if len(set(y_vals)) < 2:
            return "A" if y_vals[0] == 1 else "B"

        tm = self._fit_tm(history)
        assert tm is not None
        x_test = np.array([z.to_bits()], dtype=np.uint32)
        pred = int(tm.predict(x_test)[0])
        return "A" if pred == 1 else "B"

    def _extract_conjunction(
        self, tm: MultiClassTsetlinMachine, cls: int, clause_idx: int
    ) -> tuple[Literal, ...]:
        lits: list[Literal] = []
        n = self._n_features
        for k in range(2 * n):
            if tm.ta_action(cls, clause_idx, k) == 1:
                if k < n:
                    attr, val = FEATURES[k]
                    lits.append((attr, val, True))
                else:
                    attr, val = FEATURES[k - n]
                    lits.append((attr, val, False))
        seen: dict[tuple[str, str], bool] = {}
        for a, v, pos in lits:
            if (a, v) in seen and seen[(a, v)] != pos:
                return ()
            seen[(a, v)] = pos
        return tuple((a, v, pos) for (a, v), pos in seen.items())

    def propose_clauses(
        self, history: list[TrialOutcome], max_candidates: int = 8
    ) -> list[CandidateClause]:
        tm = self._fit_tm(history)
        if tm is None:
            return []

        raw_pos_conjs: list[tuple[Literal, ...]] = []
        raw_neg_conjs: list[tuple[Literal, ...]] = []

        for j in range(0, self.num_clauses, 2):
            c_a = self._extract_conjunction(tm, cls=1, clause_idx=j)
            if 1 <= len(c_a) <= 3:
                raw_pos_conjs.append(c_a)

            c_b = self._extract_conjunction(tm, cls=0, clause_idx=j)
            if 1 <= len(c_b) <= 2:
                raw_neg_conjs.append(c_b)

        candidates: list[CandidateClause] = []
        seen_disjuncts: set[tuple[tuple[Literal, ...], ...]] = set()

        def add_candidate(disj: tuple[tuple[Literal, ...], ...], weight: float) -> None:
            if disj and disj not in seen_disjuncts:
                seen_disjuncts.add(disj)
                candidates.append(CandidateClause(disj, source="tsm", weight=weight))

        for c in raw_pos_conjs:
            add_candidate((c,), weight=1.0 / len(c))

        unique_pos = list(dict.fromkeys(raw_pos_conjs))[:4]
        for i in range(len(unique_pos)):
            for k in range(i + 1, len(unique_pos)):
                add_candidate((unique_pos[i], unique_pos[k]), weight=0.8)

        for c_b in raw_neg_conjs:
            flipped = tuple(((a, v, not pos),) for a, v, pos in c_b)
            add_candidate(flipped, weight=0.7)

        return candidates[:max_candidates]
