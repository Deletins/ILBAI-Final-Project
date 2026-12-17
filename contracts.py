from __future__ import annotations
from dataclasses import dataclass

ATTRIBUTES: dict[str, tuple[str, ...]] = {
    "Hair": ("spiked", "ponytail", "green_cap", "straight", "balding"),
    "Eyes": ("brown", "one_eye", "sleepy", "spectacles", "sunglasses"),
    "Nose": ("green", "orange", "red", "purple", "blue"),
    "Feet": ("shoes", "skates", "wheels", "propeller", "springs"),
}

FEATURES: list[tuple[str, str]] = [
    (attr, val) for attr, vals in ATTRIBUTES.items() for val in vals
]
FEATURE_INDEX: dict[tuple[str, str], int] = {f: i for i, f in enumerate(FEATURES)}

Literal = tuple[str, str, bool]


@dataclass(frozen=True)
class Zoombini:
    id: str
    hair: str
    eyes: str
    nose: str
    feet: str

    def has_trait(self, attr: str, val: str) -> bool:
        return getattr(self, attr.lower()) == val

    def to_bits(self) -> list[int]:
        return [1 if self.has_trait(a, v) else 0 for a, v in FEATURES]

    def to_sexpr_positive(self) -> list[str]:
        return [
            f"(Hair {self.id} {self.hair})",
            f"(Eyes {self.id} {self.eyes})",
            f"(Nose {self.id} {self.nose})",
            f"(Feet {self.id} {self.feet})",
        ]

    def to_sexpr_complete(self) -> list[str]:
        atoms: list[str] = []
        for attr, val in FEATURES:
            atom = f"({attr} {self.id} {val})"
            atoms.append(atom if self.has_trait(attr, val) else f"(not {atom})")
        return atoms


@dataclass(frozen=True)
class TrialOutcome:
    step: int
    zoombini: Zoombini
    cliff: str
    passed: bool

    @property
    def safe_a(self) -> bool:
        return self.passed if self.cliff == "A" else not self.passed


@dataclass(frozen=True)
class CandidateClause:
    disjuncts: tuple[tuple[Literal, ...], ...]
    source: str = "tsm"
    weight: float = 1.0

    def evaluate(self, z: Zoombini) -> bool:
        if not self.disjuncts:
            return True
        for conj in self.disjuncts:
            if all(z.has_trait(a, v) == pos for a, v, pos in conj):
                return True
        return False

    def to_readable(self) -> str:
        if not self.disjuncts:
            return "TRUE"
        parts = []
        for conj in self.disjuncts:
            lits = [f"{'' if pos else 'NOT '}{a}={v}" for a, v, pos in conj]
            parts.append("(" + " AND ".join(lits) + ")" if len(lits) > 1 else lits[0])
        return " OR ".join(parts)

    def to_sexpr(self, var: str = "?z") -> str:
        if not self.disjuncts:
            return "(or T (not T))"

        def lit_sexpr(lit: Literal) -> str:
            a, v, pos = lit
            atom = f"({a} {var} {v})"
            return atom if pos else f"(not {atom})"

        conj_strs = []
        for conj in self.disjuncts:
            if len(conj) == 1:
                conj_strs.append(lit_sexpr(conj[0]))
            else:
                conj_strs.append("(and " + " ".join(lit_sexpr(l) for l in conj) + ")")

        if len(conj_strs) == 1:
            return conj_strs[0]
        return "(or " + " ".join(conj_strs) + ")"
