from __future__ import annotations
import itertools
import random
from contracts import ATTRIBUTES, CandidateClause, TrialOutcome, Zoombini

ALL_TRAIT_COMBOS: list[tuple[str, str, str, str]] = list(
    itertools.product(
        ATTRIBUTES["Hair"],
        ATTRIBUTES["Eyes"],
        ATTRIBUTES["Nose"],
        ATTRIBUTES["Feet"],
    )
)


def sample_hidden_rule(tier: int, rng: random.Random) -> CandidateClause:
    attrs = list(ATTRIBUTES.keys())

    if tier == 1:
        a = rng.choice(attrs)
        v = rng.choice(ATTRIBUTES[a])
        return CandidateClause((((a, v, True),),), source="ground_truth")

    if tier == 2:
        a = rng.choice(attrs)
        v1, v2 = rng.sample(ATTRIBUTES[a], 2)
        return CandidateClause((((a, v1, True),), ((a, v2, True),)), source="ground_truth")

    if tier == 3:
        a1, a2 = rng.sample(attrs, 2)
        v1 = rng.choice(ATTRIBUTES[a1])
        v2 = rng.choice(ATTRIBUTES[a2])
        return CandidateClause((((a1, v1, True),), ((a2, v2, True),)), source="ground_truth")

    if tier == 4:
        a1, a2 = rng.sample(attrs, 2)
        v1 = rng.choice(ATTRIBUTES[a1])
        v2 = rng.choice(ATTRIBUTES[a2])
        return CandidateClause((((a1, v1, False),), ((a2, v2, False),)), source="ground_truth")

    raise ValueError(f"Unsupported tier {tier}; expected 1..4")


class AllergicCliffsEnv:
    def __init__(self, tier: int = 1, seed: int | None = None, max_mistakes: int = 6):
        self.tier = tier
        self.seed = seed
        self.max_mistakes = max_mistakes
        self.rng = random.Random(seed)
        self.rule: CandidateClause = sample_hidden_rule(tier, self.rng)
        self.queue: list[Zoombini] = []
        self.crossed: list[Zoombini] = []
        self.history: list[TrialOutcome] = []
        self.mistakes: int = 0
        self.done: bool = False
        self.won: bool = False
        self.reset(seed)

    def reset(self, seed: int | None = None) -> list[Zoombini]:
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.rule = sample_hidden_rule(self.tier, self.rng)

        for _ in range(200):
            combos = self.rng.sample(ALL_TRAIT_COMBOS, 16)
            party = [
                Zoombini(id=f"z{i+1:02d}", hair=h, eyes=e, nose=n, feet=f)
                for i, (h, e, n, f) in enumerate(combos)
            ]
            n_a = sum(1 for z in party if self.rule.evaluate(z))
            if 3 <= n_a <= 13:
                self.queue = party
                break
        else:
            self.queue = party

        self.crossed = []
        self.history = []
        self.mistakes = 0
        self.done = False
        self.won = False
        return list(self.queue)

    def step(self, zoombini_idx: int, cliff: str) -> TrialOutcome:
        if self.done:
            raise RuntimeError("Episode already finished. Call reset().")
        if cliff not in ("A", "B"):
            raise ValueError(f"Cliff must be 'A' or 'B', got {cliff!r}")

        z = self.queue[zoombini_idx]
        belongs_a = self.rule.evaluate(z)
        passed = belongs_a if cliff == "A" else (not belongs_a)

        outcome = TrialOutcome(
            step=len(self.history) + 1,
            zoombini=z,
            cliff=cliff,
            passed=passed,
        )
        self.history.append(outcome)

        if passed:
            self.queue.pop(zoombini_idx)
            self.crossed.append(z)
            if not self.queue:
                self.done = True
                self.won = True
        else:
            self.mistakes += 1
            if self.mistakes >= self.max_mistakes:
                self.done = True
                self.won = False

        return outcome


if __name__ == "__main__":
    env = AllergicCliffsEnv(tier=3, seed=42)
    print(f"Tier {env.tier} hidden rule: SafeA(z) <=> {env.rule.to_readable()}")
    print(f"Sample Zoombini: {env.queue[0]}")
    print(f"20-bit vector:   {env.queue[0].to_bits()}")
