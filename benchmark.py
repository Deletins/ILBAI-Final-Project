from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import os
import statistics
import matplotlib.pyplot as plt
import numpy as np

from contracts import ATTRIBUTES, CandidateClause, FEATURES, TrialOutcome, Zoombini
from prover_bridge import ShadowProverBridge
from sim import AllergicCliffsEnv
from tsm_proposer import TsMProposer


def build_deductive_hypothesis_pool() -> list[CandidateClause]:
    pool: list[CandidateClause] = []
    for a, v in FEATURES:
        pool.append(CandidateClause((((a, v, True),),), source="deductive_fallback"))
    for (a1, v1), (a2, v2) in itertools.combinations(FEATURES, 2):
        pool.append(
            CandidateClause((((a1, v1, True),), ((a2, v2, True),)), source="deductive_fallback")
        )
    attrs = list(ATTRIBUTES.keys())
    for a1, a2 in itertools.combinations(attrs, 2):
        for v1 in ATTRIBUTES[a1]:
            for v2 in ATTRIBUTES[a2]:
                pool.append(
                    CandidateClause(
                        (((a1, v1, False),), ((a2, v2, False),)),
                        source="deductive_fallback",
                    )
                )
    return pool


DEDUCTIVE_POOL = build_deductive_hypothesis_pool()


class StandaloneTsMAgent:
    def __init__(self) -> None:
        self.tsm = TsMProposer()

    def choose_action(self, env: AllergicCliffsEnv) -> tuple[int, str]:
        known_safe_a = {h.zoombini.id: h.safe_a for h in env.history}
        for idx, z in enumerate(env.queue):
            if z.id in known_safe_a:
                return idx, ("A" if known_safe_a[z.id] else "B")

        cliff = self.tsm.predict_cliff(env.history, env.queue[0])
        return 0, cliff


class HybridTsMProverAgent:
    def __init__(self, prover: ShadowProverBridge, record_traces: bool = False):
        self.tsm = TsMProposer()
        self.prover = prover
        self.record_traces = record_traces
        self._surviving_pool: list[CandidateClause] = []

    def reset_episode(self) -> None:
        self._surviving_pool = list(DEDUCTIVE_POOL)

    def _select_best_move(
        self, queue: list[Zoombini], consistent_rules: list[CandidateClause]
    ) -> tuple[int, str]:
        for idx, z in enumerate(queue):
            votes = {r.evaluate(z) for r in consistent_rules}
            if len(votes) == 1:
                return idx, ("A" if next(iter(votes)) else "B")

        best_idx = 0
        best_balance = float("inf")
        best_majority_a = True
        total = len(consistent_rules)
        for idx, z in enumerate(queue):
            n_a = sum(1 for r in consistent_rules if r.evaluate(z))
            balance = abs(n_a - (total / 2.0))
            if balance < best_balance:
                best_balance = balance
                best_idx = idx
                best_majority_a = n_a >= (total - n_a)
        return best_idx, ("A" if best_majority_a else "B")

    def choose_action(self, env: AllergicCliffsEnv) -> tuple[int, str]:
        known_safe_a = {h.zoombini.id: h.safe_a for h in env.history}
        for idx, z in enumerate(env.queue):
            if z.id in known_safe_a:
                return idx, ("A" if known_safe_a[z.id] else "B")

        if not env.history:
            return 0, "A"

        tsm_candidates = self.tsm.propose_clauses(env.history)
        consistent_tsm: list[CandidateClause] = []
        for cand in tsm_candidates:
            report = self.prover.check_consistency(
                env.history, cand, record_trace=self.record_traces
            )
            if report.is_consistent:
                consistent_tsm.append(cand)

        last_obs = env.history[-1]
        self._surviving_pool = [
            r for r in self._surviving_pool if r.evaluate(last_obs.zoombini) == last_obs.safe_a
        ]

        if consistent_tsm and len(self._surviving_pool) <= 3:
            return self._select_best_move(env.queue, consistent_tsm)

        verified_pool: list[CandidateClause] = []
        for cand in self._surviving_pool[:10]:
            if self.prover.check_consistency(env.history, cand).is_consistent:
                verified_pool.append(cand)

        active_rules = consistent_tsm + verified_pool
        if not active_rules:
            return 0, self.tsm.predict_cliff(env.history, env.queue[0])

        return self._select_best_move(env.queue, active_rules)


def run_episode(tier: int, seed: int, agent) -> dict:
    env = AllergicCliffsEnv(tier=tier, seed=seed)
    if hasattr(agent, "reset_episode"):
        agent.reset_episode()

    while not env.done:
        idx, cliff = agent.choose_action(env)
        env.step(idx, cliff)

    return {
        "won": int(env.won),
        "saved": len(env.crossed),
        "mistakes": env.mistakes,
        "hidden_rule": env.rule.to_readable(),
    }


def _run_tsm_worker(task: tuple[int, int]) -> dict:
    tier, seed = task
    return run_episode(tier, seed=seed, agent=StandaloneTsMAgent())


def _run_hyb_worker(task: tuple[int, int, str, str | None]) -> dict:
    tier, seed, backend, jar_path = task
    prover = ShadowProverBridge(backend=backend, jar_path=jar_path)
    agent = HybridTsMProverAgent(prover=prover)
    res = run_episode(tier, seed=seed, agent=agent)
    res["queries_total"] = prover.queries_total
    res["cache_hits"] = prover.cache_hits
    res["tsm_contradictions_caught"] = prover.tsm_contradictions_caught
    return res


def save_sample_trace(tier: int, seed: int, backend: str, jar_path: str | None) -> None:
    os.makedirs("traces", exist_ok=True)
    prover = ShadowProverBridge(backend=backend, jar_path=jar_path)
    agent = HybridTsMProverAgent(prover=prover, record_traces=True)
    res = run_episode(tier=tier, seed=seed, agent=agent)

    out_path = os.path.join("traces", f"trace_tier{tier}_seed{seed}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"=== Allergic Cliffs Trace (Tier {tier}, Seed {seed}) ===\n")
        f.write(f"Hidden Rule:   SafeA(z) <=> {res['hidden_rule']}\n")
        f.write(f"Outcome:       {'WIN' if res['won'] else 'LOSS'} "
                f"({res['saved']}/16 saved, {res['mistakes']} mistakes)\n")
        f.write(f"Backend:       {prover.backend}\n")
        f.write(f"TsM Contradictions Caught: {prover.tsm_contradictions_caught}\n\n")
        for i, tr in enumerate(prover.saved_traces[:6], start=1):
            status = "CONSISTENT" if tr["consistent"] else "CONTRADICTION CAUGHT"
            f.write(f"--- Query #{i} [{status}] ({tr['source']}) ---\n")
            f.write(f"Candidate Rule: {tr['rule']}\n")
            f.write(f"{tr['clj']}\n")
            f.write(f"Prover Output:  {tr['output']}\n\n")
    print(f"[trace] Saved sample proof trace -> {out_path}")


def plot_results(summary: list[dict], out_file: str = "results_chart.png") -> None:
    tiers = [f"Tier {r['tier']}" for r in summary]
    x = np.arange(len(tiers))
    width = 0.35

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

    ax1.bar(x - width / 2, [r["tsm_win"] * 100 for r in summary], width, label="Standalone TsM", color="#d97706")
    ax1.bar(x + width / 2, [r["hyb_win"] * 100 for r in summary], width, label="Hybrid TsM + ShadowProver", color="#1b365d")
    ax1.set_ylabel("Win Rate (%)")
    ax1.set_title("Allergic Cliffs Win Rate by Tier")
    ax1.set_xticks(x)
    ax1.set_xticklabels(tiers)
    ax1.set_ylim(0, 108)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    ax2.bar(x - width / 2, [r["tsm_saved"] for r in summary], width, label="Standalone TsM", color="#d97706")
    ax2.bar(x + width / 2, [r["hyb_saved"] for r in summary], width, label="Hybrid TsM + ShadowProver", color="#1b365d")
    ax2.set_ylabel("Avg. Zoombinis Saved (out of 16)")
    ax2.set_title("Average Zoombinis Saved by Tier")
    ax2.set_xticks(x)
    ax2.set_xticklabels(tiers)
    ax2.set_ylim(0, 17.5)
    ax2.legend()
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_file, dpi=200)
    print(f"[plot] Saved benchmark chart -> {out_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zoombinis Allergic Cliffs Benchmark")
    parser.add_argument("--seeds", type=int, default=30, help="Episodes per tier (default: 30)")
    parser.add_argument(
        "--backend",
        choices=["auto", "shadowprover_api", "shadowprover_jar", "local_fol"],
        default="auto",
    )
    parser.add_argument("--jar", type=str, default=None, help="Path to ShadowProver JAR")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="Parallel worker processes")
    args = parser.parse_args()

    resolved_backend = ShadowProverBridge(backend=args.backend, jar_path=args.jar).backend

    summary: list[dict] = []
    total_queries = 0
    total_cache_hits = 0
    total_caught = 0

    print(
        f"\nRunning {args.seeds} seeded episodes x 4 tiers "
        f"(backend={resolved_backend}, workers={args.workers})...\n"
    )
    header = (
        f"{'Tier':<6} | {'TsM Win%':>8} | {'Hyb Win%':>8} | "
        f"{'TsM Saved':>9} | {'Hyb Saved':>9} | {'TsM Err':>7} | {'Hyb Err':>7} | {'Caught/Ep':>9}"
    )
    print(header)
    print("-" * len(header))

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for tier in (1, 2, 3, 4):
            tsm_tasks = [(tier, tier * 1000 + s) for s in range(args.seeds)]
            hyb_tasks = [(tier, tier * 1000 + s, resolved_backend, args.jar) for s in range(args.seeds)]

            tsm_runs = list(pool.map(_run_tsm_worker, tsm_tasks))
            hyb_runs = list(pool.map(_run_hyb_worker, hyb_tasks))

            caught_tier = sum(r["tsm_contradictions_caught"] for r in hyb_runs)
            total_queries += sum(r["queries_total"] for r in hyb_runs)
            total_cache_hits += sum(r["cache_hits"] for r in hyb_runs)
            total_caught += caught_tier

            row = {
                "tier": tier,
                "tsm_win": statistics.mean(r["won"] for r in tsm_runs),
                "hyb_win": statistics.mean(r["won"] for r in hyb_runs),
                "tsm_saved": statistics.mean(r["saved"] for r in tsm_runs),
                "hyb_saved": statistics.mean(r["saved"] for r in hyb_runs),
                "tsm_err": statistics.mean(r["mistakes"] for r in tsm_runs),
                "hyb_err": statistics.mean(r["mistakes"] for r in hyb_runs),
                "caught_per_ep": caught_tier / args.seeds,
            }
            summary.append(row)
            print(
                f"Tier {tier:<1} | {row['tsm_win']*100:7.1f}% | {row['hyb_win']*100:7.1f}% | "
                f"{row['tsm_saved']:9.2f} | {row['hyb_saved']:9.2f} | "
                f"{row['tsm_err']:7.2f} | {row['hyb_err']:7.2f} | {row['caught_per_ep']:9.2f}"
            )

    print(
        f"\nTotal ShadowProver queries: {total_queries} "
        f"(cache hits: {total_cache_hits}, "
        f"total TSM_CONTRADICTION_CAUGHT: {total_caught})"
    )

    plot_results(summary)
    save_sample_trace(tier=1, seed=1001, backend=resolved_backend, jar_path=args.jar)
    save_sample_trace(tier=3, seed=3001, backend=resolved_backend, jar_path=args.jar)


if __name__ == "__main__":
    main()
