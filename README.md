# ILBAI-Final-Project
Implementation of Tsetlin Machine learning alongside ShadowProver to solve *Logical Journey of the Zoombinis* "Allergic Cliffs" levels for the ILBAI (COGS 4962) Final Project.

## Final Project Description

* **Final Project Type:** O2. Logical AI Cracking a Game That Demands Logical Reasoning and Decision-Making — preferably a game that no one has cracked before with logicist AI. The tools to accomplish this are ShadowProver (automated deductive reasoner), Spectra (automated planner), and ShadowAdjudicator (automated inductive, defeasible reasoner).
* **General AI Topic Area:** Formal logic, Tsetlin Machine learning, and ShadowProver applied to *Zoombinis*.

## Difficulty Tiers

The benchmark evaluates agents across four difficulty tiers of Allergic Cliffs, each increasing the logical complexity of the hidden acceptance rule `SafeA(z)`:

| Tier | Rule Type | Example (`SafeA(z) <=> ...`) |
| :--- | :--- | :--- |
| **Tier 1** | Single literal | `Nose=red` |
| **Tier 2** | Same-attribute disjunction | `Nose=red OR Nose=orange` |
| **Tier 3** | Cross-attribute disjunction | `Eyes=sleepy OR Feet=propeller` |
| **Tier 4** | Negated conjunction (`NOT (A AND B)`) | `NOT Eyes=sleepy OR NOT Feet=propeller` |

## Code Structure

* `benchmark.py` — Runs the 30-seed, 4-tier benchmark in parallel across CPU cores, compares the Standalone TsM and Hybrid TsM + ShadowProver agents, generates `results_chart.png`, and saves sample proof traces.
* `prover_bridge.py` — Bridges Python and ShadowProver (`fol_prove` backed by higher-order E-prover), encoding closed-world Zoombini traits, candidate rule axioms, and negated trial outcomes as FOL refutation queries.
* `tsm_proposer.py` — Wraps `pyTsetlinMachine` (`MultiClassTsetlinMachine`) to make standalone predictions and extract candidate DNF propositional clauses from learned Tsetlin automata states.
* `sim.py` — Headless simulator for Allergic Cliffs, handling hidden rule generation (Tiers 1–4), party generation (16 Zoombinis), and the 6-mistake bridge collapse limit.
* `contracts.py` — Shared data structures (`Zoombini`, `TrialOutcome`, `CandidateClause`) and S-expression serialization helpers.
* `traces/` — Saved ShadowProver input problems and live `eprover-ho` proof outputs from sample episodes.

## Setup & Reproduction

Requires **Python 3.13** (for the `shadowprover` wheel) and a local build of higher-order E-prover (`eprover-ho`).

```bash
# 1. Build higher-order E-prover
git clone [https://github.com/eprover/eprover](https://github.com/eprover/eprover)
cd eprover && ./configure --enable-ho && make rebuild
cd ..

# 2. Install Python dependencies (in a Python 3.13 virtual environment)
pip install [https://shadowprover-spectra.s3.amazonaws.com/py313/shadowprover-1.2.59-py3-none-any.whl](https://shadowprover-spectra.s3.amazonaws.com/py313/shadowprover-1.2.59-py3-none-any.whl)
pip install python-Levenshtein pyTsetlinMachine matplotlib numpy

# 3. Point ShadowProver to your local eprover directory and run the 30-seed benchmark
export EPROVER_HOME="$PWD/eprover/"
python benchmark.py --seeds 30 --backend shadowprover_api
```

## Results

### Overview

Because Tsetlin Machines learn purely inductively (here using `pyTsetlinMachine`), attempting to solve Allergic Cliffs with a standalone Tsetlin Machine frequently produces candidate clauses that logically contradict previously observed trial outcomes. This leads to inefficient guessing and, on harder tiers, complete failure once the 6-mistake limit is reached.

To address this, we implemented a hybrid inductive-deductive architecture that pairs the Tsetlin Machine with the automated deductive reasoner **ShadowProver**. At each step, ShadowProver formally verifies proposed TsM clauses against all observed trials and rejects any clause that entails a contradiction. When TsM proposals are inconsistent or insufficient, the agent falls back to a deductive hypothesis pool (verified by ShadowProver) and uses active information-gathering probes to split remaining hypotheses.

### 30-Seed Benchmark Summary

Both agents were evaluated across **30 seeded episodes per tier** (120 episodes per agent) using the live `shadowprover_api` backend:

| Tier | TsM Win% | Hybrid Win% | TsM Saved (/16) | Hybrid Saved (/16) | TsM Avg Errors | Hybrid Avg Errors | Contradictions Caught/Ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Tier 1** | 50.0% | 100.0% | 13.70 | 16.00 | 4.93 | 2.97 | 24.20 |
| **Tier 2** | 40.0% | 100.0% | 12.47 | 16.00 | 5.03 | 3.23 | 20.60 |
| **Tier 3** | 46.7% | 90.0% | 12.93 | 15.47 | 5.20 | 3.47 | 20.60 |
| **Tier 4** | 23.3% | 96.7% | 11.03 | 15.97 | 5.50 | 3.73 | 18.83 |

* **Total live ShadowProver queries:** 14,447 (68 cache hits)
* **Total inconsistent TsM clauses caught:** 2,527

### Plots & Analysis

The standalone Tsetlin Machine never exceeds a 50.0% win rate in any tier, dropping to **23.3%** on Tier 4 as it repeatedly hits the 6-mistake limit before converging on negated conjunctions. On average, it loses between 2.3 and 5.0 Zoombinis per episode (saving 13.70/16 in Tier 1 down to 11.03/16 in Tier 4).

In contrast, the Hybrid TsM + ShadowProver agent achieves **90.0%–100.0%** win rates across all four tiers, cutting average errors down to 2.97–3.73 per episode and retaining nearly the entire starting party (15.47–16.00 out of 16 saved). The slight dip to 90.0% on Tier 3 reflects seed variance combined with the per-step verification cap (`[:10]`) on surviving fallback hypotheses.

![30-seed Results Graph](results_chart.png)

Overall, these results demonstrate a substantial gain from combining inductive rule generation (Tsetlin Machine) with formal deductive consistency checking (ShadowProver) on a logical-inductive game.

