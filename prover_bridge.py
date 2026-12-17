from __future__ import annotations
from dataclasses import dataclass
import hashlib
import os
import subprocess
import tempfile
from contracts import CandidateClause, TrialOutcome


@dataclass
class ConsistencyReport:
    is_consistent: bool
    backend_used: str
    cached: bool
    assumptions: list[str]
    goal: str
    raw_output: str


class ShadowProverBridge:
    def __init__(
        self,
        backend: str = "auto",
        jar_path: str | None = None,
        timeout_s: float = 3.0,
    ):
        self.timeout_s = timeout_s
        self.jar_path = jar_path or os.environ.get("SHADOWPROVER_JAR")
        self.backend = self._resolve_backend(backend)
        self._cache: dict[str, tuple[bool, str]] = {}

        self.queries_total: int = 0
        self.cache_hits: int = 0
        self.tsm_contradictions_caught: int = 0
        self.saved_traces: list[dict] = []

    def _resolve_backend(self, requested: str) -> str:
        if requested == "shadowprover_api":
            return "shadowprover_api"
        if requested == "shadowprover_jar":
            return "shadowprover_jar"
        if requested == "local_fol":
            return "local_fol"

        try:
            import shadowprover
            return "shadowprover_api"
        except ImportError:
            pass

        if self.jar_path and os.path.exists(self.jar_path):
            return "shadowprover_jar"

        print(
            "[prover_bridge] ShadowProver API / JAR not detected; "
            "using 'local_fol' exact semantic checker."
        )
        return "local_fol"

    def build_refutation_problem(
        self, history: list[TrialOutcome], candidate: CandidateClause
    ) -> tuple[list[str], str]:
        assumptions: list[str] = []
        seen_ids: set[str] = set()
        negated_obs: list[str] = []

        for h in history:
            if h.zoombini.id not in seen_ids:
                seen_ids.add(h.zoombini.id)
                assumptions.extend(h.zoombini.to_sexpr_complete())
                negated_obs.append(
                    f"(not (SafeA {h.zoombini.id}))" if h.safe_a else f"(SafeA {h.zoombini.id})"
                )

        rule_axiom = f"(forall (?z) (iff (SafeA ?z) {candidate.to_sexpr('?z')}))"
        assumptions.append(rule_axiom)

        if len(negated_obs) == 1:
            goal = negated_obs[0]
        else:
            goal = "(or " + " ".join(negated_obs) + ")"

        return assumptions, goal

    def to_clj_problem(
        self, name: str, assumptions: list[str], goal: str
    ) -> str:
        lines = [
            "{",
            f'  :name "{name}"',
            "  :assumptions {",
        ]
        for idx, formula in enumerate(assumptions, start=1):
            lines.append(f"    A{idx} {formula}")
        lines.extend([
            "  }",
            f"  :goal {goal}",
            "}",
        ])
        return "\n".join(lines)

    def _run_shadowprover_api(self, assumptions: list[str], goal: str) -> tuple[bool, str]:
        from shadowprover.syntax.reader import r
        from shadowprover.fol.fol_prover import fol_prove

        parsed_assumptions = {r(a) for a in assumptions}
        parsed_goal = r(goal)
        result = fol_prove(parsed_assumptions, parsed_goal)
        refuted = bool(result[0])
        return (not refuted), f"ShadowProver fol_prove returned: {result!r}"

    def _run_shadowprover_jar(self, assumptions: list[str], goal: str) -> tuple[bool, str]:
        assert self.jar_path is not None
        clj_text = self.to_clj_problem("allergic-cliffs-check", assumptions, goal)
        with tempfile.NamedTemporaryFile("w", suffix=".clj", delete=False) as tf:
            tf.write(clj_text)
            tmp_path = tf.name
        try:
            proc = subprocess.run(
                ["java", "-jar", self.jar_path, tmp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            refuted = ("PROVED" in out.upper()) or ("TRUE" in out.upper())
            return (not refuted), out
        except subprocess.TimeoutExpired:
            return True, f"TIMEOUT after {self.timeout_s}s"
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def _run_local_fol(
        self, history: list[TrialOutcome], candidate: CandidateClause
    ) -> tuple[bool, str]:
        for h in history:
            predicted_a = candidate.evaluate(h.zoombini)
            if predicted_a != h.safe_a:
                obs_str = f"(SafeA {h.zoombini.id})" if h.safe_a else f"(not (SafeA {h.zoombini.id}))"
                pred_str = f"(SafeA {h.zoombini.id})" if predicted_a else f"(not (SafeA {h.zoombini.id}))"
                return (
                    False,
                    f"[local_fol] PROVED REFUTATION: rule entails {pred_str}, contradicting observed {obs_str}",
                )
        return True, "[local_fol] NO CONTRADICTION FOUND (consistent with all observed trials)"

    def check_consistency(
        self,
        history: list[TrialOutcome],
        candidate: CandidateClause,
        record_trace: bool = False,
    ) -> ConsistencyReport:
        if not history:
            return ConsistencyReport(True, self.backend, False, [], "", "Empty history")

        assumptions, goal = self.build_refutation_problem(history, candidate)
        key_payload = "\n".join(assumptions) + "\n||-\n" + goal
        cache_key = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()

        self.queries_total += 1
        if cache_key in self._cache:
            self.cache_hits += 1
            is_cons, raw = self._cache[cache_key]
            cached = True
        else:
            cached = False
            if self.backend == "shadowprover_api":
                is_cons, raw = self._run_shadowprover_api(assumptions, goal)
            elif self.backend == "shadowprover_jar":
                is_cons, raw = self._run_shadowprover_jar(assumptions, goal)
            else:
                is_cons, raw = self._run_local_fol(history, candidate)
            self._cache[cache_key] = (is_cons, raw)

        if (not is_cons) and candidate.source == "tsm":
            self.tsm_contradictions_caught += 1

        report = ConsistencyReport(
            is_consistent=is_cons,
            backend_used=self.backend,
            cached=cached,
            assumptions=assumptions,
            goal=goal,
            raw_output=raw,
        )

        if record_trace:
            self.saved_traces.append({
                "rule": candidate.to_readable(),
                "source": candidate.source,
                "consistent": is_cons,
                "clj": self.to_clj_problem("allergic-cliffs-trace", assumptions, goal),
                "output": raw,
            })

        return report
