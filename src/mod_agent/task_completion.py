"""Version-bound repair progress. Independent decisions belong to the evaluator."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RepairProgress:
    candidate_ref: str | None
    has_patch: bool
    syntax: str
    public_check: str
    behavior_check: str | None = None

    def __post_init__(self):
        if self.behavior_check is not None:
            if self.public_check == "not_configured" or self.behavior_check not in (
                "not_run", "baseline_passed", "reproduced", "passed", "failed", "error"
            ):
                raise ValueError("Invalid behavior verification state")
            if self.behavior_check in ("passed", "failed") and (not self.has_patch or self.syntax != "passed"):
                raise ValueError("Behavior result without a valid candidate")
            if self.public_check == "passed" and self.behavior_check != "passed":
                raise ValueError("Regression pass cannot replace the behavior check")
        if self.syntax not in ("passed", "failed", "not_run") or self.public_check not in (
            "not_configured", "not_run", "passed", "failed", "unavailable", "timeout", "limit"
        ):
            raise ValueError("Unknown verification state")
        if self.has_patch and not self.candidate_ref:
            raise ValueError("Missing candidate identity")
        if not self.has_patch and (self.syntax != "not_run" or self.public_check not in ("not_run", "not_configured")):
            raise ValueError("Checks require a nonempty patch")
        if self.syntax != "passed" and self.public_check not in ("not_run", "not_configured"):
            raise ValueError("Public status without a valid source revision")

    @classmethod
    def initial(cls, *, public: bool, prove_repair: bool = False) -> RepairProgress:
        return cls(None, False, "not_run", "not_run" if public else "not_configured",
                   "not_run" if prove_repair else None)

    def edited(self, candidate_ref: str, *, has_patch: bool, errors: bool) -> RepairProgress:
        # 为什么要有它：即使只改一个字符，前一版的通过记录也不能授权新版交接。
        fresh = self.initial(public=self.public_check != "not_configured", prove_repair=self.behavior_check is not None)
        return replace(fresh, candidate_ref=candidate_ref, has_patch=has_patch,
                       syntax=("failed" if errors else "passed") if has_patch else "not_run")

    def checked(self, revision: str, receipt: dict) -> RepairProgress:
        if revision != self.candidate_ref or not self.has_patch or self.public_check == "not_configured":
            raise ValueError("Public check does not belong to the current patch")
        state = receipt.get("status")
        code = receipt.get("exit_code")
        if state == "completed" and type(code) is int:
            state = "passed" if code == 0 else "failed"
        elif state not in ("timeout", "unavailable", "limit"):
            raise ValueError("Invalid public check receipt")
        return replace(self, public_check=state)

    @property
    def requirement(self) -> str:
        if self.behavior_check is not None:
            return ("Finish requires the same behavior assertion to fail on the original and pass on "
                    "the current patch, plus passing public regression tests.")
        if self.public_check == "not_configured":
            return "Finish hands off a nonempty, syntactically valid patch. No public test is configured."
        return "Finish requires a nonempty, syntactically valid patch and a passing Run on that revision."

    @property
    def blocker(self) -> str | None:
        if not self.candidate_ref or not self.has_patch:
            return "candidate_required"
        if (self.syntax != "passed" or self.public_check not in ("passed", "not_configured")
                or self.behavior_check not in (None, "passed")):
            return "current_check_required"
        return None

    def next_step(self) -> str:
        if self.behavior_check in ("not_run", "baseline_passed"):
            return "Run a Python test asserting the expected behavior. It must fail on the original code."
        if self.blocker == "candidate_required":
            return "No net patch yet. Read the relevant production code and use Edit to change it."
        if self.syntax != "passed":
            return "Fix the syntax error with Edit using the current excerpt. Read more lines if needed."
        if self.behavior_check == "failed":
            return "Your test still fails. Inspect the current implementation and Edit it again. The same test will rerun."
        if self.behavior_check == "error":
            return "The behavior check did not reach its assertion. Inspect the error before retrying."
        if self.public_check == "failed":
            return "Use the failing public output to revise this patch with Edit, then Run again."
        if self.public_check in ("unavailable", "timeout", "limit"):
            return "Public verification is incomplete. Inspect the failure. The patch is saved but cannot be handed off as verified."
        if self.blocker:
            return "Call Run on this patch. Check only validates syntax."
        return "Call Finish now to hand off this revision for independent evaluation."

    def decision(self, *, prepared, output) -> dict:
        if prepared.version_identity != self.candidate_ref or output.get("candidate_ref") != self.candidate_ref:
            raise ValueError("Candidate changed before handoff")
        return {"accepted": self.blocker is None, "candidate_ref": self.candidate_ref,
                "whole_task_delivered": False}

    def delivery(self, *, explicit_finish: bool) -> dict:
        if explicit_finish and self.blocker:
            raise ValueError("Handoff does not match the current check")
        return {"candidate_ref": self.candidate_ref, "has_patch": self.has_patch,
                "syntax": self.syntax, "public_check": self.public_check,
                **({"behavior_check": self.behavior_check} if self.behavior_check is not None else {}),
                "ready_for_review": self.blocker is None and self.public_check == "passed",
                "explicit_finish": explicit_finish, "independent": "not_evaluated"}


def with_independent_result(delivery: dict, *, resolved: bool | None) -> dict:
    """Project the trusted evaluator's decision without modifying the solver's original evidence."""
    if resolved is not None and type(resolved) is not bool:
        raise ValueError("Invalid independent verdict")
    if resolved is True and (delivery.get("has_patch") is not True or not delivery.get("candidate_ref")):
        raise ValueError("Independent success requires a patch")
    state = "unconfirmed" if resolved is None else ("passed" if resolved else "failed")
    return {**delivery, "independent": state}
