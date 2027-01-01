"""Capability refusal only; does not admit any capture or output authority."""
import os
from output_budget_errors import OutputBudgetRefused


def require_candidate_output_platform():
    if os.name != "posix":
        raise OutputBudgetRefused("candidate output requires POSIX custody")
    try:
        import fcntl
    except ModuleNotFoundError as exc:
        if exc.name != "fcntl":
            raise
        raise OutputBudgetRefused("candidate output requires POSIX custody") from exc
    if not callable(getattr(fcntl, "flock", None)):
        raise OutputBudgetRefused("candidate output requires POSIX custody")
