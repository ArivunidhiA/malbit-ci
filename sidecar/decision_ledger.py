"""P3 — the decision ledger: four independent axes, real approval identity,
provenance-tracked fields, and views that never launder a guess into a fact.

Why the module has this shape, item by item:

* `P3.001` separate review/commitment/execution/validity axes — one `status`
  enum is the defect this item names. "A human read it", "the organization
  agreed to do it", "somebody did it" and "it has not been superseded" are
  four different questions with four different answers, and collapsing them
  forces every consumer to guess which one it is looking at. Each axis
  therefore carries its own state set and its own legal-transition table, and
  the reducer REFUSES an illegal move (visibly, into `refused`) instead of
  quietly accepting it.
* `P3.002` account/device/role approval identity — the acceptance is "no
  `local_user` authority". An OS session name is not a person: on a shared
  shop-floor terminal it is the same string for everyone who walks up. An
  approval must name a directory account, the device it came from, and the
  role that grants the authority; shared and OS-owned account names are
  refused at write time rather than filtered later.
* `P3.003` field provenance and amendment flow — every field records HOW it
  got its value. An amendment is a separate event kind that can only ever
  write `admin_amended`, so a post-hoc edit is structurally incapable of
  re-labelling itself as something the room said. The prior value stays on
  the field, which is what makes the amendment visible rather than merely
  logged.
* `P3.004` owner/date explicit-null rules — an unknown owner is an EXPLICIT
  null carrying provenance `unstated`, present from the moment the decision is
  created. It is never defaulted to the speaker, never to "unassigned", and
  `inferred` provenance is refused for owner/due_date outright. Guessing who
  owns an action is the most damaging fabrication this feature can produce,
  because unlike a wrong number nobody in the room ever hears it read back.
* `P3.005` second approval for a high-risk profile — enforced by the reducer,
  not by whichever screen happens to call it. A high-risk commitment needs two
  live approvals from two distinct accounts on two distinct devices.
* `P3.006` open-action / carry-forward views — confirmed items only. A
  candidate that reappears on next week's agenda has been promoted to fact by
  nothing more than the passage of time.
* `P3.007` candidate/confirmed metrics — two separate buckets, deliberately
  with no merged total, so "how much review work is outstanding" can never be
  mistaken for "how much the plant has actually agreed to".

The log is append-only and the state is a pure reduction over it, exactly as
in `notes.py`; the durable store IS that store, subclassed, because the
durability and torn-tail semantics required here are identical and a second
copy of them would be a second thing to keep correct.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable

from citations import EvidenceSpan
from notes import NoteStore, NoteStoreError, sanitize_markdown

if os.name == "nt":  # folder handles, owner-only checks; see that module
    import windows_capture_os as os

LEDGER_SCHEMA_VERSION = 1

EVENT_KINDS = frozenset({
    "decision_proposed",
    "axis_transitioned",
    "field_set",
    "field_amended",
    "approval_recorded",
    "approval_revoked",
    "risk_profile_set",
})
RECONCILIATION_BATCH_KIND = "reconciliation_batch"
MAX_RECONCILIATION_BATCH_EVENTS = 4096
MAX_RECONCILIATION_BATCH_BYTES = 8 * 1024 * 1024


def reconciliation_batch_id(events: Iterable[dict]) -> str:
    """Return the content address for one reconciliation transaction.

    Per-event timestamps and UUIDs are intentionally excluded: a retry of the
    same semantic model result must name the same transaction.  The canonical
    payload is nevertheless bounded so a syntactically small batch cannot
    hide an unbounded string inside one nested event.
    """
    stable_events = [
        {key: value for key, value in event.items() if key not in {"at", "event_id"}}
        for event in events
    ]
    canonical = json.dumps(
        stable_events,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    if len(canonical) > MAX_RECONCILIATION_BATCH_BYTES:
        raise LedgerValidationError("reconciliation batch payload is oversized")
    return hashlib.sha256(canonical).hexdigest()


def expand_reconciliation_batches(events: Iterable[dict]) -> list[dict]:
    """Project one-line reconciler transactions into their logical events.

    A repeated transaction id is ignored. This makes a post-export retry
    idempotent while preserving the existing event stream API for readers.
    """
    expanded: list[dict] = []
    seen_batches: dict[str, str] = {}
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("kind") != RECONCILIATION_BATCH_KIND:
            expanded.append(event)
            continue
        if set(event) != {"kind", "event_id", "session_id", "events"}:
            raise LedgerValidationError("malformed reconciliation batch envelope")
        batch_id = event.get("event_id")
        session_id = event.get("session_id")
        nested = event.get("events")
        if (
            not isinstance(batch_id, str)
            or len(batch_id) != 64
            or any(ch not in "0123456789abcdef" for ch in batch_id)
            or not isinstance(session_id, str)
            or not session_id
            or not isinstance(nested, list)
            or not 1 <= len(nested) <= MAX_RECONCILIATION_BATCH_EVENTS
        ):
            raise LedgerValidationError("malformed reconciliation batch identity")
        canonical = json.dumps(
            event, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        prior = seen_batches.get(batch_id)
        if prior is not None:
            if prior != canonical:
                raise LedgerValidationError(
                    "conflicting reconciliation batches share an event_id"
                )
            continue
        validated = []
        for item in nested:
            if not isinstance(item, dict) or item.get("kind") not in EVENT_KINDS:
                raise LedgerValidationError("reconciliation batch has an invalid event")
            if not isinstance(item.get("decision_id"), str) or not item["decision_id"]:
                raise LedgerValidationError("reconciliation batch event lacks identity")
            if item.get("kind") == "decision_proposed" and item.get("session_id") != session_id:
                raise LedgerValidationError("reconciliation batch crosses session identity")
            payload = {
                key: value
                for key, value in item.items()
                if key not in {"schema", "event_id", "kind", "at"}
            }
            new_event(item["kind"], **payload)
            validated.append(item)
        if reconciliation_batch_id(validated) != batch_id:
            raise LedgerValidationError(
                "reconciliation batch event_id does not match its content"
            )
        seen_batches[batch_id] = canonical
        expanded.extend(validated)
    return expanded

DECISION_KINDS = ("decision", "action")

# --------------------------------------------------------------------------
# P3.001 — four axes, four state machines.
# --------------------------------------------------------------------------

AXES = ("review", "commitment", "execution", "validity")

AXIS_STATES: dict[str, tuple[str, ...]] = {
    # Has a human looked at this and said it is really what was said?
    "review": ("candidate", "confirmed", "rejected"),
    # Did the organization actually agree to do it?
    "commitment": ("none", "proposed", "committed", "declined", "withdrawn"),
    # Has anyone done it?
    "execution": ("not_started", "in_progress", "blocked", "done", "cancelled"),
    # Does it still stand, or has something later replaced it?
    "validity": ("valid", "superseded", "void"),
}

# Every axis starts at its most conservative value. In particular review
# starts at `candidate`: extraction produces candidates, never facts.
AXIS_INITIAL: dict[str, str] = {
    "review": "candidate",
    "commitment": "none",
    "execution": "not_started",
    "validity": "valid",
}

LEGAL_TRANSITIONS: dict[str, dict[str, frozenset[str]]] = {
    "review": {
        "candidate": frozenset({"confirmed", "rejected"}),
        # A confirmation can be taken back; reviewers are wrong sometimes.
        "confirmed": frozenset({"rejected"}),
        # But a rejected item goes back through review before it can be
        # confirmed. rejected -> confirmed in one step would let a single
        # click undo somebody's rejection with no second look at the audio.
        "rejected": frozenset({"candidate"}),
    },
    "commitment": {
        "none": frozenset({"proposed"}),
        "proposed": frozenset({"committed", "declined", "withdrawn"}),
        "committed": frozenset({"withdrawn"}),
        "declined": frozenset({"proposed"}),
        "withdrawn": frozenset({"proposed"}),
    },
    "execution": {
        # `not_started -> done` is deliberately absent. Recording a completion
        # with no record that work ever began erases the only trace that the
        # action was actually worked, which is most of what an execution axis
        # is for. The honest path costs one extra event.
        "not_started": frozenset({"in_progress", "blocked", "cancelled"}),
        "in_progress": frozenset({"blocked", "done", "cancelled"}),
        "blocked": frozenset({"in_progress", "cancelled"}),
        "done": frozenset({"in_progress"}),  # reopened: it did not hold
        # Terminal. Reviving a cancelled action in place hides that it was
        # once dropped; the honest move is a new action referencing this one.
        "cancelled": frozenset(),
    },
    "validity": {
        "valid": frozenset({"superseded", "void"}),
        "superseded": frozenset({"void"}),
        "void": frozenset(),
    },
}

# --------------------------------------------------------------------------
# P3.002 — who is allowed to approve.
# --------------------------------------------------------------------------

# Roles that may carry approval authority at all. `operator`, `observer` and
# `guest` are real roles in a meeting and are deliberately not here.
APPROVER_ROLES = frozenset({"engineer", "quality", "manager", "plant_manager"})

# Account names that are NOT a person. `local_user` is the one the acceptance
# criterion names, but it is one instance of a family: OS-owned and shared
# logins identify a seat, not an approver, and an approval attributed to a
# seat cannot be traced back to anybody who can be asked about it.
NON_AUTHORITATIVE_ACCOUNT_IDS = frozenset({
    "", "local_user", "localuser", "local-user", "local", "localhost",
    "user", "users", "default", "defaultuser", "default_user",
    "unknown", "anonymous", "guest", "shared", "kiosk", "shopfloor",
    "admin", "administrator", "root", "system", "operator", "nobody",
})

RISK_PROFILES = ("standard", "high_risk")

# P3.005: the whole policy, in one place, read by the reducer.
REQUIRED_APPROVALS: dict[str, int] = {"standard": 1, "high_risk": 2}

# --------------------------------------------------------------------------
# P3.003 / P3.004 — field provenance.
# --------------------------------------------------------------------------

PROVENANCE_KINDS = (
    "spoken",         # said in the meeting; must carry an evidence span
    "typed",          # a human typed it into the app during the meeting
    "inferred",       # a model concluded it; nobody said it outright
    "admin_amended",  # edited after the fact; only `field_amended` writes this
    "unstated",       # explicitly nobody said, and we are not guessing
)

# Fields where a guess is worse than a blank. See the module docstring.
EXPLICIT_NULL_FIELDS = ("owner", "due_date")

# An explicit calendar date. A spoken phrase like "next week" has no anchor in
# the record, so resolving it to a date is an inference; the honest storage is
# the explicit null plus the phrase left in the decision text.
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class LedgerValidationError(ValueError):
    """A malformed event. Never written to the log."""


class LedgerConcurrentWrite(RuntimeError):
    """The ledger changed after a caller formed a conditional transaction."""


class ApprovalIdentityError(LedgerValidationError):
    """An approval that cannot be attributed to a person (P3.002)."""


# The store below is `notes.NoteStore`, so a persistence failure surfaces as
# its error type. Aliased rather than subclassed: it is genuinely the same
# failure, and a parallel hierarchy would only mean callers catching two
# things that mean one thing.
LedgerStoreError = NoteStoreError


@dataclass(frozen=True)
class ApprovalIdentity:
    """Account + device + role. All three, always (P3.002).

    The account says who, the device says from where, and the role says by
    what authority. Two of the three are not enough: an account with no device
    cannot be distinguished from an unattended session, and a device with no
    role cannot answer whether that person was allowed to approve at all.
    """

    account_id: str
    device_id: str
    role: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Approval:
    approval_id: str
    identity: ApprovalIdentity
    at: float = 0.0
    revoked: bool = False

    def to_dict(self) -> dict:
        return {
            "approval_id": self.approval_id,
            "identity": self.identity.to_dict(),
            "at": self.at,
            "revoked": self.revoked,
        }


@dataclass(frozen=True)
class FieldValue:
    """One field, plus the story of how it got its value (P3.003).

    `prior_value`/`prior_provenance` are kept on the CURRENT value rather than
    left implicit in the log, because the amendment has to be visible in the
    thing the UI renders. A history you have to go read the log to discover is
    a history nobody discovers.
    """

    name: str
    value: Any = None
    provenance: str = "unstated"
    evidence: EvidenceSpan | None = None
    amended_by: ApprovalIdentity | None = None
    amendment_reason: str | None = None
    prior_value: Any = None
    prior_provenance: str | None = None
    at: float = 0.0

    @property
    def is_explicit_null(self) -> bool:
        return self.value is None and self.provenance == "unstated"

    @property
    def amended(self) -> bool:
        return self.provenance == "admin_amended"

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "value": self.value,
            "provenance": self.provenance,
            "evidence": self.evidence.to_dict() if self.evidence else None,
            "amended_by": (self.amended_by.to_dict()
                           if self.amended_by else None),
            "amendment_reason": self.amendment_reason,
            "prior_value": self.prior_value,
            "prior_provenance": self.prior_provenance,
            "at": self.at,
        }


@dataclass
class Decision:
    decision_id: str
    session_id: str | None = None
    kind: str = "decision"
    text: str = ""
    risk_profile: str = "standard"
    review: str = AXIS_INITIAL["review"]
    commitment: str = AXIS_INITIAL["commitment"]
    execution: str = AXIS_INITIAL["execution"]
    validity: str = AXIS_INITIAL["validity"]
    fields: dict[str, FieldValue] = field(default_factory=dict)
    approvals: list[Approval] = field(default_factory=list)
    # Transitions the reducer refused. Kept so the UI can say WHY the button
    # did nothing; a silent refusal reads as a bug and gets worked around.
    refused: list[dict] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    # In-memory provenance from the proposal, not an editable ledger field.
    source_utt_ids: tuple[str, ...] = ()

    def axis(self, name: str) -> str:
        return getattr(self, name)

    @property
    def live_approvals(self) -> list[Approval]:
        return [approval for approval in self.approvals if not approval.revoked]

    def to_dict(self) -> dict:
        return {
            "schema": LEDGER_SCHEMA_VERSION,
            "decision_id": self.decision_id,
            "session_id": self.session_id,
            "kind": self.kind,
            "text": self.text,
            "risk_profile": self.risk_profile,
            "axes": {name: self.axis(name) for name in AXES},
            "fields": {name: value.to_dict()
                       for name, value in self.fields.items()},
            "approvals": [approval.to_dict() for approval in self.approvals],
            "approval_deficit": approval_deficit(self),
            "lapsed_authority": lapsed_authority(self),
            "refused": list(self.refused),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _now() -> float:
    return time.time()


# --------------------------------------------------------------------------
# Write-time validation. Everything decidable without knowing current state is
# rejected HERE, so a malformed event never reaches the durable log.
# --------------------------------------------------------------------------

def validate_identity(raw: Any) -> ApprovalIdentity:
    """Turn a raw identity into an `ApprovalIdentity`, or refuse it.

    P3.002: refusal is the point. Normalizing an unusable identity into
    something that looks usable is how `local_user` ends up holding authority
    over a safety decision.
    """
    if isinstance(raw, ApprovalIdentity):
        account_id, device_id, role = raw.account_id, raw.device_id, raw.role
    elif isinstance(raw, dict):
        account_id = str(raw.get("account_id") or "")
        device_id = str(raw.get("device_id") or "")
        role = str(raw.get("role") or "")
    else:
        raise ApprovalIdentityError(
            f"approval identity must be a mapping, got {type(raw).__name__}")

    account_id = account_id.strip()
    device_id = device_id.strip()
    role = role.strip().lower()

    if account_id.casefold() in NON_AUTHORITATIVE_ACCOUNT_IDS:
        raise ApprovalIdentityError(
            f"{account_id!r} identifies a seat, not a person; it cannot "
            f"approve")
    if not device_id:
        raise ApprovalIdentityError("approval identity needs a device_id")
    if role not in APPROVER_ROLES:
        raise ApprovalIdentityError(
            f"role {role!r} does not carry approval authority; expected one "
            f"of {sorted(APPROVER_ROLES)}")
    return ApprovalIdentity(account_id=account_id, device_id=device_id,
                            role=role)


def _validate_field_write(name: str, value: Any, provenance: str,
                          evidence: Any) -> None:
    if not name:
        raise LedgerValidationError("a field write needs a name")
    if provenance not in PROVENANCE_KINDS:
        raise LedgerValidationError(
            f"provenance must be one of {PROVENANCE_KINDS}")

    # P3.004: the two directions of the explicit-null rule. A null wearing a
    # real provenance claims somebody said nothing out loud; a real value
    # wearing `unstated` claims we have a value nobody supplied. Both are
    # lies about where the record came from.
    if value is None and provenance != "unstated":
        raise LedgerValidationError(
            f"a null {name!r} must carry provenance 'unstated', not "
            f"{provenance!r}")
    if value is not None and provenance == "unstated":
        raise LedgerValidationError(
            f"{name!r} has a value, so 'unstated' is not its provenance")

    if provenance == "spoken" and not evidence:
        # P2 already established that a claim without a span is unverifiable.
        # A field claiming to be spoken is exactly such a claim.
        raise LedgerValidationError(
            f"{name!r} claims provenance 'spoken' but cites no audio")

    if name in EXPLICIT_NULL_FIELDS and provenance == "inferred":
        raise LedgerValidationError(
            f"{name!r} may not be inferred; if nobody said it, leave the "
            f"explicit null")

    if name == "due_date" and value is not None:
        if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
            raise LedgerValidationError(
                "due_date must be an explicit YYYY-MM-DD date; a relative "
                "phrase has no anchor in the record")


def new_event(kind: str, **payload) -> dict:
    """Build a validated event. The only way to write to the ledger."""
    if kind not in EVENT_KINDS:
        raise LedgerValidationError(f"unknown ledger event kind: {kind!r}")
    decision_id = payload.get("decision_id")
    if not decision_id or not isinstance(decision_id, str):
        raise LedgerValidationError("every ledger event needs a decision_id")

    if kind == "decision_proposed":
        # `item_kind`, not `kind`: `kind` is already this function's positional
        # argument for the EVENT kind, and one name meaning two things is how
        # a caller ends up proposing an event kind called "action".
        item_kind = payload.get("item_kind", "decision")
        if item_kind not in DECISION_KINDS:
            raise LedgerValidationError(
                f"item_kind must be one of {DECISION_KINDS}")
        profile = payload.get("risk_profile", "standard")
        if profile not in RISK_PROFILES:
            raise LedgerValidationError(
                f"risk_profile must be one of {RISK_PROFILES}")

    elif kind == "axis_transitioned":
        axis = payload.get("axis")
        to_state = payload.get("to_state")
        if axis not in AXES:
            raise LedgerValidationError(f"unknown axis: {axis!r}")
        if to_state not in AXIS_STATES[axis]:
            raise LedgerValidationError(
                f"{to_state!r} is not a state of the {axis} axis; expected "
                f"one of {AXIS_STATES[axis]}")

    elif kind == "field_set":
        provenance = payload.get("provenance", "unstated")
        if provenance == "admin_amended":
            # P3.003: the amendment flow is a different door. If `field_set`
            # could write `admin_amended` there would be a path that produces
            # an amendment with no amender and no reason.
            raise LedgerValidationError(
                "use 'field_amended' to amend; 'field_set' may not write "
                "admin_amended")
        _validate_field_write(str(payload.get("name") or ""),
                              payload.get("value"), provenance,
                              payload.get("evidence"))

    elif kind == "field_amended":
        name = str(payload.get("name") or "")
        if "provenance" in payload:
            # P3.003 acceptance, stated as code: an admin edit never
            # masquerades as spoken. The caller does not get to choose.
            raise LedgerValidationError(
                "an amendment's provenance is always 'admin_amended' and "
                "cannot be supplied")
        if not str(payload.get("reason") or "").strip():
            raise LedgerValidationError("an amendment needs a reason")
        payload["amended_by"] = validate_identity(
            payload.get("amended_by")).to_dict()
        # An amendment that CLEARS a field is legitimate -- an admin removing
        # an owner who was assigned in error should put the record back to the
        # explicit null, not to a different wrong name. So a cleared field
        # lands on `unstated` while still carrying who cleared it and why.
        _validate_field_write(
            name, payload.get("value"),
            "admin_amended" if payload.get("value") is not None else "unstated",
            None)

    elif kind == "approval_recorded":
        payload["identity"] = validate_identity(
            payload.get("identity")).to_dict()
        if not payload.get("approval_id"):
            payload["approval_id"] = uuid.uuid4().hex

    elif kind == "approval_revoked":
        if not payload.get("approval_id"):
            raise LedgerValidationError("a revocation needs an approval_id")

    elif kind == "risk_profile_set":
        if payload.get("risk_profile") not in RISK_PROFILES:
            raise LedgerValidationError(
                f"risk_profile must be one of {RISK_PROFILES}")

    return {
        "schema": LEDGER_SCHEMA_VERSION,
        "event_id": uuid.uuid4().hex,
        "kind": kind,
        "at": _now(),
        **payload,
    }


# --------------------------------------------------------------------------
# P3.005 — the approval policy. One function, read by the reducer and by the
# views, so the button's enabled-state and the reducer's answer cannot drift.
# --------------------------------------------------------------------------

def approval_deficit(decision: Decision) -> list[str]:
    """Why this decision may not be committed yet. Empty means it may.

    For a high-risk profile the two approvals must come from distinct accounts
    AND distinct devices. Distinct accounts alone is not four-eyes: on a shared
    shop-floor terminal one person who knows two logins satisfies it without
    anyone else ever seeing the decision. Requiring a second device makes the
    second approval cost physical possession of a second machine.
    """
    required = REQUIRED_APPROVALS.get(decision.risk_profile, 2)
    live = decision.live_approvals
    reasons: list[str] = []
    if len(live) < required:
        reasons.append(f"needs_{required}_approvals_has_{len(live)}")
        return reasons
    if required >= 2:
        if len({a.identity.account_id for a in live}) < required:
            reasons.append("approvals_not_from_distinct_accounts")
        if len({a.identity.device_id for a in live}) < required:
            reasons.append("approvals_not_from_distinct_devices")
    return reasons


def lapsed_authority(decision: Decision) -> list[str]:
    """A decision that IS committed but no longer satisfies the policy.

    Reached by revoking an approval, or by raising the risk profile after the
    fact. Nothing un-commits it automatically -- that would be the ledger
    editing history -- but the state is derived and surfaced so the UI can say
    the commitment no longer has the approvals policy requires.
    """
    if decision.commitment != "committed":
        return []
    return approval_deficit(decision)


# --------------------------------------------------------------------------
# P3.001 — the reducer. Pure: (events) -> state. No I/O, no clock, no globals.
# --------------------------------------------------------------------------

def transition_is_legal(axis: str, from_state: str, to_state: str) -> bool:
    """The legal-transition fixture table, as a predicate."""
    return to_state in LEGAL_TRANSITIONS.get(axis, {}).get(
        from_state, frozenset())


def _explicit_nulls() -> dict[str, FieldValue]:
    """P3.004: owner and due_date exist from birth, as explicit nulls.

    Present-and-null rather than absent, because an absent key is ambiguous
    between "unknown" and "this build did not populate it", and a UI that has
    to disambiguate will eventually pick the wrong one.
    """
    return {name: FieldValue(name=name, value=None, provenance="unstated")
            for name in EXPLICIT_NULL_FIELDS}


def reduce_events(events: Iterable[dict]) -> dict[str, Decision]:
    """Rebuild ledger state from the whole log, in order.

    Deterministic and total: an event for an unknown decision, or one this
    version does not understand, is skipped rather than raised. A rebuild must
    never be the thing that stops somebody reaching the record of what their
    plant agreed to.
    """
    decisions: dict[str, Decision] = {}
    for event in expand_reconciliation_batches(events):
        if not isinstance(event, dict):
            continue
        kind = event.get("kind")
        decision_id = event.get("decision_id")
        if kind not in EVENT_KINDS or not decision_id:
            continue
        at = float(event.get("at") or 0.0)

        if kind == "decision_proposed":
            if decision_id in decisions:
                continue  # replayed create; the first one wins
            item_kind = event.get("item_kind")
            sources = event.get("source_utt_ids")
            decisions[decision_id] = Decision(
                decision_id=decision_id,
                session_id=(str(event["session_id"])
                            if event.get("session_id") else None),
                kind=(item_kind if item_kind in DECISION_KINDS else "decision"),
                text=str(event.get("text") or ""),
                risk_profile=(event.get("risk_profile")
                              if event.get("risk_profile") in RISK_PROFILES
                              else "standard"),
                fields=_explicit_nulls(),
                source_utt_ids=tuple(s for s in sources if isinstance(s, str) and s)
                if isinstance(sources, (list, tuple)) else (),
                created_at=at,
                updated_at=at,
            )
            continue

        decision = decisions.get(decision_id)
        if decision is None:
            continue

        if kind == "axis_transitioned":
            _apply_transition(decision, event, at)
        elif kind == "field_set":
            _apply_field_set(decision, event, at)
        elif kind == "field_amended":
            _apply_field_amendment(decision, event, at)
        elif kind == "approval_recorded":
            _apply_approval(decision, event, at)
        elif kind == "approval_revoked":
            _apply_revocation(decision, event, at)
        elif kind == "risk_profile_set":
            profile = event.get("risk_profile")
            if profile in RISK_PROFILES:
                decision.risk_profile = profile
                decision.updated_at = at
    return decisions


def _refuse(decision: Decision, axis: str, to_state: str, reason: str,
            at: float) -> None:
    decision.refused.append({
        "axis": axis,
        "from_state": decision.axis(axis),
        "to_state": to_state,
        "reason": reason,
        "at": at,
    })


def _apply_transition(decision: Decision, event: dict, at: float) -> None:
    axis = event.get("axis")
    to_state = event.get("to_state")
    if axis not in AXES or to_state not in AXIS_STATES.get(axis, ()):
        return
    from_state = decision.axis(axis)
    if from_state == to_state:
        return  # idempotent redelivery, not a refusal

    if not transition_is_legal(axis, from_state, to_state):
        _refuse(decision, axis, to_state, "illegal_transition", at)
        return

    # The one cross-axis rule. Everything else about the axes is genuinely
    # independent -- an action can be `done` and the decision `superseded`,
    # and neither fact edits the other -- but committing the plant to
    # something no human has confirmed, or that lacks the approvals policy
    # requires, is not an axis question. It is the point of the ledger.
    if axis == "commitment" and to_state == "committed":
        if decision.review != "confirmed":
            _refuse(decision, axis, to_state, "review_not_confirmed", at)
            return
        deficit = approval_deficit(decision)
        if deficit:
            _refuse(decision, axis, to_state, ";".join(deficit), at)
            return

    setattr(decision, axis, to_state)
    decision.updated_at = at


def _span_from(raw: Any) -> EvidenceSpan | None:
    if not isinstance(raw, dict):
        return None
    try:
        start = float(raw["audio_start"])
        end = float(raw["audio_end"])
    except (KeyError, TypeError, ValueError):
        return None
    if end < start:
        return None
    return EvidenceSpan(
        channel=str(raw.get("channel") or "mic"),
        audio_start=start,
        audio_end=end,
        utterance_id=(str(raw["utterance_id"])
                      if raw.get("utterance_id") else None),
        text=str(raw.get("text") or ""),
    )


def _apply_field_set(decision: Decision, event: dict, at: float) -> None:
    name = str(event.get("name") or "")
    provenance = event.get("provenance", "unstated")
    if not name or provenance not in PROVENANCE_KINDS:
        return
    if provenance == "admin_amended":
        return  # only the amendment path writes this
    value = event.get("value")
    if (value is None) != (provenance == "unstated"):
        return  # the explicit-null rule, re-checked on replay
    if provenance == "spoken" and not event.get("evidence"):
        return
    if name in EXPLICIT_NULL_FIELDS and provenance == "inferred":
        return
    decision.fields[name] = FieldValue(
        name=name,
        value=value,
        provenance=provenance,
        evidence=_span_from(event.get("evidence")),
        at=at,
    )
    decision.updated_at = at


def _apply_field_amendment(decision: Decision, event: dict, at: float) -> None:
    name = str(event.get("name") or "")
    if not name:
        return
    try:
        amended_by = validate_identity(event.get("amended_by"))
    except ApprovalIdentityError:
        return
    reason = str(event.get("reason") or "").strip()
    if not reason:
        return
    value = event.get("value")
    if name == "due_date" and value is not None:
        if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
            return
    prior = decision.fields.get(name)
    decision.fields[name] = FieldValue(
        name=name,
        value=value,
        # Not read from the event. There is no code path that produces an
        # amendment labelled anything else.
        provenance="admin_amended" if value is not None else "unstated",
        evidence=None,  # an edit made after the meeting cites no audio
        amended_by=amended_by,
        amendment_reason=reason,
        prior_value=prior.value if prior else None,
        prior_provenance=prior.provenance if prior else None,
        at=at,
    )
    decision.updated_at = at


def _apply_approval(decision: Decision, event: dict, at: float) -> None:
    try:
        identity = validate_identity(event.get("identity"))
    except ApprovalIdentityError:
        # A replayed log containing an identity a newer policy rejects is
        # dropped rather than honored. Fail closed: the decision reads as
        # under-approved, which is recoverable; the reverse is not.
        return
    approval_id = str(event.get("approval_id") or "")
    if not approval_id:
        return
    if any(a.approval_id == approval_id for a in decision.approvals):
        return
    decision.approvals.append(
        Approval(approval_id=approval_id, identity=identity, at=at))
    decision.updated_at = at


def _apply_revocation(decision: Decision, event: dict, at: float) -> None:
    approval_id = str(event.get("approval_id") or "")
    decision.approvals = [
        Approval(approval_id=a.approval_id, identity=a.identity, at=a.at,
                 revoked=True)
        if a.approval_id == approval_id else a
        for a in decision.approvals
    ]
    decision.updated_at = at


# --------------------------------------------------------------------------
# P3.006 — views. Confirmed items only.
# --------------------------------------------------------------------------

def _as_list(decisions: Any) -> list[Decision]:
    if isinstance(decisions, dict):
        return list(decisions.values())
    return list(decisions)


def open_actions(decisions: Any, *,
                 kinds: tuple[str, ...] = DECISION_KINDS) -> list[Decision]:
    """Work that is confirmed, still stands, and is not finished.

    `kinds` defaults to both because a decision with outstanding execution is
    open work too; a caller wanting only tracked action items passes
    `kinds=("action",)`.

    The `review == confirmed` clause is the acceptance criterion. A candidate
    is a machine's guess at what somebody said; putting it on an open-actions
    list is how a guess acquires an owner and a due date.
    """
    return sorted(
        (d for d in _as_list(decisions)
         if d.kind in kinds
         and d.review == "confirmed"
         and d.validity == "valid"
         and d.execution not in ("done", "cancelled")),
        key=lambda d: (d.created_at, d.decision_id),
    )


def carry_forward(decisions: Any, *, current_session_id: str | None,
                  kinds: tuple[str, ...] = DECISION_KINDS) -> list[Decision]:
    """Open items from EARLIER sessions, for this meeting's agenda.

    Same confirmed-only filter as `open_actions`, plus "not from the meeting
    you are currently in" -- carrying this meeting's own items into this
    meeting's agenda is noise, and worse, it makes the agenda look reviewed.
    """
    return [d for d in open_actions(decisions, kinds=kinds)
            if d.session_id is not None and d.session_id != current_session_id]


# --------------------------------------------------------------------------
# P3.007 — metrics, in two buckets that never merge.
# --------------------------------------------------------------------------

def metrics(decisions: Any) -> dict[str, dict[str, int]]:
    """Two separate answers to two separate questions.

    `workload` counts everything the pipeline produced, candidates included:
    it answers "how much review is outstanding". `official` counts only what
    a human confirmed and that still stands: it answers "what has this plant
    actually agreed to", which is the number a safety conversation uses.

    There is deliberately no merged total. A single headline number is exactly
    how an unreviewed candidate ends up quoted as a commitment -- and once the
    two are added together there is no way to take them apart again.
    """
    values = _as_list(decisions)
    workload = {
        "total_captured": len(values),
        "candidates": sum(1 for d in values if d.review == "candidate"),
        "confirmed": sum(1 for d in values if d.review == "confirmed"),
        "rejected": sum(1 for d in values if d.review == "rejected"),
        "amended_fields": sum(
            1 for d in values for f in d.fields.values() if f.amended),
    }
    official_items = [d for d in values
                      if d.review == "confirmed" and d.validity == "valid"]
    official = {
        "confirmed_valid": len(official_items),
        "committed": sum(1 for d in official_items
                         if d.commitment == "committed"),
        "open_actions": len(open_actions(values)),
        "blocked": sum(1 for d in official_items
                       if d.execution == "blocked"),
        # P3.004 made visible: how much confirmed work has nobody attached to
        # it. Reported rather than filled in.
        "unknown_owner": sum(
            1 for d in official_items
            if d.fields.get("owner", FieldValue("owner")).is_explicit_null),
        "lapsed_authority": sum(1 for d in values if lapsed_authority(d)),
    }
    return {"workload": workload, "official": official}


# --------------------------------------------------------------------------
# Projection. Whatever the UI shows, it shows THIS.
# --------------------------------------------------------------------------

def field_display(value: FieldValue | None) -> str:
    """The exact string for a field, including the unknown case (P3.004).

    Generated here rather than in the frontend so there is one place where
    "we do not know" is worded, and no opportunity for a screen to render an
    explicit null as an empty cell that reads like nobody bothered to type it.
    """
    if value is None or value.is_explicit_null:
        if value is not None and value.amended_by is not None:
            # Cleared by an admin. Still unknown, but the record says who put
            # it back to unknown, so it does not read as "never captured".
            return (f"unknown — not stated (cleared by "
                    f"{value.amended_by.account_id}: {value.amendment_reason})")
        return "unknown — not stated"
    if value.provenance == "admin_amended":
        prior = "—" if value.prior_value is None else str(value.prior_value)
        who = value.amended_by.account_id if value.amended_by else "?"
        return (f"{value.value} (amended by {who}: "
                f"{value.amendment_reason}; was {prior})")
    if value.provenance == "spoken" and value.evidence is not None:
        return (f"{value.value} (spoken, {value.evidence.audio_start:.1f}–"
                f"{value.evidence.audio_end:.1f}s)")
    return f"{value.value} ({value.provenance})"


def render_ledger_markdown(decisions: Any) -> str:
    """Markdown projection of the ledger.

    Sanitized through `notes.sanitize_markdown` for the same reason notes are:
    the text originates in a transcript, and a transcript is untrusted input.
    """
    values = sorted(_as_list(decisions),
                    key=lambda d: (d.created_at, d.decision_id))
    if not values:
        return "# Decisions\n\n_No decisions._\n"

    lines = ["# Decisions", ""]
    for decision in values:
        lines.append(f"## {sanitize_markdown(decision.text).strip() or '(empty)'}")
        lines.append("")
        lines.append(
            f"- Review: {decision.review} · Commitment: {decision.commitment} "
            f"· Execution: {decision.execution} · Validity: {decision.validity}"
        )
        lines.append(f"- Owner: {field_display(decision.fields.get('owner'))}")
        lines.append(f"- Due: {field_display(decision.fields.get('due_date'))}")
        if decision.risk_profile != "standard":
            lines.append(f"- Risk profile: {decision.risk_profile}")
        for reason in lapsed_authority(decision):
            lines.append(f"- **Commitment authority lapsed:** {reason}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------
# Durable append-only store.
# --------------------------------------------------------------------------

class DecisionLedgerStore(NoteStore):
    """One append-only JSONL log per session, beside `notes.jsonl`.

    Subclasses `notes.NoteStore` deliberately: fsync-before-return, torn-tail
    tolerance and mid-file corruption reporting are the same requirements
    here, and a second implementation of them would be a second thing that can
    silently stop being right. Only the filename and the reducer differ.

    (One cosmetic consequence: a corrupt-line warning is printed with the
    `[notes]` prefix. It names the full path, so the file it refers to is
    unambiguous.)
    """

    FILENAME = "decisions.jsonl"

    def append(self, event: dict) -> dict:
        """Serialize decision writers across threads and helper processes."""
        from session_recovery import SessionPersistenceError, _journal_file_lock

        try:
            with _journal_file_lock(self.path):
                return super().append(event)
        except SessionPersistenceError as exc:
            raise LedgerStoreError(f"could not lock decision ledger: {exc}") from exc

    def append_if_digest(
        self, event: dict, *, expected_sha256: str, max_bytes: int = 64 * 1024 * 1024
    ) -> dict:
        """Append only if the exact snapshotted ledger still owns the path.

        This is the reconciler's compare-and-append boundary.  All ordinary
        writers use :meth:`append` and therefore the same cross-process lock,
        closing the last state-read -> batch-append window in which a human
        confirmation could otherwise be followed by a stale machine reject.
        """
        from session_recovery import SessionPersistenceError, _journal_file_lock

        try:
            with _journal_file_lock(self.path):
                try:
                    with open(self.path, "rb") as source:
                        raw = source.read(max_bytes + 1)
                except FileNotFoundError:
                    raw = b""
                except OSError as exc:
                    raise LedgerStoreError(
                        f"could not read decision ledger: {exc}"
                    ) from exc
                if len(raw) > max_bytes:
                    raise LedgerStoreError("decision ledger is oversized")
                if hashlib.sha256(raw).hexdigest() != expected_sha256:
                    raise LedgerConcurrentWrite(
                        "decision ledger changed before reconciliation append"
                    )
                return super().append(event)
        except SessionPersistenceError as exc:
            raise LedgerStoreError(f"could not lock decision ledger: {exc}") from exc

    def append_if_authority(
        self,
        event: dict,
        *,
        expected: dict,
        max_bytes: int = 64 * 1024 * 1024,
    ) -> dict:
        """Descriptor-safe compare-and-append for a prepared transaction.

        ``expected`` is the immutable source authority captured before model
        work.  The operation accepts exactly two states while holding the
        ordinary decision-journal lock: the original bytes, or those exact
        bytes followed by this exact reconciliation-batch line.  The latter
        is restart adoption after a crash.  Symlinks, FIFOs, hardlinks,
        ownership drift and any unrelated append all fail closed.
        """
        from session_recovery import SessionPersistenceError, _journal_file_lock

        if not isinstance(event, dict):
            raise LedgerValidationError("decision ledger event is invalid")
        # This also checks the content-addressed batch id and every nested
        # event before any file is opened for mutation.
        expand_reconciliation_batches([event])
        line = (json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n").encode(
            "utf-8"
        )
        if len(line) > MAX_RECONCILIATION_BATCH_BYTES:
            raise LedgerValidationError("reconciliation batch line is oversized")
        if not isinstance(expected, dict) or set(expected) != {
            "present", "identity", "sha256", "size", "snapshot"
        }:
            raise LedgerValidationError("decision ledger authority is malformed")
        present = expected.get("present")
        before_digest = expected.get("sha256")
        before_size = expected.get("size")
        if present is False:
            if (
                expected.get("identity") is not None
                or before_digest is not None
                or before_size != 0
                or expected.get("snapshot") is not None
            ):
                raise LedgerValidationError("absent decision authority is malformed")
            before_digest = hashlib.sha256(b"").hexdigest()
        elif present is True:
            identity = expected.get("identity")
            if (
                not isinstance(identity, dict)
                or not isinstance(before_digest, str)
                or not isinstance(before_size, int)
                or isinstance(before_size, bool)
                or before_size < 0
            ):
                raise LedgerValidationError("decision ledger authority is malformed")
        else:
            raise LedgerValidationError("decision ledger presence is malformed")

        try:
            with _journal_file_lock(self.path):
                directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                directory_flags |= (
                    getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
                )
                directory_descriptor = os.open(self.directory, directory_flags)
                descriptor: int | None = None
                created = False
                try:
                    directory_info = os.fstat(directory_descriptor)
                    if (
                        not stat.S_ISDIR(directory_info.st_mode)
                        or (hasattr(os, "geteuid")
                            and directory_info.st_uid != os.geteuid())
                    ):
                        raise LedgerStoreError("decision ledger directory is unsafe")
                    flags = os.O_RDWR | os.O_APPEND
                    flags |= getattr(os, "O_CLOEXEC", 0)
                    flags |= getattr(os, "O_NOFOLLOW", 0)
                    flags |= getattr(os, "O_NONBLOCK", 0)
                    if present:
                        descriptor = os.open(
                            self.FILENAME, flags, dir_fd=directory_descriptor)
                    else:
                        try:
                            descriptor = os.open(
                                self.FILENAME,
                                flags | os.O_CREAT | os.O_EXCL,
                                0o600,
                                dir_fd=directory_descriptor,
                            )
                            created = True
                        except FileExistsError:
                            descriptor = os.open(
                                self.FILENAME, flags, dir_fd=directory_descriptor)

                    info = os.fstat(descriptor)
                    if (
                        not stat.S_ISREG(info.st_mode)
                        or info.st_nlink != 1
                        or info.st_size > max_bytes
                        or info.st_mode & 0o022
                        or (hasattr(os, "geteuid") and info.st_uid != os.geteuid())
                    ):
                        raise LedgerStoreError("decision ledger is unsafe or oversized")
                    if present:
                        expected_identity = expected["identity"]
                        actual_identity = {
                            "device": int(info.st_dev),
                            "inode": int(info.st_ino),
                            "mode": int(stat.S_IMODE(info.st_mode)),
                            "links": int(info.st_nlink),
                            "uid": int(info.st_uid),
                            "gid": int(info.st_gid),
                            "size": int(info.st_size),
                            "mtime_ns": int(info.st_mtime_ns),
                            "ctime_ns": int(info.st_ctime_ns),
                        }
                        # The identity is allowed to differ only when the
                        # exact intended suffix was already appended.
                        identity_matches = actual_identity == expected_identity
                    else:
                        identity_matches = info.st_size == 0 and created

                    os.lseek(descriptor, 0, os.SEEK_SET)
                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        chunk = os.read(
                            descriptor, min(1024 * 1024, max_bytes + 1 - total)
                        )
                        if not chunk:
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                        if total > max_bytes:
                            raise LedgerStoreError("decision ledger is oversized")
                    raw = b"".join(chunks)
                    current = hashlib.sha256(raw).hexdigest()
                    if identity_matches and current == before_digest:
                        view = memoryview(line)
                        while view:
                            written = os.write(descriptor, view)
                            if written <= 0:
                                raise OSError("short decision ledger append")
                            view = view[written:]
                        os.fsync(descriptor)
                        after_raw = raw + line
                        status = "appended"
                    elif (
                        len(raw) == int(before_size) + len(line)
                        and hashlib.sha256(raw[: int(before_size)]).hexdigest()
                        == before_digest
                        and raw[int(before_size):] == line
                    ):
                        after_raw = raw
                        status = "already_present"
                    else:
                        raise LedgerConcurrentWrite(
                            "decision ledger changed before transaction append"
                        )
                    final_info = os.fstat(descriptor)
                    if (
                        not stat.S_ISREG(final_info.st_mode)
                        or final_info.st_nlink != 1
                        or (final_info.st_dev, final_info.st_ino)
                        != (info.st_dev, info.st_ino)
                    ):
                        raise LedgerStoreError(
                            "decision ledger identity changed during append"
                        )
                    if created:
                        os.fsync(directory_descriptor)
                    return {
                        "status": status,
                        "before_sha256": before_digest,
                        "after_sha256": hashlib.sha256(after_raw).hexdigest(),
                    }
                finally:
                    if descriptor is not None:
                        os.close(descriptor)
                    os.close(directory_descriptor)
        except SessionPersistenceError as exc:
            raise LedgerStoreError(f"could not lock decision ledger: {exc}") from exc

    def read_events(self) -> list[dict]:
        return expand_reconciliation_batches(super().read_events())

    def state(self) -> dict[str, Decision]:
        return reduce_events(super().read_events())
