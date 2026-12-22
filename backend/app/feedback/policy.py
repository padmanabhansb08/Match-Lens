"""Feedback policy: what each action MEANS and what it is allowed to change. Pure, deterministic.

Principles
* One rejection is about ONE job (scope "item", or "temporary" with an expiry). It never edits preferences.
* Repeated, consistent rejections may produce a *suggestion* for a soft `avoid` preference. A suggestion is only
  ever applied through the normal confirm endpoint, i.e. permanent changes need clear user intent.
* Reports about data quality (eligibility, explanation, expired, duplicate) are triage items, not preferences.
"""
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.memory.model import JobAttrs, Pref, SetPref, intent_to_dict

WINDOW_DAYS = 30
SUGGEST_AFTER = {"role_family": 3, "location": 2, "skill": 2}     # distinct rejected jobs for the same value
MAX_SUGGESTIONS = 3
GENERIC_FAMILIES = {"general", "nontech"}


@dataclass(frozen=True)
class ActionSpec:
    classification: str
    dismisses: bool           # removes the job from the user's future recommendations
    counts_for_drift: bool    # may contribute to a preference suggestion
    reason: str | None = None  # "location" | "skill" when the action names a reason


SPECS: dict[str, ActionSpec] = {
    "save": ActionSpec("positive_signal", False, False),
    "interested": ActionSpec("positive_signal", False, False),
    "dismiss": ActionSpec("item_rejection", True, True),
    "not_interested": ActionSpec("item_rejection", True, True),
    "already_applied": ActionSpec("item_rejection", True, False),
    "wrong_location": ActionSpec("item_rejection", True, True, "location"),
    "wrong_technology": ActionSpec("item_rejection", True, True, "skill"),
    "wrong_experience_level": ActionSpec("item_rejection", True, False),
    "incorrect_recommendation": ActionSpec("ranking_failure", True, True),
    "incorrect_eligibility": ActionSpec("eligibility_failure", False, False),
    "incorrect_explanation": ActionSpec("explanation_failure", False, False),
    "expired_job": ActionSpec("data_quality", True, False),
    "duplicate_listing": ActionSpec("data_quality", True, False),
    "other": ActionSpec("other", False, False),
}
ACTIONS = tuple(SPECS)


class FeedbackError(ValueError):
    pass


def derive_detail(action: str, attrs: JobAttrs, reason: dict | None) -> dict:
    """Facts about the rejected job captured at write time (stable even if the job later changes)."""
    spec = SPECS[action]
    detail: dict = {"families": [f for f in attrs.families if f not in GENERIC_FAMILIES][:2],
                    "city": attrs.city, "skills": attrs.skills[:10]}
    if spec.reason == "location":
        city = (reason or {}).get("value") or attrs.city
        if not city:
            raise FeedbackError("this job states no location; say which location is wrong")
        detail["reason"] = {"category": "location", "value": city}
    elif spec.reason == "skill":
        skill = ((reason or {}).get("value") or "").lower()
        if not skill:
            raise FeedbackError("wrong_technology needs reason.value (the technology)")
        if skill not in [s.lower() for s in attrs.skills]:
            raise FeedbackError("that technology is not listed in this posting")
        detail["reason"] = {"category": "skill", "value": skill}
    return detail


def expiry(scope: str, days: int | None, now: datetime) -> datetime | None:
    if scope == "temporary":
        return now + timedelta(days=days or 14)
    return None


@dataclass
class Suggestion:
    clause: str
    intent: dict
    reason: str
    evidence_count: int


def suggest(rejections: list[tuple[int, str, dict, datetime]], prefs: list[Pref], now: datetime
            ) -> list[Suggestion]:
    """rejections: (job_id, action, detail, created_at) for ACTIVE (not undone) feedback.
    Suggests a SOFT avoid after repeated consistent rejections; never a hard exclusion."""
    live = [p for p in prefs if p.live(now)]
    cutoff = now - timedelta(days=WINDOW_DAYS)
    seen: dict[tuple[str, str], set[int]] = {}
    for job_id, action, detail, created in rejections:
        if created < cutoff or not SPECS[action].counts_for_drift:
            continue
        for fam in detail.get("families", []):
            seen.setdefault(("role_family", fam), set()).add(job_id)
        r = detail.get("reason")
        if r:
            seen.setdefault((r["category"], r["value"]), set()).add(job_id)
    out: list[Suggestion] = []
    for (cat, val), jobs in sorted(seen.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(jobs) < SUGGEST_AFTER.get(cat, 99):
            continue
        if any(p.category == cat and p.value.lower() == val.lower() and p.kind in ("avoid", "exclude", "prefer")
               for p in live):
            continue                                       # already covered, or it would contradict a stated wish
        out.append(Suggestion(
            clause=f"I'd rather avoid {cat.replace('_', ' ')} {val}",
            intent=intent_to_dict(SetPref("avoid", cat, val)),
            reason=f"You rejected {len(jobs)} different jobs involving {cat.replace('_', ' ')} '{val}' in the last "
                   f"{WINDOW_DAYS} days. Saving this only makes them rank lower and is reversible; nothing changes "
                   "unless you confirm.",
            evidence_count=len(jobs)))
    return out[:MAX_SUGGESTIONS]


def utcnow() -> datetime:
    return datetime.now(UTC)
