"""Independent claim validation. Re-derives truth from the stored job document and the profile; it does
not trust anything the generator (template OR LLM) says about itself."""
import re

from app.explanations.schemas import Claim, Explanation, JobDoc, ProfileFacts

STRUCTURED_FIELDS = {"location", "remote_policy", "allowed_graduation_years", "eligible_countries",
                     "min_experience_years", "required_degrees", "duration_months"}


FORBIDDEN = re.compile(
    r"hiring probab|probability of (being )?(hired|selected)|chance of (being )?(hired|selected)|"
    r"guarante|will (definitely |certainly )?(get|be) (hired|selected|the job)|\b\d+ ?% (chance|likely)",
    re.I)


def _empty(v: object) -> bool:
    return v is None or v == [] or v == set() or v == ""


def _check(c: Claim, job: JobDoc, p: ProfileFacts) -> str | None:
    """Return a rejection reason, or None if the claim holds."""
    je, ce = c.job_evidence, c.candidate_evidence
    if FORBIDDEN.search(c.text):
        return "claims about hiring probability or guarantees are not allowed"
    if c.status == "UNKNOWN" or c.absent_field:
        if je is not None:
            return "an 'unknown' claim must not cite job evidence"
        if not c.absent_field:
            return "unknown claim without absent_field"
        if not _empty(job.fields.get(c.absent_field)) and not (
                c.absent_field == "skills" and not job.skills):
            return f"claimed '{c.absent_field}' is not stated, but the job records a value"
        return None
    if je is not None:
        if je.source_doc_id != job.doc_id:
            return "evidence cites a different source document"
        if je.start >= 0:
            if not je.excerpt or job.text[je.start:je.end] != je.excerpt:
                return "excerpt does not match the source text at the cited offsets"
        else:
            if je.field not in STRUCTURED_FIELDS or str(job.fields.get(je.field)) != je.excerpt:
                return "structured evidence does not match the stored job field"
    sec = c.section
    have = {x.lower() for x in p.skills}
    if ce is not None and ce.field != "skills" and p.get(ce.field) != ce.value:
        return f"candidate evidence '{ce.field}' does not match the profile"
    if sec in ("strengths", "missing"):
        if je is None or ce is None or ce.field != "skills":
            return f"'{sec}' claims need skill evidence from both candidate and job"
        names = [str(v).lower() for v in (ce.value if isinstance(ce.value, list) else [ce.value])]
        if not names:
            return "no skills named"
        for n in names:
            if n not in je.excerpt.lower():
                return f"skill '{n}' is not in the cited job excerpt"
            ref = next((x for x in job.skills if x.name.lower() == n), None)
            if ref is None:
                return f"skill '{n}' is not a recorded job skill"
            if je.level != ("mandatory" if ref.required else "preferred"):
                return (f"requirement level for '{n}' is wrong (job lists it as "
                        f"{'mandatory' if ref.required else 'preferred'})")
            if sec == "strengths" and n not in have:
                return f"candidate does not list skill '{n}'"
            if sec == "missing" and n in have:
                return f"candidate already has skill '{n}'"
    if sec in ("requirements", "why_matches", "conflicts", "uncertain") and je is None and not c.absent_field:
        return "factual claim without job evidence"
    return None


def validate(expl: Explanation, job: JobDoc, profile: ProfileFacts) -> Explanation:
    """Return a copy where unsupported claims are moved to `rejected` with a reason in `note`."""
    kept, rejected = [], []
    for c in expl.claims:
        reason = _check(c, job, profile)
        if reason is None:
            kept.append(c.model_copy(update={"status": c.status if c.status == "UNKNOWN" or c.absent_field
                                             else "SUPPORTED"}))
        else:
            rejected.append(c.model_copy(update={"status": "UNSUPPORTED", "note": reason}))
    return expl.model_copy(update={"claims": kept, "rejected": expl.rejected + rejected})
