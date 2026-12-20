"""Deterministic template explanations. No LLM, no randomness. Every sentence in a claim's `text` is
fixed wording filled with values taken from the profile / job record; job text only ever appears as a
verbatim, offset-addressed excerpt in `job_evidence`."""
from app.eligibility.engine import EligibilityDecision, Status
from app.explanations.schemas import (
    CandidateEvidence,
    Claim,
    Explanation,
    JobDoc,
    JobEvidence,
    ProfileFacts,
    ScoreInfo,
    Section,
)

RULE_FIELD = {"graduation_year": "allowed_graduation_years", "country": "eligible_countries",
              "remote_policy": "remote_policy", "min_experience": "min_experience_years",
              "degree": "required_degrees", "duration": "duration_months"}
RULE_CAND = {"graduation_year": ("graduation_year", lambda p: p.graduation_year),
             "country": ("country", lambda p: p.country),
             "remote_policy": ("remote_only", lambda p: p.remote_only),
             "min_experience": ("experience_years", lambda p: p.experience_years)}
RULE_LABEL = {"graduation_year": "graduation year", "country": "country / work authorisation",
              "remote_policy": "remote-work requirement", "min_experience": "experience",
              "degree": "degree", "duration": "internship duration"}
ORDER: list[Section] = ["why_matches", "strengths", "requirements", "missing", "uncertain", "conflicts"]
STRONG = 0.5


def locate(job: JobDoc, excerpt: str) -> tuple[int, int] | None:
    i = job.text.find(excerpt) if excerpt else -1
    return (i, i + len(excerpt)) if i >= 0 else None


def job_ev(job: JobDoc, excerpt: str | None, field: str | None = None, level: str = "info",
           conf: float | None = None) -> JobEvidence | None:
    if not excerpt:
        return None
    loc = locate(job, excerpt)
    if loc is None:
        return None
    return JobEvidence(source_doc_id=job.doc_id, excerpt=excerpt, start=loc[0], end=loc[1], field=field,
                       level=level, extraction_confidence=conf)  # type: ignore[arg-type]


def structured_ev(job: JobDoc, field: str) -> JobEvidence | None:
    v = job.fields.get(field)
    if v in (None, "", []):
        return None
    return JobEvidence(source_doc_id=job.doc_id, excerpt=str(v), start=-1, end=-1, field=field)


class _Builder:
    def __init__(self) -> None:
        self.claims: list[Claim] = []
        self.n: dict[str, int] = {}

    def add(self, section: Section, text: str, ce: CandidateEvidence | None = None,
            je: JobEvidence | None = None, absent: str | None = None, unknown: bool = False) -> None:
        self.n[section] = self.n.get(section, 0) + 1
        self.claims.append(Claim(id=f"{section}-{self.n[section]}", section=section, text=text,
                                 candidate_evidence=ce, job_evidence=je, absent_field=absent,
                                 status="UNKNOWN" if unknown else "SUPPORTED"))


def explain_template(job: JobDoc, p: ProfileFacts, score: ScoreInfo, elig: EligibilityDecision,
                     job_id: str) -> Explanation:
    b = _Builder()
    have = {s.lower() for s in p.skills}
    skills = sorted(job.skills, key=lambda s: (not s.required, s.name))

    # strengths / missing skills (mandatory vs preferred kept distinct)
    for s in skills:
        lvl = "mandatory" if s.required else "preferred"
        ev = job_ev(job, s.evidence_line, "skills", lvl)
        if ev is None:
            continue
        if s.name.lower() in have:
            b.add("strengths", f"You list {s.name}, which the posting names as {lvl}.",
                  CandidateEvidence(field="skills", value=[s.name]), ev)
        else:
            b.add("missing", f"The posting names {s.name} as {lvl}; it is not on your profile.",
                  CandidateEvidence(field="skills", value=[s.name]), ev)

    # eligibility rules -> requirements (met) / uncertain (needs verification)
    for r in elig.results:
        label = RULE_LABEL.get(r.rule, r.rule)
        fieldname = RULE_FIELD.get(r.rule)
        ce = None
        if r.rule in RULE_CAND:
            cf, getter = RULE_CAND[r.rule]
            ce = CandidateEvidence(field=cf, value=getter(p))
        conf = r.confidence
        segments = [x.strip() for x in (r.evidence or "").split("||")] if r.evidence else []
        evs = [e for e in (job_ev(job, seg, fieldname, "mandatory", conf) for seg in segments) if e]
        if r.decision == Status.ELIGIBLE and evs:
            b.add("requirements", f"Your {label} meets the posting's stated requirement.", ce, evs[0])
        elif r.decision == Status.NEEDS_VERIFICATION:
            if evs:
                for e in evs:
                    b.add("uncertain", f"Needs verification ({label}): {r.reason}", ce, e)
            elif fieldname:
                b.add("uncertain", f"Needs verification ({label}): the posting does not state it clearly.",
                      absent=fieldname, unknown=True)

    # soft alignment: why it matches
    f = score.features
    if (f.get("interest") or 0) >= STRONG and p.interest_text:
        b.add("why_matches", "Your stated goals are similar in wording and meaning to this posting "
              f"(similarity-based feature {f['interest']:.2f}).",
              CandidateEvidence(field="interest_text", value=p.interest_text),
              job_ev(job, job.title, "title"))
    if (f.get("project") or 0) >= STRONG and p.projects_text:
        b.add("why_matches", "Your project experience is similar in wording and meaning to this posting "
              f"(similarity-based feature {f['project']:.2f}).",
              CandidateEvidence(field="projects_text", value=p.projects_text),
              job_ev(job, job.title, "title"))
    policy = job.fields.get("remote_policy")
    pol_ev = job_ev(job, (job.field_evidence.get("remote_policy") or {}).get("evidence"), "remote_policy")
    if f.get("work_preference") == 1.0 and p.work_style and policy and pol_ev and p.work_style != "any":
        b.add("why_matches", f"The role is {policy.replace('_', ' ')}, which fits your preferred work style "
              f"({p.work_style}).", CandidateEvidence(field="work_style", value=p.work_style), pol_ev)
    if f.get("location") == 1.0 and job.fields.get("location") and p.preferred_locations:
        b.add("why_matches", f"The location ({job.fields['location']}) is one you prefer.",
              CandidateEvidence(field="preferred_locations", value=p.preferred_locations),
              structured_ev(job, "location"))

    # soft conflicts (not eligibility)
    if f.get("work_preference") is not None and f["work_preference"] < STRONG and policy and pol_ev:
        b.add("conflicts", f"The role is {policy.replace('_', ' ')}, which is a weak fit for your preferred "
              f"work style ({p.work_style}).", CandidateEvidence(field="work_style", value=p.work_style), pol_ev)
    if f.get("location") == 0.0 and job.fields.get("location") and p.preferred_locations:
        b.add("conflicts", f"The location ({job.fields['location']}) is not among your preferred locations.",
              CandidateEvidence(field="preferred_locations", value=p.preferred_locations),
              structured_ev(job, "location"))

    # explicit unknowns
    for fld, msg in (("allowed_graduation_years", "The posting does not state graduation-year requirements."),
                     ("remote_policy", "The posting does not state its remote-work policy.")):
        if job.fields.get(fld) in (None, [], "") and not any(c.absent_field == fld for c in b.claims):
            b.add("uncertain", msg + " Check before applying.", absent=fld, unknown=True)
    if not job.skills:
        b.add("uncertain", "The posting lists no required or preferred skills, so skill fit is unknown.",
              absent="skills", unknown=True)

    claims = sorted(b.claims, key=lambda c: ORDER.index(c.section))
    return Explanation(job_id=job_id, method="template", claims=claims)
