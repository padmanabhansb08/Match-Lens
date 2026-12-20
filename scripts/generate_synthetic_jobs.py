"""Deterministic generator for the SYNTHETIC development job set.

Every record is fictional (companies, text, URLs use the reserved .example TLD) and the output
is imported with source kind 'synthetic'. Records with a non-empty `tags` list are deliberately
constructed test cases; `family` is the ground-truth role family used later for derived labels.
Usage: python scripts/generate_synthetic_jobs.py
"""
import json
import random
from pathlib import Path

SEED = 20261220
OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "synthetic_jobs.json"

FAMILIES = {
    "ai": ("AI Engineering Intern", ["Build LLM-powered assistants and retrieval pipelines.",
           "Evaluate model outputs and improve prompts.", "Ship features that real users rely on."],
           ["Python", "LLM", "RAG"], ["PyTorch", "Docker", "Vector database"]),
    "backend": ("Backend Engineering Intern", ["Design and build REST APIs.",
                "Model data in PostgreSQL and tune queries.", "Write tests and improve reliability."],
                ["Python", "SQL", "PostgreSQL"], ["Docker", "Redis", "AWS"]),
    "frontend": ("Frontend Engineering Intern", ["Build accessible interfaces in React.",
                 "Work with designers on component libraries.", "Improve page performance."],
                 ["JavaScript", "React", "TypeScript"], ["Next.js", "Git"]),
    "mobile": ("Mobile Developer Intern", ["Build features for our Android and iOS apps.",
               "Fix bugs and improve app startup time."], ["Kotlin", "Git"], ["Swift", "Flutter"]),
    "data": ("Data Science Intern", ["Analyse product data and build models.",
             "Create dashboards and report findings."], ["Python", "Pandas", "SQL"],
             ["Machine learning", "TensorFlow"]),
    "general": ("Software Engineering Intern", ["Work on a mix of services and tooling.",
                "Review code and learn our engineering practices."], ["Git", "Java"], ["Docker"]),
}
COMPANIES = ["Northwind Labs", "Quillbyte Inc", "Harbor Analytics Pvt Ltd", "Lumen Systems",
             "Cobalt Works", "Fernleaf Technologies", "Orbit Forge", "Pixelmint Ltd",
             "Saltmarsh AI", "Tern Robotics", "Bluepeak Software", "Ironwood Data"]
CITIES = ["Bengaluru, India", "Hyderabad, India", "Pune, India", "Chennai, India",
          "San Francisco, United States", "London, United Kingdom", "Berlin, Germany", "Remote"]
# (sentence, ground truth). Truth is what the text *means*, recorded independently of the extractor.
GRAD = [("Open to students graduating in 2028 or 2029.", [2028, 2029]),
        ("Graduating batches 2027 to 2030 are welcome.", [2027, 2028, 2029, 2030]),
        ("Open to all graduation years.", None), ("", None), ("", None),
        ("Final-year students graduating in 2029 or 2030 preferred.", [2029, 2030])]
REMOTE = [("This is a fully remote role.", "remote"),
          ("This is a hybrid role with three days in the office.", "hybrid"),
          ("This is an on-site role in our office.", "onsite"), ("", None), ("", None)]
STIPEND = ["Stipend of ₹30,000 per month.", "Stipend of ₹45,000 per month.",
           "Stipend of $2,000 per month.", "", ""]


def render(title, company, family, resp, req, pref, extra):
    lines = [f"About the role", f"{company} is hiring a {title}.", *extra, "",
             "Responsibilities:", *resp, "", "Requirements:", *req]
    if pref:
        lines += ["", "Nice to have:", *pref]
    return "\n".join(x for x in lines if x is not None)


def make(rng, i):
    fam = list(FAMILIES)[i % len(FAMILIES)]
    title, resp, req, pref = FAMILIES[fam]
    company = COMPANIES[rng.randrange(len(COMPANIES))]
    loc = rng.choice(CITIES)
    grad_s, grad_t = rng.choice(GRAD)
    rem_s, rem_t = rng.choice(REMOTE)
    stip = rng.choice(STIPEND)
    months = rng.choice([2, 3, 6])
    extra = [x for x in (grad_s, rem_s, stip, f"This is a {months}-month internship.") if x]
    countries = None
    if rng.random() < 0.15:
        extra.append("You must be located in the United States.")
        countries = ["US"]
    min_exp = None
    if rng.random() < 0.2:
        min_exp = float(rng.choice([1, 2]))
        extra.append(f"{int(min_exp)} years of experience is expected.")
    text = render(title, company, fam, resp, req, pref, extra)
    truth = {"grad_years": grad_t, "remote_policy": rem_t, "countries": countries,
             "min_experience": min_exp, "duration_months": months, "active": True,
             "required_skills": [x.lower() for x in req], "duplicate_of": None}
    return {"external_id": f"syn-{i:04d}", "company": company, "title": title, "description": text,
            "location": loc, "source_url": f"https://careers.{company.split()[0].lower()}.example/jobs/{i}",
            "published_at": "2026-11-15T00:00:00+00:00", "expires_at": "2027-06-30T00:00:00+00:00",
            "family": fam, "tags": [], "truth": truth}


def special(base_id):
    def rec(n, **kw):
        d = {"external_id": f"syn-{base_id + n:04d}", "company": "Testcase Corp",
             "location": "Bengaluru, India", "published_at": "2026-11-15T00:00:00+00:00",
             "expires_at": "2027-06-30T00:00:00+00:00",
             "source_url": f"https://careers.testcase.example/jobs/{base_id + n}", "family": "general"}
        d.update(kw)
        d["truth"] = {"grad_years": None, "remote_policy": None, "countries": None,
                      "min_experience": None, "duration_months": None, "active": True,
                      "duplicate_of": None, "required_skills": []}
        return d
    out = []
    out.append(rec(0, title="AI Engineering Intern", family="ai", tags=["grad_year_conflict"],
        description="About the role\nBuild LLM assistants.\nOnly students graduating in 2027 are eligible.\n"
        "This is a fully remote role.\n\nRequirements:\nPython\nLLM\nRAG"))
    out.append(rec(1, title="Backend Engineering Intern", family="ai",
        tags=["semantic_only", "misleading_title"],
        description="About the role\nWe are building conversational assistants for customers.\n"
        "Responsibilities:\nPersist contextual memory across user sessions.\n"
        "Implement function calling so the assistant can invoke internal services.\n"
        "Design the storage layer behind long-running chats.\n\nRequirements:\nPython\nSQL"))
    out.append(rec(2, title="ML Engineering Intern", family="ai", tags=["remote_exceptional"],
        description="About the role\nWork on model training.\nRemote work is possible only as an exception, case by case.\n\n"
        "Requirements:\nPython\nPyTorch"))
    out.append(rec(3, title="Software Intern", tags=["missing_eligibility"],
        description="About the role\nGeneral engineering internship.\n\nRequirements:\nGit"))
    out.append(rec(4, title="Data Science Intern", family="data", tags=["us_only"],
        description="About the role\nAnalyse data.\nYou must be located in the United States.\n"
        "This is a fully remote role.\n\nRequirements:\nPython\nPandas"))
    out.append(rec(5, title="Backend Engineering Intern", family="backend", tags=["contradictory"],
        description="About the role\nThis is a fully remote role.\nAll employees must work on-site five days a week.\n\n"
        "Requirements:\nPython\nSQL"))
    out.append(rec(6, title="Frontend Engineering Intern", family="frontend", tags=["expired"],
        expires_at="2026-06-30T00:00:00+00:00",
        description="About the role\nBuild interfaces.\n\nRequirements:\nReact\nTypeScript"))
    out.append(rec(7, title="Backend Engineering Intern", family="backend", tags=["up_to_pay"],
        description="About the role\nBuild APIs. Earn up to ₹90,000 per month with performance incentives.\n\n"
        "Requirements:\nPython\nFastAPI"))
    out.append(rec(8, title="AI Engineering Intern", family="ai", tags=["ai_react"],
        description="About the role\nBuild React interfaces for an AI writing assistant that calls LLM APIs.\n\n"
        "Requirements:\nReact\nTypeScript\nLLM"))
    base = out[1]  # exact duplicate of the misleading-title job (different id, same text)
    out.append({**base, "external_id": f"syn-{base_id + 9:04d}", "tags": ["exact_duplicate"],
                "source_url": base["source_url"] + "?utm_source=mirror"})
    out.append({**base, "external_id": f"syn-{base_id + 10:04d}", "tags": ["whitespace_duplicate"],
                "source_url": "https://mirror.example/x",
                "description": "  " + base["description"].replace("\n", "\n  ") + "  "})
    # Ground truth = what each deliberately constructed text means (written by hand, not extracted).
    def T(i, **kw):
        out[i]["truth"].update(kw)
    T(0, grad_years=[2027], remote_policy="remote", required_skills=["python", "llm", "rag"])
    T(1, required_skills=["python", "sql"])
    T(2, remote_policy="remote_exceptional", required_skills=["python", "pytorch"])
    T(3, required_skills=["git"])
    T(4, countries=["US"], remote_policy="remote", required_skills=["python", "pandas"])
    T(5, remote_policy="contradictory", required_skills=["python", "sql"])
    T(6, active=False, required_skills=["react", "typescript"])
    T(7, required_skills=["python", "fastapi"])
    T(8, required_skills=["react", "typescript", "llm"])
    out[9]["truth"] = {**out[1]["truth"], "duplicate_of": out[1]["external_id"]}
    out[10]["truth"] = {**out[1]["truth"], "duplicate_of": out[1]["external_id"]}
    return out


def main():
    rng = random.Random(SEED)
    jobs = [make(rng, i) for i in range(110)] + special(900)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"synthetic": True, "seed": SEED, "jobs": jobs}, indent=1,
                              ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(jobs)} synthetic jobs to {OUT}")


if __name__ == "__main__":
    main()
