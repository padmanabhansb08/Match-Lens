"""v2 SYNTHETIC job set: deliberately less templated than v1.

Differences from v1 (see BENCHMARKS.md): each job is assembled from larger pools; half the jobs describe
their work in *paraphrase* style that avoids the obvious keywords (vocabulary gap); ~40% use generic titles
that do not reveal the family; ~8% carry a misleading title from another family; ~10% are hybrid roles;
~12% are non-technical distractors that use AI buzzwords. Ground truth (`families`, `truth`) is recorded
at generation time. Author of text AND labels is the same (an AI assistant) - this reduces, but does
not remove, circularity. All content is fictional; URLs use the reserved .example TLD.
"""
import json
import random
from pathlib import Path

SEED = 20261221
OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "synthetic_jobs_v2.json"

PLAIN = {
 "ai": ["Build assistants powered by large language models.", "Develop retrieval pipelines that ground answers in documents.",
        "Evaluate model outputs and tune prompts.", "Prototype LLM features and measure how well they work.",
        "Experiment with embeddings and vector search for question answering.", "Fine-tune and benchmark small language models."],
 "backend": ["Design REST APIs and the services behind them.", "Model data in PostgreSQL and tune slow queries.",
             "Write automated tests and improve reliability.", "Build background workers and job queues.",
             "Add caching and monitoring to production services.", "Containerise services with Docker."],
 "frontend": ["Build accessible interfaces with React.", "Work with designers on a component library.",
              "Improve page performance and loading speed.", "Write TypeScript for our web application.",
              "Add unit tests for interface components.", "Implement responsive layouts."],
 "mobile": ["Build features for our Android and iOS apps.", "Fix bugs and cut app startup time.",
            "Write Kotlin code for new screens.", "Prototype cross-platform screens in Flutter.",
            "Add analytics and crash reporting to the apps."],
 "data": ["Analyse product data and build predictive models.", "Create dashboards and report findings.",
          "Write SQL and pandas code to prepare datasets.", "Run experiments and measure their impact.",
          "Train classical machine learning models for forecasting."],
 "general": ["Work on a mix of services and tooling.", "Review code and learn engineering practices.",
             "Fix bugs across different parts of the codebase.", "Write documentation and small utilities.",
             "Join the on-call rotation as an observer."],
 "nontech": ["Demo our AI platform to prospective customers and gather their requirements.",
             "Write blog posts about language models and generative AI trends.",
             "Coordinate onboarding calls and keep the CRM tidy.", "Research competitors and summarise positioning for the sales team.",
             "Plan social campaigns about our AI products and track engagement.", "Prepare slide decks for customer workshops on AI adoption."],
}
PARA = {
 "ai": ["Help us make conversational software that remembers what a user said earlier in the chat.",
        "Wire a chat feature to internal services so it can look things up and act for a customer.",
        "Design how generated answers are checked against company knowledge before customers see them.",
        "Study where automated answers go wrong and write tests that catch it.",
        "Turn raw text into a searchable form so the right passage surfaces for a question.",
        "Decide what a helper bot should store between sessions and for how long."],
 "backend": ["Keep the systems that sit behind our apps fast and dependable.",
             "Decide how records are stored, indexed and fetched as usage grows.",
             "Investigate why a request took too long and fix the cause.",
             "Own a small internal service from first commit to on-call handover.",
             "Make sure a failed payment or retry never leaves data half-written.", "Shrink the time between a customer click and the answer from our servers."],
 "frontend": ["Turn design mockups into screens people can operate with a keyboard or screen reader.",
              "Make pages feel quick on slow phones and weak networks.",
              "Maintain the shared visual building blocks used across our product.",
              "Polish what customers actually see and click in the browser.",
              "Catch visual regressions before they reach customers."],
 "mobile": ["Ship improvements to the app that customers carry in their pocket.",
            "Reduce crashes reported from handsets in the field.",
            "Adapt screens to many device sizes and operating-system versions.",
            "Make the experience smooth when the connection drops on a train."],
 "data": ["Dig through usage logs to find out why customers leave and what keeps them.",
          "Forecast demand and explain the numbers to non-technical teammates.",
          "Clean messy spreadsheets and exports into trustworthy tables.",
          "Test whether a product change really moved the numbers."],
 "general": ["Rotate across teams, fixing issues wherever the need is greatest.",
             "Pair with senior engineers on whatever the sprint demands.",
             "Improve internal tools that colleagues use daily.", "Pick up small tasks that unblock other teams."],
}
SKILL_LINES = {  # (line, canonical skill the extractor should find)
 "ai": [("Python", "python"), ("Familiarity with LLMs", "llm"), ("Understanding of RAG", "rag"), ("PyTorch", "pytorch")],
 "backend": [("Python", "python"), ("SQL", "sql"), ("PostgreSQL basics", "postgresql"), ("FastAPI or Django", "fastapi")],
 "frontend": [("JavaScript", "javascript"), ("React", "react"), ("TypeScript", "typescript")],
 "mobile": [("Kotlin", "kotlin"), ("Git", "git")],
 "data": [("Python", "python"), ("Pandas", "pandas"), ("SQL", "sql")],
 "general": [("Git", "git"), ("Java", "java")],
 "nontech": [],
}
GENERIC = ["Software Engineering Intern", "Technology Intern", "Associate Engineer (Intern)", "Product Engineering Intern",
           "Summer Engineering Intern", "Platform Intern", "Engineering Trainee"]
TITLES = {"ai": ["AI Engineering Intern", "Machine Learning Intern", "Applied AI Intern"],
          "backend": ["Backend Engineering Intern", "Backend Developer Intern", "Services Intern"],
          "frontend": ["Frontend Engineering Intern", "Web Developer Intern", "UI Engineering Intern"],
          "mobile": ["Mobile Developer Intern", "Android Intern", "iOS Engineering Intern"],
          "data": ["Data Science Intern", "Data Analyst Intern", "Analytics Intern"],
          "general": ["Software Engineering Intern"],
          "nontech": ["AI Solutions Intern", "Growth Marketing Intern", "Business Development Intern", "Customer Success Intern"]}
TEAMS = {"ai": "applied research group", "backend": "platform team", "frontend": "web experience team",
         "mobile": "mobile squad", "data": "analytics group", "general": "engineering organisation",
         "nontech": "go-to-market team"}
INTRO = ["{c} is looking for an intern to join our {t}.", "Join the {t} at {c} for a hands-on internship.",
         "The {t} at {c} has an opening for a motivated student.", "{c} is growing and the {t} needs an extra pair of hands."]
FLUFF = ["We are a friendly team that values learning in the open.", "Expect regular mentoring and code or work reviews.",
         "Our office has free lunch and a learning budget.", "We ship small changes often and learn from each one.",
         "You will present your work to the wider company at the end."]
PREF_HDR = ["Nice to have:", "Bonus points:", "A plus:"]
REQ_HDR = ["Requirements:", "Qualifications:", "What you'll need:"]
COMPANIES = ["Northwind Labs", "Quillbyte", "Harbor Analytics", "Lumen Systems", "Cobalt Works", "Fernleaf Technologies",
             "Orbit Forge", "Pixelmint", "Saltmarsh", "Tern Robotics", "Bluepeak Software", "Ironwood Data", "Marlow & Finch",
             "Kestrel Cloud", "Dovetail Apps", "Amberline", "Redwood Signal", "Tidewater Digital", "Copperleaf", "Vantage Row"]
CITIES = ["Bengaluru, India", "Hyderabad, India", "Pune, India", "Chennai, India", "Mumbai, India", "San Francisco, United States",
          "New York, United States", "London, United Kingdom", "Berlin, Germany", "Toronto, Canada", "Remote"]
GRAD = [("Open to students graduating in 2028 or 2029.", [2028, 2029]), ("Graduating batches 2027 to 2030 are welcome.", [2027, 2028, 2029, 2030]),
        ("Our internship is for the class of 2029 only.", [2029]), ("Open to all graduation years.", None), ("", None), ("", None), ("", None),
        ("Final-year students graduating in 2029 or 2030 are preferred.", [2029, 2030]), ("We accept students graduating in 2026 or 2027.", [2026, 2027])]
REMOTE = [("This is a fully remote role.", "remote"), ("This is a hybrid role with three days in the office.", "hybrid"),
          ("This is an on-site role in our office.", "onsite"), ("", None), ("", None), ("We are remote-first.", "remote")]
STIPEND = ["Stipend of ₹30,000 per month.", "Stipend of ₹45,000 per month.", "Stipend of $2,000 per month.", "", "", ""]


def pick_text(rng, fam, second=None, style=None):
    style = style or rng.choice(["plain", "para"])
    pool = (PLAIN if style == "plain" or fam == "nontech" else PARA)
    first = rng.sample(pool[fam], min(3, len(pool[fam])))
    if second:
        first = first[:2] + rng.sample(pool[second], min(2, len(pool[second])))
    return first, style


def make(rng, i):
    fam = rng.choices(["ai", "backend", "frontend", "mobile", "data", "general", "nontech"], [18, 18, 14, 10, 14, 10, 16])[0]
    second = None
    if fam in ("ai", "backend", "data", "frontend") and rng.random() < 0.12:
        second = rng.choice([f for f in ("ai", "backend", "data", "frontend") if f != fam])
    tags = []
    if fam == "nontech":
        title = rng.choice(TITLES["nontech"])
    elif rng.random() < 0.08:  # misleading: title from a different technical family
        wrong = rng.choice([f for f in TITLES if f not in (fam, "nontech", "general")])
        title, tags = rng.choice(TITLES[wrong]), ["misleading_title"]
    elif rng.random() < 0.45:
        title = rng.choice(GENERIC)
        tags = ["generic_title"]
    else:
        title = rng.choice(TITLES[fam])
    company = rng.choice(COMPANIES)
    resp, style = pick_text(rng, fam, second)
    tags.append(f"style_{style}")
    grad_s, grad_t = rng.choice(GRAD)
    rem_s, rem_t = rng.choice(REMOTE)
    months = rng.choice([2, 3, 6])
    extra = [x for x in (grad_s, rem_s, rng.choice(STIPEND), f"This is a {months}-month internship.") if x]
    countries = None
    if rng.random() < 0.12:
        extra.append("You must be located in the United States.")
        countries = ["US"]
    min_exp = None
    if rng.random() < 0.15:
        min_exp = float(rng.choice([1, 2]))
        extra.append(f"{int(min_exp)} years of experience is expected.")
    lines = ["About the role", rng.choice(INTRO).format(c=company, t=TEAMS[fam]), *extra,
             *rng.sample(FLUFF, 2), "", "Responsibilities:", *resp]
    req_sk = []
    if SKILL_LINES[fam] and rng.random() < 0.7:
        req_sk = rng.sample(SKILL_LINES[fam], min(rng.choice([1, 2, 3]), len(SKILL_LINES[fam])))
        lines += ["", rng.choice(REQ_HDR), *[l for l, _ in req_sk]]
    else:
        lines += ["", rng.choice(REQ_HDR), "Curiosity, good communication and a willingness to learn."]
    pref = [x for x in SKILL_LINES[fam] if x not in req_sk]
    if pref and rng.random() < 0.4:
        p = rng.sample(pref, 1)
        lines += ["", rng.choice(PREF_HDR), p[0][0]]
    truth = {"grad_years": grad_t, "remote_policy": rem_t, "countries": countries, "min_experience": min_exp,
             "duration_months": months, "active": True, "required_skills": [c for _, c in req_sk], "duplicate_of": None}
    return {"external_id": f"v2-{i:04d}", "company": company, "title": title, "description": "\n".join(lines),
            "location": rng.choice(CITIES), "source_url": f"https://careers.{company.split()[0].lower().strip('&')}.example/v2/{i}",
            "published_at": "2026-11-20T00:00:00+00:00", "expires_at": "2027-06-30T00:00:00+00:00",
            "family": fam, "families": [fam] + ([second] if second else []), "tags": tags, "truth": truth}


def special(base_id, gen):
    def rec(n, fam, title, desc, tags, truth, **kw):
        t = {"grad_years": None, "remote_policy": None, "countries": None, "min_experience": None, "duration_months": None,
             "active": True, "required_skills": [], "duplicate_of": None}
        t.update(truth)
        d = {"external_id": f"v2-{base_id + n}", "company": "Testcase Works", "title": title, "description": desc,
             "location": "Bengaluru, India", "source_url": f"https://careers.testcase.example/v2/{base_id + n}",
             "published_at": "2026-11-20T00:00:00+00:00", "expires_at": "2027-06-30T00:00:00+00:00",
             "family": fam, "families": [fam], "tags": tags, "truth": t}
        d.update(kw)
        return d
    out = [
     rec(0, "ai", "AI Engineering Intern", "About the role\nBuild assistants powered by large language models.\nOnly students graduating in 2027 are eligible.\nThis is a fully remote role.\n\nRequirements:\nPython\nFamiliarity with LLMs",
         ["grad_year_conflict"], {"grad_years": [2027], "remote_policy": "remote", "required_skills": ["python", "llm"]}),
     rec(1, "ai", "Backend Engineering Intern", "About the role\nWe are building conversational helpers for customers.\nResponsibilities:\nKeep long conversations coherent by persisting what was said earlier.\nLet the helper call internal tools to fetch order status.\nDecide how stored context is searched when a chat resumes.\n\nRequirements:\nPython\nSQL",
         ["semantic_only", "misleading_title"], {"required_skills": ["python", "sql"]}),
     rec(2, "ai", "Machine Learning Intern", "About the role\nTrain and benchmark models.\nRemote work is possible only as an exception, case by case.\n\nRequirements:\nPython\nPyTorch",
         ["remote_exceptional"], {"remote_policy": "remote_exceptional", "required_skills": ["python", "pytorch"]}),
     rec(3, "general", "Software Intern", "About the role\nGeneral engineering internship.\n\nRequirements:\nGit", ["missing_eligibility"], {"required_skills": ["git"]}),
     rec(4, "backend", "Backend Engineering Intern", "About the role\nThis is a fully remote role.\nAll employees must work on-site five days a week.\n\nRequirements:\nPython\nSQL",
         ["contradictory"], {"remote_policy": "contradictory", "required_skills": ["python", "sql"]}),
     rec(5, "frontend", "Frontend Engineering Intern", "About the role\nBuild interfaces.\n\nRequirements:\nReact\nTypeScript", ["expired"],
         {"active": False, "required_skills": ["react", "typescript"]}, expires_at="2026-06-30T00:00:00+00:00"),
     rec(6, "backend", "Backend Engineering Intern", "About the role\nBuild APIs. Earn up to ₹90,000 per month with performance incentives.\n\nRequirements:\nPython\nFastAPI",
         ["up_to_pay"], {"required_skills": ["python", "fastapi"]}),
     rec(7, "ai", "Frontend Engineering Intern", "About the role\nBuild React interfaces for an AI writing assistant that calls LLM APIs.\n\nRequirements:\nReact\nTypeScript\nFamiliarity with LLMs",
         ["ai_react"], {"required_skills": ["react", "typescript", "llm"]}, families=["ai", "frontend"]),
    ]
    for n, src_i in ((8, 5), (9, 40)):  # exact copies of generated jobs under new ids
        base = gen[src_i]
        out.append({**base, "external_id": f"v2-{base_id + n}", "tags": ["exact_duplicate"],
                    "source_url": base["source_url"] + "?utm_source=mirror",
                    "truth": {**base["truth"], "duplicate_of": base["external_id"]}})
    base = gen[7]
    out.append({**base, "external_id": f"v2-{base_id + 10}", "tags": ["whitespace_duplicate"], "source_url": "https://mirror.example/y",
                "description": "  " + base["description"].replace("\n", "\n  ") + "  ",
                "truth": {**base["truth"], "duplicate_of": base["external_id"]}})
    return out


def main():
    rng = random.Random(SEED)
    gen = [make(rng, i) for i in range(150)]
    jobs = gen + special(900, gen)
    OUT.write_text(json.dumps({"synthetic": True, "seed": SEED, "version": "v2", "jobs": jobs}, indent=1, ensure_ascii=False), encoding="utf-8")
    from collections import Counter
    print(f"wrote {len(jobs)} jobs;", dict(Counter(j['family'] for j in jobs)),
          "generic titles:", sum('generic_title' in j['tags'] for j in jobs),
          "para-style:", sum('style_para' in j['tags'] for j in jobs),
          "misleading:", sum('misleading_title' in j['tags'] for j in jobs))


if __name__ == "__main__":
    main()
