"""Heuristic role-family classifier + alias tables. Keyword evidence, not a trained model: accuracy is
measured against synthetic ground truth in scripts/run_memory_eval.py and is NOT claimed beyond that."""
import re

FAMILY_ALIASES = {
    "ai": ["ai", "a.i.", "machine learning", "ml", "llm", "ai engineering", "artificial intelligence"],
    "backend": ["backend", "back-end", "back end", "server-side"],
    "frontend": ["frontend", "front-end", "front end", "ui", "web"],
    "mobile": ["mobile", "android", "ios"],
    "data": ["data science", "data", "analytics"],
    "general": ["general", "general software", "software engineering", "generalist"],
}
MODE_ALIASES = {"remote": ["remote", "work from home", "wfh"], "hybrid": ["hybrid"],
                "onsite": ["on-site", "onsite", "on site", "in-office", "in office"]}
KEYWORDS = {
    "ai": ["llm", "language model", "assistant", "rag", "retrieval", "prompt", "embedding", "nlp", "chatbot",
           "conversational", "machine learning", "pytorch", "fine-tune", "model outputs", "vector", "tool calling",
           "function calling", "answers", "knowledge"],
    "backend": ["api", "postgresql", "sql", "database", "service", "queue", "rest", "server", "stored", "indexed"],
    "frontend": ["react", "interface", "css", "typescript", "browser", "accessible", "component", "pages", "screens"],
    "mobile": ["android", "ios", "kotlin", "swift", "flutter", "app", "handset", "phones", "crash"],
    "data": ["pandas", "dashboard", "analytics", "forecast", "dataset", "statistics", "analyse", "logs", "spreadsheet"],
}
NONTECH = ["customers", "crm", "marketing", "campaign", "sales", "blog", "slide decks", "onboarding calls",
           "competitors", "social"]


def _hits(words: list[str], text: str) -> int:
    return sum(1 for w in words if re.search(rf"(?<![a-z0-9]){re.escape(w)}", text))


def classify_families(title: str, description: str, skills: list[str]) -> list[str]:
    body = f"{description} {' '.join(skills)}".lower()
    if _hits(NONTECH, body) >= 2:
        return ["nontech"]
    scores = {f: 3 * _hits(w, title.lower()) + _hits(w, body) for f, w in KEYWORDS.items()}
    top = max(scores.values())
    if top < 2:
        return ["general"]
    ranked = sorted((f for f, s in scores.items() if s >= 2 and s >= 0.6 * top), key=lambda f: (-scores[f], f))
    return ranked[:2]
