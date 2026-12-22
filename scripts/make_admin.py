"""Grant or revoke admin rights from the command line (there is deliberately no HTTP route for this).
  python scripts/make_admin.py user@example.com [--revoke]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from sqlalchemy import select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.core.db import get_engine  # noqa: E402
from app.models.tables import AuditEvent, User  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("email")
ap.add_argument("--revoke", action="store_true")
a = ap.parse_args()
with Session(get_engine()) as s, s.begin():
    u = s.scalars(select(User).where(User.email == a.email.lower())).first()
    if u is None:
        sys.exit("no such user")
    u.is_admin = not a.revoke
    s.add(AuditEvent(user_id=u.id, action="admin.revoke" if a.revoke else "admin.grant", detail={"via": "cli"}))
print(("revoked admin from " if a.revoke else "granted admin to ") + u.email)
