import threading
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.memory.store import ConfirmationRequired, MemoryStore, StaleHead
from app.models.tables import Preference, User

URL = "postgresql+psycopg2://matchlens:matchlens@localhost:5432/matchlens_test"
try:
    engine = create_engine(URL, pool_size=8)
    with engine.connect() as c:
        ok = c.execute(text("select 1 from information_schema.columns where table_name='preferences' "
                            "and column_name='conditions'")).scalar() is not None
except Exception:  # noqa: BLE001
    ok = False
pytestmark = pytest.mark.skipif(not ok, reason="test DB missing/not migrated")
NOW = datetime(2026, 12, 20, tzinfo=UTC)


@pytest.fixture
def user():
    """A committed user (needed by the concurrency tests); deleted afterwards (FKs cascade)."""
    with Session(engine) as s, s.begin():
        u = User(email=f"{uuid.uuid4().hex}@test.invalid", password_hash="x", is_demo=True)
        s.add(u)
        s.flush()
        uid = u.id
    yield uid
    with Session(engine) as s, s.begin():
        s.query(User).filter(User.id == uid).delete()


def store_session():
    s = Session(engine)
    return s, MemoryStore(s)


def test_persist_history_and_reload(user):
    s, st = store_session()
    with s.begin():
        r = st.apply_statement(user, "I only want remote internships.", NOW)
        assert r.change_set_id and r.applied
    s2, st2 = store_session()
    with s2.begin():
        prefs = st2.active(user, NOW)
        assert [(p.kind, p.category, p.value) for p in prefs] == [("require", "work_mode", "remote")]
        hist = st2.history(user)
        assert len(hist) == 1 and hist[0].before is None and hist[0].op == "add"
        assert hist[0].change_reason and hist[0].change_set_id == r.change_set_id


def test_update_preserves_unrelated_preferences(user):
    s, st = store_session()
    with s.begin():
        st.apply_statement(user, "I only want remote internships.", NOW)
        st.apply_statement(user, "I want AI roles.", NOW)
        st.apply_statement(user, "Actually, Bengaluru is fine for AI roles.", NOW)
    with s.begin():
        keys = sorted((p.kind, p.category) for p in st.active(user, NOW))
        assert keys == [("exception", "work_mode"), ("prefer", "role_family"), ("require", "work_mode")]
        st.apply_statement(user, "Forget the Bengaluru exception.", NOW)
        keys = sorted((p.kind, p.category) for p in st.active(user, NOW))
        assert keys == [("prefer", "role_family"), ("require", "work_mode")]


def test_undo_reverses_exactly_the_last_change_set_and_is_recorded(user):
    s, st = store_session()
    with s.begin():
        st.apply_statement(user, "I only want remote internships.", NOW)
        st.apply_statement(user, "Bengaluru is fine for AI roles.", NOW)
        st.apply_statement(user, "Actually, I only want hybrid roles.", NOW)      # replaces + cascades
        assert [(p.kind, p.value) for p in st.active(user, NOW)] == [("require", "hybrid")]
        cs = st.undo_last(user)
        assert cs
        got = sorted((p.kind, p.value) for p in st.active(user, NOW))
        assert got == [("exception", "remote"), ("require", "remote")]          # old rule + exception back
        st.undo_last(user)                                                      # undo the exception add
        assert [(p.kind, p.value) for p in st.active(user, NOW)] == [("require", "remote")]
        st.undo_last(user)
        assert st.active(user, NOW) == [] and st.undo_last(user) is None        # nothing left to undo
        ops = [v.op for v in st.history(user)]
        assert ops.count("undo") >= 4 and "add" in ops                          # undo itself is auditable


def test_conflict_changes_nothing_in_db(user):
    s, st = store_session()
    with s.begin():
        st.apply_statement(user, "I only want remote internships.", NOW)
        h = st.head(user)
        r = st.apply_statement(user, "I only want hybrid roles.", NOW)
        assert r.conflicts and r.change_set_id is None and st.head(user) == h


def test_user_isolation(user):
    other = None
    with Session(engine) as s, s.begin():
        u = User(email=f"{uuid.uuid4().hex}@test.invalid", password_hash="x")
        s.add(u)
        s.flush()
        other = u.id
    try:
        s, st = store_session()
        with s.begin():
            st.apply_statement(user, "I only want remote internships.", NOW)
            st.apply_statement(other, "I want frontend roles.", NOW)
            assert [p.category for p in st.active(user, NOW)] == ["work_mode"]
            assert [p.category for p in st.active(other, NOW)] == ["role_family"]
            st.undo_last(other)
            assert len(st.active(user, NOW)) == 1                               # other's undo cannot touch ours
            assert len(st.history(user)) == 1
    finally:
        with Session(engine) as s, s.begin():
            s.query(User).filter(User.id == other).delete()


def test_purge_requires_confirmation_and_really_deletes(user):
    s, st = store_session()
    with s.begin():
        st.apply_statement(user, "I only want remote internships.", NOW)
        with pytest.raises(ConfirmationRequired):
            st.purge(user)
        assert len(st.load(user)) == 1
        assert st.purge(user, confirm=True) == 1
        assert st.load(user) == [] and st.history(user) == []
        assert s.query(Preference).filter(Preference.user_id == user).count() == 0


def test_stale_head_is_rejected(user):
    s, st = store_session()
    with s.begin():
        st.apply_statement(user, "I only want remote internships.", NOW)
        stale = st.head(user) - 1
        with pytest.raises(StaleHead):
            st.apply_statement(user, "I want AI roles.", NOW, expected_head=stale)
        st.apply_statement(user, "I want AI roles.", NOW, expected_head=st.head(user))


def test_concurrent_updates_are_serialised_and_none_is_lost(user):
    statements = ["I want AI roles.", "I want backend roles.", "I want mobile roles.", "I prefer remote work.",
                  "I want data roles.", "I want general roles."]
    errors, barrier = [], threading.Barrier(len(statements))

    def worker(stmt):
        try:
            s, st = store_session()
            barrier.wait(timeout=10)
            with s.begin():
                st.apply_statement(user, stmt, NOW)
        except Exception as e:  # noqa: BLE001
            errors.append(repr(e))

    ts = [threading.Thread(target=worker, args=(x,)) for x in statements]
    [t.start() for t in ts]
    [t.join(timeout=30) for t in ts]
    assert not errors, errors
    s, st = store_session()
    with s.begin():
        vals = sorted(p.value for p in st.active(user, NOW))
        assert vals == sorted(["ai", "backend", "mobile", "remote", "data", "general"])
        ids = [v.id for v in st.history(user)]
        assert len(ids) == 6 and ids == sorted(ids)


def test_llm_hard_proposal_is_pending_until_the_user_confirms(user):
    import json as _json

    from app.llm.base import LLMResponse, ResilientProvider

    class FakeLLM:
        """TEST ONLY"""
        name, model = "fake", "f"

        def _call(self, req):
            return LLMResponse(text=_json.dumps({"intents": [
                {"type": "set", "kind": "exclude", "category": "role_family", "value": "frontend"}]}),
                provider="fake", model="f")

    s, st = store_session()
    with s.begin():
        r = st.apply_statement(user, "Frontend is a no-go for me.", NOW, provider=ResilientProvider(FakeLLM()))
        assert r.change_set_id is None and st.active(user, NOW) == []          # nothing applied
        assert len(r.pending_confirmation) == 1 and r.llm_used_for
        clause, intent = r.pending_confirmation[0]
        out = st.confirm_pending(user, clause, intent, NOW)                    # the user said yes
        assert out.change_set_id
        assert [(p.kind, p.value) for p in st.active(user, NOW)] == [("exclude", "frontend")]
        assert st.undo_last(user)                                              # and it is undoable
        assert st.active(user, NOW) == []
