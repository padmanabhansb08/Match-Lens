from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import current_user
from app.api.errors import ApiError
from app.core.db import get_db
from app.models.tables import Experiment, User

router = APIRouter(prefix="/evaluations", tags=["evaluations"])


def _summary(e: Experiment) -> dict[str, Any]:
    c = e.config or {}
    keys = ("method", "stage", "dataset", "query_set", "label_source", "embedding_model", "provider", "model",
            "test_split_used", "experiment_id")
    return {"id": e.id, "created_at": e.created_at, "runtime_seconds": e.runtime_seconds,
            "config": {k: c[k] for k in keys if k in c}}


def _flatten(d: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}{k}."))
    elif isinstance(d, bool):
        pass
    elif isinstance(d, (int, float)):
        out[prefix.rstrip(".")] = float(d)
    return out


@router.get("/experiments")
def experiments(limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    """Read-only. Evaluation data here is synthetic and carries no user data. Metrics that were not measured
    are simply absent (never zero-filled)."""
    rows = db.scalars(select(Experiment).order_by(Experiment.id.desc()).limit(limit).offset(offset)).all()
    return {"items": [_summary(e) for e in rows]}


@router.get("/experiments/{exp_id}")
def experiment(exp_id: int, user: User = Depends(current_user), db: Session = Depends(get_db)) -> dict[str, Any]:
    e = db.get(Experiment, exp_id)
    if e is None:
        raise ApiError(404, "experiment_not_found", "Experiment not found.")
    return {**_summary(e), "config": e.config, "environment": e.environment, "metrics": e.metrics,
            "errors": e.errors, "git_commit": e.git_commit}


@router.get("/compare")
def compare(ids: str = Query(..., pattern=r"^\d+(,\d+){1,3}$"), user: User = Depends(current_user),
            db: Session = Depends(get_db)) -> dict[str, Any]:
    wanted = [int(x) for x in dict.fromkeys(ids.split(","))]
    rows = {e.id: e for e in db.scalars(select(Experiment).where(Experiment.id.in_(wanted)))}
    missing = [i for i in wanted if i not in rows]
    if missing:
        raise ApiError(404, "experiment_not_found", f"Unknown experiment ids: {missing}")
    flat = {i: _flatten(rows[i].metrics) for i in wanted}
    shared = sorted(set.intersection(*(set(v) for v in flat.values())))
    base = wanted[0]
    return {"experiments": [_summary(rows[i]) for i in wanted],
            "metrics": {k: {str(i): flat[i][k] for i in wanted} for k in shared},
            "delta_vs_first": {k: {str(i): flat[i][k] - flat[base][k] for i in wanted[1:]} for k in shared},
            "config_differences": {k: {str(i): (rows[i].config or {}).get(k) for i in wanted}
                                   for k in sorted({k for i in wanted for k in (rows[i].config or {})})
                                   if len({str((rows[i].config or {}).get(k)) for i in wanted}) > 1}}
