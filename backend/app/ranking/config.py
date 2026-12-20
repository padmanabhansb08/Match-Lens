from pydantic import BaseModel, Field, model_validator


class Weights(BaseModel):
    technical: float = 0.30
    project: float = 0.20
    interest: float = 0.20
    work_preference: float = 0.15
    location: float = 0.10
    freshness: float = 0.05

    @model_validator(mode="after")
    def _sum_to_one(self) -> "Weights":
        total = sum(self.model_dump().values())
        if abs(total - 1.0) > 1e-6 or min(self.model_dump().values()) < 0:
            raise ValueError(f"weights must be >= 0 and sum to 1, got {total}")
        return self


class RankingConfig(BaseModel):
    weights: Weights = Field(default_factory=Weights)
    rank_by: str = "features"            # "features" | "retrieval" (ablation baseline)
    threshold: float = 0.30              # min score to be recommended (tuned on dev only)
    top_n: int = 10
    max_per_company: int = 2             # company diversity cap in the final list
    retrieval_depth: int = 50            # per-ranker depth before eligibility filtering
    max_retrieval_depth: int = 200       # adaptive over-fetch ceiling
    min_eligible_pool: int = 15          # over-fetch until at least this many survive eligibility
    rrf_k: int = 60
    freshness_half_life_days: float = 60.0
    sim_lo: float = 0.15                 # cosine -> [0,1]: uncalibrated defaults, see DECISIONS D25
    sim_hi: float = 0.65
    mandatory_skill_gate: bool = False   # True: missing mandatory skill -> verification queue
