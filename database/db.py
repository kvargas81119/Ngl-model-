"""
SQLAlchemy database layer.
Stores raw NST data, processed features, model outputs, and backtest results.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy import (
    create_engine, Column, Integer, Float, String, Boolean,
    DateTime, Text, UniqueConstraint, Index, text,
)
from sqlalchemy.orm import declarative_base, Session
from sqlalchemy.exc import IntegrityError

logger = logging.getLogger(__name__)

Base = declarative_base()
DEFAULT_DB = Path(__file__).parent.parent / "data" / "ngl_model.db"


# ──────────────────────────────────────────────────────────────────────────────
# ORM Models
# ──────────────────────────────────────────────────────────────────────────────

class PlayerStat(Base):
    """Raw scraped stats from NST — one row per player/season/situation/stat_type."""
    __tablename__ = "player_stats"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    player          = Column(String, nullable=False)
    player_id       = Column(String)
    team            = Column(String)
    position        = Column(String)
    season          = Column(String, nullable=False)
    season_type     = Column(String, default="regular")   # regular/playoffs
    situation       = Column(String, nullable=False)       # all/5v5/5v4/4v5/ev/other
    stat_type       = Column(String, nullable=False)       # std/oi
    rate_type       = Column(String, nullable=False)       # totals/per60
    score_state     = Column(String, default="all")
    location        = Column(String, default="B")

    # ── Standard individual stats ──────────────────────────────────────────
    gp                  = Column(Float)
    toi                 = Column(Float)
    goals               = Column(Float)
    total_assists       = Column(Float)
    first_assists       = Column(Float)
    second_assists      = Column(Float)
    total_points        = Column(Float)
    ipp                 = Column(Float)   # individual points percentage
    shots               = Column(Float)
    sh_pct              = Column(Float)
    icf                 = Column(Float)   # individual corsi for
    iff                 = Column(Float)   # individual fenwick for
    iscf                = Column(Float)   # individual scoring chances for
    ihdcf               = Column(Float)   # individual high-danger chances for
    rush_attempts       = Column(Float)
    rebounds_created    = Column(Float)
    pim                 = Column(Float)
    total_penalties     = Column(Float)
    minor               = Column(Float)
    major               = Column(Float)
    misconduct          = Column(Float)
    penalties_drawn     = Column(Float)
    giveaways           = Column(Float)
    takeaways           = Column(Float)
    hits                = Column(Float)
    hits_taken          = Column(Float)
    shots_blocked       = Column(Float)   # blocks
    faceoffs_won        = Column(Float)
    faceoffs_lost       = Column(Float)
    faceoff_pct         = Column(Float)

    # ── On-ice stats ───────────────────────────────────────────────────────
    cf                  = Column(Float)
    ca                  = Column(Float)
    cf_pct              = Column(Float)
    cf_pct_rel          = Column(Float)
    ff                  = Column(Float)
    fa                  = Column(Float)
    ff_pct              = Column(Float)
    ff_pct_rel          = Column(Float)
    sf                  = Column(Float)
    sa                  = Column(Float)
    sf_pct              = Column(Float)
    sf_pct_rel          = Column(Float)
    gf                  = Column(Float)
    ga                  = Column(Float)
    gf_pct              = Column(Float)
    gf_pct_rel          = Column(Float)
    xgf                 = Column(Float)
    xga                 = Column(Float)
    xgf_pct             = Column(Float)
    xgf_pct_rel         = Column(Float)
    scf                 = Column(Float)
    sca                 = Column(Float)
    scf_pct             = Column(Float)
    scf_pct_rel         = Column(Float)
    hdcf                = Column(Float)
    hdca                = Column(Float)
    hdcf_pct            = Column(Float)
    hdcf_pct_rel        = Column(Float)
    hdgf                = Column(Float)
    hdga                = Column(Float)
    hdgf_pct            = Column(Float)
    mdcf                = Column(Float)
    mdca                = Column(Float)
    mdcf_pct            = Column(Float)
    ldcf                = Column(Float)
    ldca                = Column(Float)
    ldcf_pct            = Column(Float)
    on_ice_sh_pct       = Column(Float)
    on_ice_sv_pct       = Column(Float)
    pdo                 = Column(Float)
    off_zone_starts_pct = Column(Float)
    on_zone_starts_pct  = Column(Float)
    neu_zone_starts_pct = Column(Float)

    __table_args__ = (
        UniqueConstraint(
            "player", "season", "season_type", "situation",
            "stat_type", "rate_type", "score_state", "location",
            name="uq_player_stat",
        ),
        Index("ix_player_season", "player", "season"),
        Index("ix_situation", "situation"),
    )


class GameLog(Base):
    """Per-game stats for individual players."""
    __tablename__ = "game_logs"

    id          = Column(Integer, primary_key=True, autoincrement=True)
    player      = Column(String, nullable=False)
    player_id   = Column(String)
    team        = Column(String)
    opponent    = Column(String)
    game_date   = Column(String)
    season      = Column(String)
    season_type = Column(String, default="regular")
    home_away   = Column(String)

    toi             = Column(Float)
    goals           = Column(Float)
    total_assists   = Column(Float)
    first_assists   = Column(Float)
    second_assists  = Column(Float)
    total_points    = Column(Float)
    shots           = Column(Float)
    hits            = Column(Float)
    shots_blocked   = Column(Float)
    pim             = Column(Float)
    takeaways       = Column(Float)
    giveaways       = Column(Float)
    faceoffs_won    = Column(Float)
    faceoffs_lost   = Column(Float)

    # On-ice context
    cf          = Column(Float)
    ca          = Column(Float)
    xgf         = Column(Float)
    xga         = Column(Float)
    hdcf        = Column(Float)
    hdca        = Column(Float)
    gf          = Column(Float)
    ga          = Column(Float)

    # Derived game-state info (populated by feature engineering)
    toi_5v5     = Column(Float)
    toi_pp      = Column(Float)
    toi_pk      = Column(Float)
    is_win      = Column(Boolean)
    score_diff  = Column(Float)

    __table_args__ = (
        Index("ix_gl_player_date", "player", "game_date"),
        Index("ix_gl_season", "season"),
    )


class PropPrediction(Base):
    """Stored prop predictions with confidence intervals."""
    __tablename__ = "prop_predictions"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    player          = Column(String, nullable=False)
    team            = Column(String)
    opponent        = Column(String)
    game_date       = Column(String)
    prop_type       = Column(String, nullable=False)   # shots/goals/assists/points/toi/hits/blocks
    line            = Column(Float)                     # sportsbook line
    predicted_mean  = Column(Float)
    predicted_std   = Column(Float)
    predicted_p25   = Column(Float)
    predicted_p50   = Column(Float)
    predicted_p75   = Column(Float)
    prob_over       = Column(Float)
    prob_under      = Column(Float)
    edge            = Column(Float)                     # predicted_mean - line
    model_version   = Column(String)
    created_at      = Column(String)

    __table_args__ = (
        Index("ix_pred_player_date", "player", "game_date"),
        Index("ix_pred_type", "prop_type"),
    )


class BacktestResult(Base):
    """Historical backtest results for evaluation."""
    __tablename__ = "backtest_results"

    id              = Column(Integer, primary_key=True, autoincrement=True)
    player          = Column(String)
    game_date       = Column(String)
    prop_type       = Column(String)
    line            = Column(Float)
    predicted_mean  = Column(Float)
    actual_value    = Column(Float)
    prob_over       = Column(Float)
    bet_direction   = Column(String)   # over/under
    correct         = Column(Boolean)
    model_version   = Column(String)
    season          = Column(String)

    __table_args__ = (
        Index("ix_bt_player_date", "player", "game_date"),
        Index("ix_bt_type", "prop_type"),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Database manager
# ──────────────────────────────────────────────────────────────────────────────

class Database:
    def __init__(self, db_path: Optional[str] = None):
        path = db_path or str(DEFAULT_DB)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            f"sqlite:///{path}",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(self.engine)
        logger.info("Database initialized at %s", path)

    def session(self) -> Session:
        return Session(self.engine)

    # ── Upsert helpers ─────────────────────────────────────────────────────

    def upsert_player_stats(self, df: pd.DataFrame) -> int:
        """Insert player stats, skipping duplicates. Returns rows inserted."""
        if df.empty:
            return 0
        rows = df.to_dict(orient="records")
        inserted = 0
        with self.session() as sess:
            for row in rows:
                obj = PlayerStat(**{
                    k: v for k, v in row.items()
                    if hasattr(PlayerStat, k)
                })
                try:
                    sess.add(obj)
                    sess.flush()
                    inserted += 1
                except IntegrityError:
                    sess.rollback()
            sess.commit()
        return inserted

    def insert_game_logs(self, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        rows = df.to_dict(orient="records")
        with self.session() as sess:
            for row in rows:
                obj = GameLog(**{
                    k: v for k, v in row.items()
                    if hasattr(GameLog, k)
                })
                sess.add(obj)
            sess.commit()
        return len(rows)

    def save_prediction(self, pred: dict) -> None:
        with self.session() as sess:
            sess.add(PropPrediction(**pred))
            sess.commit()

    def save_backtest(self, result: dict) -> None:
        with self.session() as sess:
            sess.add(BacktestResult(**result))
            sess.commit()

    # ── Query helpers ──────────────────────────────────────────────────────

    def get_player_stats(
        self,
        player: Optional[str] = None,
        season: Optional[str] = None,
        situation: str = "all",
        stat_type: str = "std",
        rate_type: str = "totals",
    ) -> pd.DataFrame:
        q = "SELECT * FROM player_stats WHERE 1=1"
        params: dict = {}
        if player:
            q += " AND player = :player"
            params["player"] = player
        if season:
            q += " AND season = :season"
            params["season"] = season
        q += " AND situation = :situation AND stat_type = :stat_type AND rate_type = :rate_type"
        params.update(situation=situation, stat_type=stat_type, rate_type=rate_type)

        with self.session() as sess:
            return pd.read_sql(text(q), sess.bind, params=params)

    def get_game_logs(
        self,
        player: Optional[str] = None,
        season: Optional[str] = None,
        n_games: Optional[int] = None,
    ) -> pd.DataFrame:
        q = "SELECT * FROM game_logs WHERE 1=1"
        params: dict = {}
        if player:
            q += " AND player = :player"
            params["player"] = player
        if season:
            q += " AND season = :season"
            params["season"] = season
        q += " ORDER BY game_date DESC"
        if n_games:
            q += f" LIMIT {n_games}"

        with self.session() as sess:
            return pd.read_sql(text(q), sess.bind, params=params)

    def get_all_players(self, season: Optional[str] = None) -> list:
        q = "SELECT DISTINCT player FROM player_stats"
        params: dict = {}
        if season:
            q += " WHERE season = :season"
            params["season"] = season
        with self.session() as sess:
            result = sess.execute(text(q), params)
            return [r[0] for r in result]

    def get_backtest_summary(self, prop_type: Optional[str] = None) -> pd.DataFrame:
        q = """
            SELECT prop_type,
                   COUNT(*) as total_bets,
                   SUM(CASE WHEN correct=1 THEN 1 ELSE 0 END) as wins,
                   ROUND(AVG(CASE WHEN correct=1 THEN 1.0 ELSE 0.0 END), 4) as win_rate,
                   ROUND(AVG(ABS(predicted_mean - actual_value)), 4) as mae
            FROM backtest_results
        """
        if prop_type:
            q += " WHERE prop_type = :prop_type"
        q += " GROUP BY prop_type"
        params = {"prop_type": prop_type} if prop_type else {}
        with self.session() as sess:
            return pd.read_sql(text(q), sess.bind, params=params)
