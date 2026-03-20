"""
Natural Stat Trick scraper.
Pulls every player advanced stat across all situations, score states,
rate types, and seasons. Handles both totals and per-60 rates.
"""

import time
import logging
from typing import Optional
from pathlib import Path

import requests
import pandas as pd
from bs4 import BeautifulSoup

from .config import (
    NST_BASE_URL, SITUATIONS, SCORE_STATES, STAT_TYPES,
    SEASON_TYPES, RATE_TYPES, POSITIONS, SEASONS,
    HEADERS, REQUEST_DELAY,
)

logger = logging.getLogger(__name__)


class NSTScraper:
    """Scrapes all player stats from naturalstattrick.com."""

    def __init__(self, delay: float = REQUEST_DELAY):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update(HEADERS)

    # ------------------------------------------------------------------
    # Core HTTP
    # ------------------------------------------------------------------

    def _get(self, params: dict) -> Optional[BeautifulSoup]:
        """Fetch a single NST page and return parsed HTML."""
        try:
            resp = self.session.get(NST_BASE_URL, params=params, timeout=30)
            resp.raise_for_status()
            time.sleep(self.delay)
            return BeautifulSoup(resp.text, "lxml")
        except requests.RequestException as e:
            logger.error("Request failed: %s | params=%s", e, params)
            time.sleep(self.delay * 2)
            return None

    # ------------------------------------------------------------------
    # HTML → DataFrame
    # ------------------------------------------------------------------

    def _parse_table(self, soup: BeautifulSoup, label: str) -> pd.DataFrame:
        """Extract the main player table from an NST page."""
        if soup is None:
            return pd.DataFrame()

        table = soup.find("table", {"id": "playerreport"})
        if table is None:
            # fallback: grab first large table
            tables = soup.find_all("table")
            table = tables[0] if tables else None

        if table is None:
            logger.warning("No table found for %s", label)
            return pd.DataFrame()

        try:
            df = pd.read_html(str(table))[0]
            # Flatten multi-level columns if present
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ["_".join(str(c) for c in col).strip("_") for col in df.columns]
            return df
        except Exception as e:
            logger.error("Table parse failed for %s: %s", label, e)
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Single fetch
    # ------------------------------------------------------------------

    def fetch_player_stats(
        self,
        season: str,
        situation: str,
        stat_type: str,
        rate: str = "n",
        score_state: str = "all",
        position: str = "S",
        season_type: int = 2,
        location: str = "B",
        min_toi: int = 0,
    ) -> pd.DataFrame:
        """
        Fetch one page of player stats from NST.

        Parameters
        ----------
        season      : e.g. '20242025'
        situation   : 'all','5v5','5v4','4v5','ev','other'
        stat_type   : 'std','oi','bio'
        rate        : 'n' (totals) or 'y' (per 60)
        score_state : 'all','tied','leading','trailing'
        position    : 'S','F','D'
        season_type : 2=regular, 3=playoffs
        location    : 'B','H','A'
        min_toi     : minimum TOI filter
        """
        params = {
            "fromseason": season,
            "thruseason": season,
            "stype": season_type,
            "sit": situation,
            "score": score_state,
            "stdoi": stat_type,
            "rate": rate,
            "team": "ALL",
            "pos": position,
            "loc": location,
            "toi": min_toi,
            "gpfilt": "none",
            "fd": "",
            "td": "",
            "tgp": "410",
            "lines": "single",
            "draftteam": "ALL",
        }

        label = f"{season}|{situation}|{stat_type}|rate={rate}|score={score_state}"
        logger.info("Fetching: %s", label)
        soup = self._get(params)
        df = self._parse_table(soup, label)

        if df.empty:
            return df

        # Tag every row with fetch metadata
        df["season"] = season
        df["situation"] = situation
        df["stat_type"] = stat_type
        df["rate_type"] = "per60" if rate == "y" else "totals"
        df["score_state"] = score_state
        df["season_type"] = "regular" if season_type == 2 else "playoffs"
        df["location"] = location

        return df

    # ------------------------------------------------------------------
    # Full scrape
    # ------------------------------------------------------------------

    def scrape_all(
        self,
        seasons: Optional[list] = None,
        situations: Optional[list] = None,
        stat_types: Optional[list] = None,
        rates: Optional[list] = None,
        score_states: Optional[list] = None,
        positions: Optional[list] = None,
        season_types: Optional[list] = None,
        save_dir: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Scrape every combination of season × situation × stat_type × rate.
        Returns one giant DataFrame with all stats tagged by their context.

        Defaults: current season, all situations, std+oi, totals+per60,
                  all score states, all skaters, regular season.
        """
        seasons = seasons or [SEASONS[0]]
        situations = situations or list(SITUATIONS.keys())
        stat_types = stat_types or ["std", "oi"]
        rates = rates or ["n", "y"]
        score_states = score_states or ["all"]
        positions = positions or ["S"]
        season_types = season_types or [2]

        all_frames = []
        total = (
            len(seasons) * len(season_types) * len(situations)
            * len(stat_types) * len(rates) * len(score_states)
        )
        done = 0

        for season in seasons:
            for stype in season_types:
                for situation in situations:
                    for stat_type in stat_types:
                        for rate in rates:
                            for score in score_states:
                                for pos in positions:
                                    df = self.fetch_player_stats(
                                        season=season,
                                        situation=situation,
                                        stat_type=stat_type,
                                        rate=rate,
                                        score_state=score,
                                        position=pos,
                                        season_type=stype,
                                    )
                                    if not df.empty:
                                        all_frames.append(df)
                                    done += 1
                                    logger.info(
                                        "Progress: %d/%d (%.1f%%)",
                                        done, total, 100 * done / total
                                    )

        if not all_frames:
            logger.warning("No data scraped.")
            return pd.DataFrame()

        combined = pd.concat(all_frames, ignore_index=True)

        if save_dir:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)
            fname = out / f"nst_raw_{seasons[0]}.parquet"
            combined.to_parquet(fname, index=False)
            logger.info("Saved %d rows to %s", len(combined), fname)

        return combined

    # ------------------------------------------------------------------
    # Game log scraping (for per-game prop modeling)
    # ------------------------------------------------------------------

    def fetch_game_log(
        self,
        player_id: str,
        season: str,
        season_type: int = 2,
    ) -> pd.DataFrame:
        """
        Fetch per-game log for a single player from NST.
        URL: /playergamelogs.php
        """
        url = "https://www.naturalstattrick.com/playergamelogs.php"
        params = {
            "fromseason": season,
            "thruseason": season,
            "stype": season_type,
            "sit": "all",
            "score": "all",
            "stdoi": "g",
            "rate": "n",
            "team": "ALL",
            "playerid": player_id,
        }
        try:
            resp = self.session.get(url, params=params, timeout=30)
            resp.raise_for_status()
            time.sleep(self.delay)
            soup = BeautifulSoup(resp.text, "lxml")
        except requests.RequestException as e:
            logger.error("Game log request failed: %s", e)
            return pd.DataFrame()

        table = soup.find("table")
        if table is None:
            return pd.DataFrame()

        try:
            df = pd.read_html(str(table))[0]
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = ["_".join(str(c) for c in col).strip("_") for col in df.columns]
            df["player_id"] = player_id
            df["season"] = season
            return df
        except Exception as e:
            logger.error("Game log parse failed: %s", e)
            return pd.DataFrame()

    def fetch_team_game_log(
        self,
        team: str,
        season: str,
        situation: str = "all",
        season_type: int = 2,
    ) -> pd.DataFrame:
        """
        Fetch per-game team stats — used for opponent context / game state modeling.
        URL: /teamgamelogs.php
        """
        url = "https://www.naturalstattrick.com/teamgamelogs.php"
        params = {
            "fromseason": season,
            "thruseason": season,
            "stype": season_type,
            "sit": situation,
            "score": "all",
            "team": team,
        }
        try:
            resp = self.session.get(url, params=params, timeout=30)
            resp.raise_for_status()
            time.sleep(self.delay)
            soup = BeautifulSoup(resp.text, "lxml")
        except requests.RequestException as e:
            logger.error("Team game log request failed: %s", e)
            return pd.DataFrame()

        tables = soup.find_all("table")
        if not tables:
            return pd.DataFrame()

        frames = []
        for t in tables:
            try:
                df = pd.read_html(str(t))[0]
                df["team"] = team
                df["season"] = season
                df["situation"] = situation
                frames.append(df)
            except Exception:
                continue

        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
