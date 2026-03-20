"""
Configuration for Natural Stat Trick scraper.
All situations, stat types, score states, and seasons.
"""

NST_BASE_URL = "https://www.naturalstattrick.com/playerteams.php"

# All game situations to scrape
SITUATIONS = {
    "all":  "All Situations",
    "5v5":  "5v5",
    "5v4":  "Power Play (5v4)",
    "4v5":  "Penalty Kill (4v5)",
    "ev":   "Even Strength",
    "other": "Other (4v4, 3v3, etc.)",
}

# Score states
SCORE_STATES = {
    "all":      "All",
    "tied":     "Tied",
    "leading":  "Leading",
    "trailing": "Trailing",
}

# Stat report types
STAT_TYPES = {
    "std": "Standard (individual stats)",
    "oi":  "On-Ice (team context stats)",
    "bio": "Bio/Info",
}

# Season types: 2=regular, 3=playoffs
SEASON_TYPES = {
    2: "Regular Season",
    3: "Playoffs",
}

# Rate: n=totals, y=per60
RATE_TYPES = {
    "n": "Totals",
    "y": "Per 60",
}

# Player positions
POSITIONS = {
    "S": "Skaters (F+D)",
    "F": "Forwards",
    "D": "Defensemen",
}

# Available seasons (most recent first)
SEASONS = [
    "20242025",
    "20232024",
    "20222023",
    "20212022",
    "20202021",
    "20192020",
    "20182019",
    "20172018",
    "20162017",
    "20152016",
]

# Standard stat columns (from NST std report)
STD_COLS = [
    "player", "team", "position", "gp", "toi",
    "goals", "total_assists", "first_assists", "second_assists", "total_points",
    "ipp",  # individual points percentage
    "shots", "sh_pct", "icf", "iff", "iscf", "ihdcf",
    "rush_attempts", "rebounds_created",
    "pim", "total_penalties", "minor", "major", "misconduct",
    "penalties_drawn",
    "giveaways", "takeaways",
    "hits", "hits_taken",
    "shots_blocked",
    "faceoffs_won", "faceoffs_lost", "faceoff_pct",
]

# On-ice stat columns (from NST oi report)
OI_COLS = [
    "player", "team", "position", "gp", "toi",
    "cf", "ca", "cf_pct", "cf_pct_rel",
    "ff", "fa", "ff_pct", "ff_pct_rel",
    "sf", "sa", "sf_pct", "sf_pct_rel",
    "gf", "ga", "gf_pct", "gf_pct_rel",
    "xgf", "xga", "xgf_pct", "xgf_pct_rel",
    "scf", "sca", "scf_pct", "scf_pct_rel",
    "hdcf", "hdca", "hdcf_pct", "hdcf_pct_rel",
    "hdgf", "hdga", "hdgf_pct",
    "mdcf", "mdca", "mdcf_pct",
    "ldcf", "ldca", "ldcf_pct",
    "on_ice_sh_pct", "on_ice_sv_pct", "pdo",
    "off_zone_starts_pct", "on_zone_starts_pct", "neutral_zone_starts_pct",
    "off_zone_faceoffs", "on_zone_faceoffs", "neutral_zone_faceoffs",
    "hits", "hits_taken", "shots_blocked",
    "penalties_drawn", "penalties_taken",
]

# Request headers to mimic a browser
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Accept-Encoding": "gzip, deflate, br",
    "Connection": "keep-alive",
    "Referer": "https://www.naturalstattrick.com/",
}

# Throttle: seconds between requests
REQUEST_DELAY = 2.5
