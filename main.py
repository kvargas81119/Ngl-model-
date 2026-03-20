"""
NGL Model — NHL Prop Prediction Engine
CLI entry point using Typer.

Commands:
  scrape    — Pull all player stats from Natural Stat Trick
  predict   — Predict a single prop
  slate     — Predict a full slate from JSON file
  backtest  — Run walk-forward backtest
  summary   — Print backtest performance summary
"""

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import typer
import pandas as pd
from rich.console import Console
from rich.table import Table
from rich import print as rprint

# Local imports
sys.path.insert(0, str(Path(__file__).parent))

from scraper.nst_scraper import NSTScraper
from scraper.config import SITUATIONS, SEASONS
from database.db import Database
from features.engineer import FeatureEngineer
from props.prop_engine import PropPredictor, predict_slate, ALL_PROPS
from backtest.engine import Backtester, BacktestEvaluator

# ──────────────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger  = logging.getLogger("ngl")
app     = typer.Typer(name="ngl", help="NHL Prop Prediction Engine — powered by NST + Bayesian/Markov/MC")
console = Console()

DB_PATH = Path(__file__).parent / "data" / "ngl_model.db"


def get_db() -> Database:
    return Database(str(DB_PATH))


# ──────────────────────────────────────────────────────────────────────────────
# SCRAPE
# ──────────────────────────────────────────────────────────────────────────────

@app.command()
def scrape(
    season: str = typer.Option("20242025", "--season", "-s", help="Season to scrape e.g. 20242025"),
    all_seasons: bool = typer.Option(False, "--all-seasons", help="Scrape all available seasons"),
    situations: Optional[str] = typer.Option(None, "--sit", help="Comma-sep situations: all,5v5,5v4,4v5,ev"),
    stat_types: str = typer.Option("std,oi", "--types", help="Stat types: std,oi"),
    save_raw: bool = typer.Option(True, "--save-raw", help="Save raw parquet to data/raw/"),
    delay: float = typer.Option(2.5, "--delay", help="Seconds between requests"),
):
    """Scrape Natural Stat Trick and store all player stats."""
    scraper  = NSTScraper(delay=delay)
    db       = get_db()

    seasons_to_scrape = SEASONS if all_seasons else [season]
    sits     = situations.split(",") if situations else list(SITUATIONS.keys())
    s_types  = stat_types.split(",")

    console.rule("[bold cyan]NST Scraper[/bold cyan]")
    rprint(f"  Seasons   : {seasons_to_scrape}")
    rprint(f"  Situations: {sits}")
    rprint(f"  Stat types: {s_types}")

    raw_dir = Path(__file__).parent / "data" / "raw"

    for s in seasons_to_scrape:
        rprint(f"\n[bold]Scraping season {s}...[/bold]")
        df = scraper.scrape_all(
            seasons=[s],
            situations=sits,
            stat_types=s_types,
            rates=["n", "y"],
            score_states=["all"],
            save_dir=str(raw_dir) if save_raw else None,
        )

        if df.empty:
            rprint(f"[red]No data returned for {s}[/red]")
            continue

        inserted = db.upsert_player_stats(df)
        rprint(f"[green]✓ {s}: {len(df)} rows scraped, {inserted} new rows inserted[/green]")

    rprint("\n[bold green]Scrape complete.[/bold green]")


# ──────────────────────────────────────────────────────────────────────────────
# PREDICT
# ──────────────────────────────────────────────────────────────────────────────

@app.command()
def predict(
    player: str = typer.Argument(..., help="Player name e.g. 'Connor McDavid'"),
    prop: str = typer.Argument(..., help=f"Prop type: {', '.join(ALL_PROPS)}"),
    line: float = typer.Argument(..., help="Sportsbook line e.g. 3.5"),
    opponent: str = typer.Option("UNK", "--opp", help="Opponent team code e.g. BOS"),
    home: bool = typer.Option(True, "--home/--away", help="Is the player's team home?"),
    season: str = typer.Option("20242025", "--season", "-s"),
    n_sim: int = typer.Option(50_000, "--sims", help="Number of Monte Carlo simulations"),
    n_recent: int = typer.Option(20, "--recent", help="Recent games to use"),
):
    """Predict a single prop over/under."""
    db        = get_db()
    predictor = PropPredictor(db=db, n_sim=n_sim)

    console.rule(f"[bold cyan]{player} | {prop.upper()} {line}[/bold cyan]")

    result = predictor.predict(
        player=player,
        prop_type=prop,
        line=line,
        opponent=opponent,
        is_home=home,
        season=season,
        n_recent=n_recent,
    )

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")

    table.add_row("Player",          result["player"])
    table.add_row("Prop",            f"{result['prop_type'].upper()} {result['line']}")
    table.add_row("Opponent",        f"{'@ ' if not result['is_home'] else 'vs '}{result['opponent']}")
    table.add_row("Predicted Mean",  str(result["predicted_mean"]))
    table.add_row("Predicted Std",   str(result["predicted_std"]))
    table.add_row("10th–90th %ile",  f"{result['p10']} – {result['p90']}")
    table.add_row("25th–75th %ile",  f"{result['p25']} – {result['p75']}")
    table.add_row("Prob OVER",       f"{result['prob_over']:.1%}")
    table.add_row("Prob UNDER",      f"{result['prob_under']:.1%}")
    table.add_row("Edge",            f"{result['edge']:+.3f}")
    table.add_row("Opp Adj Factor",  str(result["opp_factor"]))
    table.add_row("Home/Away Factor",str(result["loc_factor"]))
    table.add_row("N games used",    str(result["n_obs"]))
    table.add_row("Recommendation",  f"[bold yellow]{result['recommendation']}[/bold yellow]")

    console.print(table)


# ──────────────────────────────────────────────────────────────────────────────
# SLATE
# ──────────────────────────────────────────────────────────────────────────────

@app.command()
def slate(
    input_file: Path = typer.Argument(..., help="JSON file with slate entries"),
    season: str = typer.Option("20242025", "--season", "-s"),
    n_sim: int = typer.Option(50_000, "--sims"),
    min_prob: float = typer.Option(0.55, "--min-prob", help="Minimum prob to highlight"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Save results CSV"),
):
    """
    Predict an entire slate from a JSON file.

    JSON format:
      [
        {"player": "Connor McDavid", "prop": "shots", "line": 3.5, "opponent": "BOS", "is_home": true},
        ...
      ]
    """
    if not input_file.exists():
        rprint(f"[red]File not found: {input_file}[/red]")
        raise typer.Exit(1)

    with open(input_file) as f:
        entries = json.load(f)

    db      = get_db()
    results = predict_slate(entries, db=db, season=season, n_sim=n_sim)

    if results.empty:
        rprint("[red]No predictions generated.[/red]")
        raise typer.Exit(1)

    console.rule("[bold cyan]Slate Predictions[/bold cyan]")

    # Highlight best bets
    best = results[results["prob_over"] >= min_prob].copy()

    table = Table(show_header=True, header_style="bold magenta")
    for col in ["player", "prop_type", "line", "predicted_mean", "prob_over",
                "prob_under", "edge", "recommendation"]:
        table.add_column(col.replace("_", " ").title())

    for _, row in results.iterrows():
        style = "bold green" if row["prob_over"] >= min_prob or row["prob_under"] >= min_prob else ""
        table.add_row(
            row["player"],
            row["prop_type"].upper(),
            str(row["line"]),
            f"{row['predicted_mean']:.2f}",
            f"{row['prob_over']:.1%}",
            f"{row['prob_under']:.1%}",
            f"{row['edge']:+.2f}",
            str(row.get("recommendation", "")),
            style=style,
        )

    console.print(table)
    rprint(f"\n[cyan]{len(best)} bets above {min_prob:.0%} threshold[/cyan]")

    if output:
        results.to_csv(output, index=False)
        rprint(f"[green]Saved to {output}[/green]")


# ──────────────────────────────────────────────────────────────────────────────
# BACKTEST
# ──────────────────────────────────────────────────────────────────────────────

@app.command()
def backtest(
    season: str = typer.Option("20242025", "--season", "-s"),
    players: Optional[str] = typer.Option(None, "--players", help="Comma-sep player names"),
    prop_types: str = typer.Option("shots,goals,assists,points,hits,blocks", "--props"),
    min_history: int = typer.Option(15, "--min-history"),
    output: Optional[Path] = typer.Option(None, "--output", "-o"),
    n_sim: int = typer.Option(10_000, "--sims"),
):
    """Run walk-forward backtest on historical data."""
    db        = get_db()
    predictor = PropPredictor(db=db, n_sim=n_sim)

    player_list = players.split(",") if players else None
    prop_list   = prop_types.split(",")

    console.rule("[bold cyan]Walk-Forward Backtest[/bold cyan]")
    rprint(f"  Season : {season}")
    rprint(f"  Props  : {prop_list}")

    bt      = Backtester(predictor, db, min_games_history=min_history, season=season)
    results = bt.run(players=player_list, prop_types=prop_list)

    if results.empty:
        rprint("[red]No backtest results — check that game logs are loaded.[/red]")
        raise typer.Exit(1)

    evaluator = BacktestEvaluator(results)
    summary   = evaluator.summary()

    console.rule("[bold green]Backtest Summary[/bold green]")

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Prop")
    for col in summary.columns:
        table.add_column(col.replace("_", " ").title())

    for prop, row in summary.iterrows():
        table.add_row(str(prop), *[str(round(v, 4)) if isinstance(v, float) else str(v) for v in row])

    console.print(table)

    # Best historical bets
    best = evaluator.best_bets(min_prob=0.58)
    if not best.empty:
        rprint(f"\n[cyan]Top {min(20, len(best))} highest-confidence historical bets:[/cyan]")
        console.print(best.head(20).to_string(index=False))

    if output:
        results.to_csv(output, index=False)
        rprint(f"\n[green]Full backtest results saved to {output}[/green]")


# ──────────────────────────────────────────────────────────────────────────────
# SUMMARY
# ──────────────────────────────────────────────────────────────────────────────

@app.command()
def summary(
    prop: Optional[str] = typer.Argument(None, help="Filter by prop type"),
):
    """Print stored backtest performance summary from DB."""
    db   = get_db()
    data = db.get_backtest_summary(prop_type=prop)

    if data.empty:
        rprint("[yellow]No backtest results in DB. Run `ngl backtest` first.[/yellow]")
        return

    console.rule("[bold cyan]Stored Backtest Summary[/bold cyan]")
    console.print(data.to_string())


# ──────────────────────────────────────────────────────────────────────────────
# PLAYERS
# ──────────────────────────────────────────────────────────────────────────────

@app.command()
def players(
    season: str = typer.Option("20242025", "--season", "-s"),
    team: Optional[str] = typer.Option(None, "--team"),
):
    """List all players in the database."""
    db     = get_db()
    plist  = db.get_all_players(season=season)
    rprint(f"\n[cyan]{len(plist)} players in {season}:[/cyan]")
    for p in sorted(plist):
        rprint(f"  {p}")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app()
