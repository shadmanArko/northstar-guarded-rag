"""Command line: `uv run python -m northstar_rag <command>`.

  serve      start the web app (presentation + playground + evaluation dashboard)
  ask        answer one question and print the guardrail trace
  index      rebuild the index and print a chunk summary
  evaluate   run evaluation suites and write reports/evaluation_report.md
"""

from __future__ import annotations

import json
import os
import sys

import click


@click.group()
def cli() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@cli.command()
@click.option("--host", default="127.0.0.1")
@click.option("--port", default=lambda: int(os.environ.get("PORT", "8765")), type=int)
@click.option("--open-browser/--no-open-browser", default=True)
def serve(host: str, port: int, open_browser: bool) -> None:
    import threading
    import webbrowser

    import uvicorn

    if open_browser:
        threading.Timer(4.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run("northstar_rag.api:app", host=host, port=port, log_level="warning")


@cli.command()
@click.argument("question")
def ask(question: str) -> None:
    from .config import Settings
    from .pipeline import RAGPipeline

    p = RAGPipeline(Settings.from_env())
    a = p.answer(question)
    for s in a.steps:
        click.echo(f"[{s.layer:9}] {s.status:8} {s.step} — {s.detail}")
    click.echo(f"\nSTATUS: {a.status} ({a.reason})\n{a.answer}\n")
    click.echo(f"citations={a.citations} cost=${a.usage.cost_usd:.6f} latency={a.latency_ms}ms")


@cli.command()
def index() -> None:
    from .config import Settings
    from .pipeline import RAGPipeline

    p = RAGPipeline(Settings.from_env(generation_mode="dry"))
    click.echo(json.dumps(p.index_summary(), indent=2, default=str))


@cli.command()
@click.option("--suite", default="all", help="all | calibration | final | guardrails | robustness | judge | performance")
def evaluate(suite: str) -> None:
    from .config import Settings
    from .evaluation.report import write_report
    from .evaluation.suites import SUITES, EvaluationRunner
    from .pipeline import RAGPipeline

    p = RAGPipeline(Settings.from_env())
    runner = EvaluationRunner(p, progress=lambda s, d, t, m: click.echo(f"[{s}] {d}/{t} {m}"))
    for name in (SUITES if suite == "all" else [suite]):
        runner.run(name)
    path = write_report(p.settings.reports_dir)
    click.echo(f"Report written to {path}")


if __name__ == "__main__":
    sys.exit(cli())
