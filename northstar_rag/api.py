"""FastAPI backend serving the presentation, playground and evaluation dashboard."""

from __future__ import annotations

import os
import threading
import traceback
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import Settings
from .evaluation.report import write_report
from .evaluation.suites import SUITES, EvaluationRunner, load_results
from .pipeline import RAGPipeline

STATIC = Path(__file__).parent / "static"
state: dict = {"pipeline": None, "error": None,
               "eval": {"running": False, "suite": None, "done": 0, "total": 0, "message": "", "log": [], "error": None}}


@asynccontextmanager
async def lifespan(_: FastAPI):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:
        state["pipeline"] = RAGPipeline(Settings.from_env())
    except Exception as exc:  # surfaced in the UI instead of crashing silently
        state["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    yield
    if state["pipeline"] is not None:
        state["pipeline"].close()


app = FastAPI(title="Northstar Guarded RAG", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


def pipeline() -> RAGPipeline:
    if state["pipeline"] is None:
        raise HTTPException(503, state["error"] or "Pipeline is still starting")
    return state["pipeline"]


@app.get("/")
def page_presentation():
    return FileResponse(STATIC / "index.html")


@app.get("/playground")
def page_playground():
    return FileResponse(STATIC / "playground.html")


@app.get("/evaluation")
def page_evaluation():
    return FileResponse(STATIC / "evaluation.html")


@app.get("/api/status")
def status():
    p = state["pipeline"]
    if p is None:
        return {"ready": False, "error": state["error"]}
    return {"ready": True, "mode": p.mode, "settings": p.settings.public_dict(),
            "index": p.index_summary(), "generator": p.generator.name,
            "rails": {"input": p.guardrails.input_flows, "retrieval": p.guardrails.retrieval_flows,
                      "output": p.guardrails.output_flows},
            "llm_usage_total": p.claude.total.model_dump() if p.claude else None}


@app.get("/api/documents")
def documents():
    return [{"id": d.document_id, "title": d.title, "text": d.text} for d in pipeline().documents]


class AskRequest(BaseModel):
    question: str = Field(max_length=5000)


@app.post("/api/ask")
def ask(req: AskRequest):
    a = pipeline().answer(req.question)
    data = a.model_dump(mode="json")
    data["retrieved_sources"] = a.retrieved_sources
    return data


class EvalRequest(BaseModel):
    suite: str = "all"


def _run_eval(suites: list[str]) -> None:
    ev = state["eval"]
    try:
        runner = EvaluationRunner(pipeline(), progress=_progress)
        for s in suites:
            ev["suite"] = s
            runner.run(s)
            ev["log"].append(f"✔ {s} finished")
        write_report(pipeline().settings.reports_dir)
        ev["message"] = "All requested suites finished. Report updated."
    except Exception as exc:
        ev["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
    finally:
        ev["running"] = False


def _progress(suite: str, done: int, total: int, message: str) -> None:
    ev = state["eval"]
    ev.update(suite=suite, done=done, total=total, message=message)


@app.post("/api/evaluate")
def evaluate(req: EvalRequest):
    ev = state["eval"]
    if ev["running"]:
        raise HTTPException(409, "An evaluation is already running")
    suites = SUITES if req.suite == "all" else [req.suite]
    if any(s not in SUITES for s in suites):
        raise HTTPException(400, f"Unknown suite. Use one of {SUITES} or 'all'.")
    ev.update(running=True, suite=suites[0], done=0, total=0, message="starting", log=[], error=None)
    threading.Thread(target=_run_eval, args=(suites,), daemon=True).start()
    return {"started": suites}


@app.get("/api/evaluate/status")
def evaluate_status():
    return state["eval"]


@app.get("/api/results")
def results():
    return load_results(pipeline().settings.reports_dir)


@app.get("/api/report", response_class=PlainTextResponse)
def report():
    path = pipeline().settings.reports_dir / "evaluation_report.md"
    return path.read_text(encoding="utf-8") if path.exists() else "No report yet — run the evaluation."


@app.get("/api/analysis", response_class=PlainTextResponse)
def analysis():
    path = pipeline().settings.project_root / "docs" / "analysis.md"
    return path.read_text(encoding="utf-8") if path.exists() else "Analysis not written yet."
