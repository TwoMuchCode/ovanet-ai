"""Same-origin, loopback-only API. Run one worker. No public access."""
import csv
from contextlib import asynccontextmanager
import re
import logging
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from starlette.concurrency import run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ovanet.assessment import checklist, comparison
from ovanet.checklist import evaluate_checklist
from ovanet.contracts import ClinicalInput
from ovanet.history import History, HistoryError
from ovanet.fusion import model
from ovanet.report import comparison_report, report
from ovanet.uploads import MAX_BYTES, UploadError
from ovanet.web_service import Workbench, display

ROOT = Path(__file__).resolve().parents[1]
@asynccontextmanager
async def lifespan(app):
    try:
        await run_in_threadpool(model.preload)
    except Exception:
        # Keep history and research accessible. Analysis retries the usual load.
        logging.getLogger(__name__).warning("Fusion V2 preload failed. Check the local model files.")
    yield


app = FastAPI(title="OvaNet local", docs_url=None, redoc_url=None, lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
bench = Workbench()


@app.middleware("http")
async def local(request: Request, call_next):
    rejected = reject_request(request)
    response = rejected if rejected is not None else await call_next(request)
    return apply_headers(request, response)


def reject_request(request: Request) -> Response | None:
    headers = request.headers
    if request.url.path.startswith("/api/"):
        origin = headers.get("origin")
        if headers.get("x-ovanet") != "local" or (origin and origin != f"http://{headers.get('host', '')}"):
            return Response(status_code=403)
        limit = MAX_BYTES if request.url.path == "/api/analyze" else 8192
        if request.method in ("POST", "PUT", "PATCH"):
            size = headers.get("content-length", "")
            if not size.isdecimal() or len(size) > 9 or int(size) > limit or "transfer-encoding" in headers:
                return JSONResponse({"detail": "Invalid size. Scans must be at most 10 MiB."}, 413)
    return None


def apply_headers(request: Request, response: Response) -> Response:
    cache = "no-store"
    if response.status_code == 200 and request.method == "GET":
        if re.fullmatch(r"/assets/[\w.-]+-[\w-]{8,}\.(?:js|css|woff2?)", request.url.path):
            cache = "public, max-age=31536000, immutable"
        elif request.url.path == "/echo.webp" or request.url.path.startswith("/brand/"):
            cache = "public, max-age=3600"
    response.headers.update({"Cache-Control": cache, "X-Content-Type-Options": "nosniff",
                             "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
                             "Content-Security-Policy": "default-src 'self'; img-src 'self' data: blob:; "
                                                        "style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"})
    return response


@app.exception_handler(RequestValidationError)
async def invalid(request, exc):
    return JSONResponse({"detail": "Check the supplied fields and try again."}, 422)


@app.exception_handler(HistoryError)
async def history_error(request, exc):
    return JSONResponse({"detail": str(exc)}, 409)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    age: Annotated[int, Field(ge=1, le=120)] | None = None
    years_since_menarche: Annotated[float, Field(ge=0, le=100)] | None = None
    reproductive_age: bool | None = None
    cycle_irregular: bool | None = None
    hyperandrogenism: bool | None = None
    professional_pcom: bool | None = None


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")
    consent: StrictBool = False
    clinical: Answer | None = None


class Boundary(BaseModel):
    points: list[tuple[int, int]]
    pixels: int


class Detail(BaseModel):
    outlines: list[Boundary] | None = None
    record: dict
    images: dict[str, str]
    views: dict[str, tuple[str, str]]
    labels: dict[str, str]


class Pair(BaseModel):
    model_config = ConfigDict(extra="forbid")
    first: UUID
    second: UUID
    source: Literal["history", "live"] = "history"


def draft(uid, options):
    result = bench.get(str(uid))
    if result is None:
        raise HTTPException(410, "Analysis expired. Upload your scan again.")
    data, images = result
    if options.clinical:
        answers = ClinicalInput(**options.clinical.model_dump())
        data = dict(data, clinical=checklist(answers, evaluate_checklist(answers)))
    return data, images


def pdf(content):
    return Response(content, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="OvaNet.pdf"'})


@app.post("/api/analyze", response_model=Detail)
async def analyze(request: Request):
    try:
        return await run_in_threadpool(bench.analyze, await request.body())
    except UploadError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.delete("/api/live/{uid}", status_code=204)
def release(uid: UUID):
    bench.discard(str(uid))


@app.post("/api/checklist")
def clinical(answers: Answer) -> dict:
    return evaluate_checklist(ClinicalInput(**answers.model_dump()))


@app.post("/api/live/{uid}/save")
def save(uid: UUID, options: Options) -> dict[str, bool]:
    data, images = draft(uid, options)
    return {"saved": History().save(data, images=images if options.consent else None,
                                    consent=options.consent)}


@app.post("/api/live/{uid}/pdf")
def export(uid: UUID, options: Options):
    return pdf(report(*draft(uid, options)))


@app.get("/api/history")
def history() -> list[dict]:
    return History().search()


@app.get("/api/history/{uid}", response_model=Detail)
def retrieve(uid: UUID):
    return display(*History().get(str(uid)))


@app.get("/api/history/{uid}/pdf")
def stored_pdf(uid: UUID):
    return pdf(report(*History().get(str(uid))))


@app.delete("/api/history/{uid}")
def delete(uid: UUID) -> dict:
    return {"deleted": History().delete(str(uid))}


@app.delete("/api/history")
def clear(confirm: Literal["DELETE ALL"]) -> dict:
    return {"deleted": History().clear(confirmed=True)}


def load_pair(pair):
    if pair.first == pair.second:
        raise HTTPException(422, "Select two different assessments.")
    return [History().get(str(uid)) if pair.source == "history" else draft(uid, Options())
            for uid in (pair.first, pair.second)]


@app.post("/api/compare")
def compare(pair: Pair) -> dict:
    (a, _), (b, _) = load_pair(pair)
    mismatch, rows = comparison(a, b)
    return {"mismatch": mismatch, "rows": rows}


@app.post("/api/compare/pdf")
def compare_pdf(pair: Pair):
    (a, left), (b, right) = load_pair(pair)
    return pdf(comparison_report(a, b, left, right))


@app.get("/api/research")
def research() -> list[dict]:
    path = ROOT / "experiments/results/phase46/metrics.csv"
    with path.with_name("calibration.csv").open(encoding="utf-8-sig") as stream:
        bins = {}
        for row in csv.DictReader(stream):
            key = row["study"], row["model"]
            bins.setdefault(key, []).append({k: float(row[k]) for k in ("n", "estimate", "observed")})
    fields = "n groups TN FP FN TP accuracy balanced recall specificity auc precision brier".split()
    with path.open(encoding="utf-8-sig") as stream:
        return [dict(model=row["model"], study=row["study"],
                     calibration=bins.get((row["study"], row["model"]), []),
                     **{k: float(row[k]) if row[k] else None for k in fields})
                for row in csv.DictReader(stream) if row["scope"] == "all" and row["weight"] == "image"]


dist = ROOT / "frontend/dist"
if dist.is_dir():
    app.mount("/", StaticFiles(directory=dist, html=True))
