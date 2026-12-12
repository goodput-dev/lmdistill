"""``lmdistill train`` (also installed as ``lmdistill-train``).

lmdistill train --backend tinker --config exp.yaml [--dry-run]
lmdistill train status <job> [--watch]
lmdistill train cancel <job>
lmdistill train models --backend <name>
lmdistill train export-ultrallm-config <job>
lmdistill train jobs | backends
lmdistill train dataset import|generate|convert|stats ...
lmdistill train eval <job> --dataset held_out.jsonl [--lmstore-otlp URL]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lmdistill import __version__, backends, config, dataset, lmstore, ultrallm
from lmdistill.backends.base import TrainingBackend
from lmdistill.dataset import LoadReport, Record
from lmdistill.errors import LmdistillError
from lmdistill.jobs import JobRecord, JobState, JobStore, home
from lmdistill.promotion import PromotionCriteria
from lmdistill.secrets import install_redaction, optional_env, require_env

SUBCOMMANDS = {
    "start",
    "status",
    "cancel",
    "models",
    "export-ultrallm-config",
    "jobs",
    "backends",
    "dataset",
    "eval",
}


def out(text: str = "") -> None:
    print(text, flush=True)


def note(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _table(rows: list[list[str]], header: list[str]) -> str:
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    lines = ["  ".join(h.ljust(w) for h, w in zip(header, widths)).rstrip()]
    for r in rows:
        lines.append("  ".join(str(c).ljust(w) for c, w in zip(r, widths)).rstrip())
    return "\n".join(lines)


def make_backend(
    name: str, store: JobStore, options: dict[str, Any] | None = None
) -> TrainingBackend:
    return backends.get(name, store=store, options=options or {}, progress=lambda m: out(f"  {m}"))


def backend_for_job(job: JobRecord, store: JobStore) -> TrainingBackend:
    return make_backend(job.backend, store, dict(job.extra.get("options", {})))


def print_job(job: JobRecord) -> None:
    out(f"job        {job.id}")
    out(f"backend    {job.backend}   recipe {job.recipe}   base {job.base_model}")
    state = job.state.value + (f" ({job.provider_state})" if job.provider_state else "")
    out(f"state      {state}")
    if job.remote_id:
        out(f"remote id  {job.remote_id}")
    if job.progress:
        shown = ", ".join(
            f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in job.progress.items()
        )
        out(f"progress   {shown}")
    if job.estimate and job.estimate.usd is not None:
        out(f"estimate   ${job.estimate.usd:,.2f}  ({job.estimate.basis})")
    if job.message:
        out(f"message    {job.message}")
    if job.result:
        out(f"model      {job.result.model_id}")
        if job.result.serving_model:
            out(
                f"serve as   {job.result.serving_model} @ {job.result.serving_base_url or 'provider endpoint'}"
            )
        for n in job.result.notes:
            out(f"note       {n}")


# -- train ---------------------------------------------------------------------


def cmd_start(args: argparse.Namespace) -> int:
    cfg = config.load(args.config)
    name = args.backend or cfg.backend
    if not name:
        raise LmdistillError("choose a backend with --backend or 'backend:' in the experiment file")
    store = JobStore()
    backend = make_backend(name, store, cfg.options(name))
    report = LoadReport()
    records = dataset.load(cfg.dataset_path(), report)
    workdir = Path(args.workdir) if args.workdir else Path(tempfile.mkdtemp(prefix="lmdistill-"))
    prepared = backend.prepare_dataset(cfg, records, workdir)
    loaded = f"loaded {report.summary()} from {cfg.dataset_path()}"
    out(f"{cfg.name}: {cfg.recipe} on {backend.title}, base {cfg.base_model}")
    out(f"  dataset   {loaded}")
    conv = f"{len(prepared.train)} train / {len(prepared.validation)} validation"
    if prepared.report.dropped:
        conv += (
            " (" + ", ".join(f"{n} {r}" for r, n in prepared.report.dropped.items()) + " dropped)"
        )
    out(f"  prepared  {conv}")
    for split_name, path in prepared.files.items():
        out(f"  file      {split_name}: {path}")
    if not prepared.train:
        raise LmdistillError("no usable training records after conversion")
    estimate = backend.estimate_cost(cfg, prepared)
    if estimate is not None:
        usd = f"${estimate.usd:,.2f}" if estimate.usd is not None else "n/a"
        out(f"  estimate  {usd}  ({estimate.basis})")
        if (
            cfg.max_cost_usd is not None
            and estimate.usd is not None
            and estimate.usd > cfg.max_cost_usd
        ):
            raise LmdistillError(
                f"estimate ${estimate.usd:.2f} is above max_cost_usd ${cfg.max_cost_usd:.2f}"
            )
    for w in backend.warnings():
        out(f"  warning   {w}")
    if args.dry_run:
        out("  dry run: nothing was uploaded or submitted. Would send:")
        for line in json.dumps(backend.describe_submission(cfg, prepared), indent=2).splitlines():
            out(f"    {line}")
        return 0

    job = JobRecord(
        id=store.new_id(name),
        backend=name,
        name=cfg.name,
        recipe=cfg.recipe,
        base_model=cfg.base_model,
        config_path=str(Path(args.config).resolve()),
        estimate=estimate,
        extra={"options": cfg.options(name)},
    )
    store.save(job)
    out(f"  job       {job.id}")
    job = backend.submit(cfg, prepared, job)
    if job.state.terminal or args.no_wait:
        out("")
        print_job(job)
        if not job.state.terminal:
            out(f"\nfollow it with: lmdistill train status {job.id} --watch")
        return 0 if job.state is not JobState.FAILED else 1
    return watch(backend, job, args.interval)


def watch(backend: TrainingBackend, job: JobRecord, interval: float) -> int:
    last = None
    try:
        while not job.state.terminal:
            job = backend.refresh(job)
            line = f"{job.state.value} ({job.provider_state})"
            extra = job.progress.get("last_event") or job.progress.get("trainingDetails")
            if extra:
                line += f": {extra}"
            if line != last:
                out(f"  {time.strftime('%H:%M:%S')}  {line}")
                last = line
            if not job.state.terminal:
                time.sleep(interval)
    except KeyboardInterrupt:
        out(f"\nstopped watching; the job keeps running. lmdistill train status {job.id} --watch")
        return 130
    out("")
    print_job(job)
    return 0 if job.state is JobState.SUCCEEDED else 1


def cmd_status(args: argparse.Namespace) -> int:
    store = JobStore()
    job = store.get(args.job)
    backend = backend_for_job(job, store)
    if args.watch:
        return watch(backend, job, args.interval)
    if not job.state.terminal:
        job = backend.refresh(job)
    print_job(job)
    return 0


def cmd_cancel(args: argparse.Namespace) -> int:
    store = JobStore()
    job = store.get(args.job)
    if job.state.terminal:
        out(f"{job.id} is already {job.state.value}")
        return 0
    job = backend_for_job(job, store).cancel(job)
    print_job(job)
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    opts: dict[str, Any] = {}
    if args.config:
        opts = config.load(args.config).options(args.backend)
    backend = make_backend(args.backend, JobStore(), opts)
    models = backend.list_models()
    if not models:
        out("no models")
        return 0
    out(_table([[m.id, m.detail] for m in models], ["MODEL", "DETAIL"]))
    return 0


def cmd_jobs(args: argparse.Namespace) -> int:
    jobs = JobStore().list()
    if not jobs:
        out(f"no jobs in {home() / 'jobs'}")
        return 0
    rows = [
        [
            j.id,
            j.backend,
            j.recipe,
            j.state.value,
            j.base_model,
            (j.result.model_id if j.result else ""),
        ]
        for j in jobs
    ]
    out(_table(rows, ["JOB", "BACKEND", "RECIPE", "STATE", "BASE", "MODEL"]))
    return 0


def _mark(v: bool | str) -> str:
    if isinstance(v, bool):
        return "yes" if v else "-"
    return v


def cmd_backends(args: argparse.Namespace) -> int:
    rows = []
    for name, cls in backends.REGISTRY.items():
        c = cls.capabilities
        rows.append(
            [
                name,
                _mark(c.sft),
                _mark(c.dpo),
                _mark(c.on_policy_distill),
                _mark(c.provider_distill),
                _mark(c.lora),
                _mark(c.full_weights),
                _mark(c.download_weights),
                ", ".join(cls.env_vars),
            ]
        )
    out(
        _table(
            rows,
            [
                "BACKEND",
                "SFT",
                "DPO",
                "ON-POLICY",
                "PROVIDER-DISTILL",
                "LORA",
                "FULL",
                "WEIGHTS",
                "CREDENTIALS",
            ],
        )
    )
    if args.verbose:
        out("")
        for name, cls in backends.REGISTRY.items():
            c = cls.capabilities
            out(
                f"{name}: serving {c.serving}; OpenAI-compatible {c.openai_compatible_serving}"
                + (f"; {c.notes}" if c.notes else "")
            )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    store = JobStore()
    job = store.get(args.job)
    if job.result is None and not job.state.terminal:
        job = backend_for_job(job, store).refresh(job)
    try:
        text = ultrallm.render(job, args.model_name)
    except ValueError as exc:
        raise LmdistillError(str(exc)) from exc
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        note(f"wrote {args.output}")
    else:
        sys.stdout.write(text)
    return 0


# -- dataset -------------------------------------------------------------------


def cmd_dataset_import(args: argparse.Namespace) -> int:
    report = LoadReport()
    if args.from_proxy:
        import httpx

        url = args.from_proxy.rstrip("/") + "/api/observations/export"
        resp = httpx.get(url, params={"tenant_id": args.tenant}, timeout=120.0)
        if resp.status_code >= 400:
            raise LmdistillError(f"{url} returned {resp.status_code}")
        tmp = Path(tempfile.mkdtemp(prefix="lmdistill-")) / "captures.jsonl"
        tmp.write_bytes(resp.content)
        source = tmp
    else:
        if not args.source:
            raise LmdistillError("give a captures file or --from-proxy URL")
        source = Path(args.source)
    records = dataset.load(source, report)
    if args.cluster:
        records = [r for r in records if str(r.metadata.get("cluster_id")) == args.cluster]
    if not args.keep_duplicates:
        records = dataset.dedupe(records)
    n = dataset.save(records, args.output)
    out(f"imported {report.summary()}; wrote {n} records to {args.output}")
    return 0


def cmd_dataset_generate(args: argparse.Namespace) -> int:
    from lmdistill.evaluate import ChatClient, generate

    report = LoadReport()
    prompts = dataset.load(args.prompts, report)
    key = require_env(args.api_key_env, "the teacher endpoint") if args.api_key_env else None
    client = ChatClient(args.base_url, key, provider="teacher")
    records = generate(
        client,
        args.model,
        prompts,
        logprobs=args.logprobs,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        workers=args.workers,
    )
    n = dataset.save(records, args.output)
    out(f"teacher {args.model} answered {n}/{len(prompts)} prompts; wrote {args.output}")
    return 0


def cmd_dataset_stats(args: argparse.Namespace) -> int:
    report = LoadReport()
    records = dataset.load(args.path, report)
    with_completion = sum(1 for r in records if r.completion is not None)
    with_lp = sum(1 for r in records if r.teacher and r.teacher.logprobs)
    with_pref = sum(1 for r in records if r.preference is not None)
    clusters: dict[str, int] = {}
    for r in records:
        c = str(r.metadata.get("cluster_id", "-"))
        clusters[c] = clusters.get(c, 0) + 1
    tokens = sum(dataset.record_tokens(r) for r in records)
    out(f"records          {report.summary()}")
    out(f"with completion  {with_completion}")
    out(f"teacher logprobs {with_lp}")
    out(f"preference pairs {with_pref}")
    out(f"approx tokens    {tokens:,}")
    out(f"unique prompts   {len(dataset.dedupe(records))}")
    if len(clusters) > 1 or "-" not in clusters:
        out("clusters         " + ", ".join(f"{k}: {v}" for k, v in sorted(clusters.items())))
    return 0


def cmd_dataset_convert(args: argparse.Namespace) -> int:
    raw: dict[str, Any] = {
        "name": "convert",
        "recipe": args.recipe,
        "base_model": args.base_model,
        "dataset": {
            "path": str(Path(args.path).resolve()),
            "validation_fraction": args.validation_fraction,
        },
    }
    if args.recipe == "on_policy_distill":
        raw["distill"] = {"teacher": {"model": "unused"}}
    cfg = config.parse(raw)
    backend = make_backend(args.backend, JobStore(), {})
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    prepared = backend.prepare_dataset(cfg, dataset.load(cfg.dataset_path()), out_dir)
    if not prepared.files:
        out(f"{args.backend} trains from token ids in a loop; there is no upload file to write")
        return 0
    for split_name, path in prepared.files.items():
        out(f"{split_name}: {path}")
    if prepared.report.dropped:
        out("dropped: " + ", ".join(f"{n} {r}" for r, n in prepared.report.dropped.items()))
    return 0


# -- eval ----------------------------------------------------------------------


def cmd_eval(args: argparse.Namespace) -> int:
    from lmdistill.evaluate import ChatClient, evaluate

    store = JobStore()
    job: JobRecord | None = store.get(args.job) if args.job else None
    base_url = args.base_url or (job.result.serving_base_url if job and job.result else None)
    model = args.model or (job.result.serving_model if job and job.result else None)
    if not base_url or not model:
        raise LmdistillError(
            "this job's model has no OpenAI-compatible serving endpoint recorded; "
            "pass --base-url and --model for wherever you deployed it"
        )
    key_env = args.api_key_env
    key = require_env(key_env, "the student endpoint") if key_env else None
    records: list[Record] = dataset.load(args.dataset)
    if args.limit:
        records = records[: args.limit]
    result = evaluate(
        ChatClient(base_url, key, provider="student"),
        model,
        records,
        threshold=args.threshold,
        workers=args.workers,
    )
    s = result.summary
    out(f"evaluated {model} on {s.samples} held-out prompts")
    out(
        f"  token F1     mean {s.mean_score:.3f}, pass rate {s.pass_rate:.1%} (F1 >= {args.threshold})"
    )
    em = sum(x.scores["lmdistill.exact_match"] for x in result.samples) / (s.samples or 1)
    out(f"  exact match  {em:.1%}")
    ok, reason = PromotionCriteria(
        min_samples=args.min_samples,
        min_pass_rate=args.min_pass_rate,
        min_mean_score=args.min_mean_score,
    ).check(s)
    out(f"  promotion    {'PASS' if ok else 'HOLD'}: {reason}")
    endpoint = args.lmstore_otlp or optional_env("LMDISTILL_LMSTORE_OTLP")
    if endpoint:
        attrs = {
            "lmdistill.job": job.id if job else "adhoc",
            "lmdistill.backend": job.backend if job else "",
            "lmdistill.base_model": job.base_model if job else "",
        }
        lmstore.emit(endpoint, result.samples, attrs, time.time_ns())
        out(
            f"  lmstore      sent {s.samples} spans and {2 * s.samples} lmstore.score events to {endpoint}"
        )
    return 0 if ok else 2


# -- parser ----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="lmdistill train",
        description="Train distilled students on hosted training services.",
    )
    p.add_argument("--version", action="version", version=f"lmdistill {__version__}")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("start", help="start a training run (the default command)")
    s.add_argument("--config", "-c", required=True, help="experiment YAML file")
    s.add_argument(
        "--backend", "-b", choices=list(backends.REGISTRY), help="overrides 'backend:' in the file"
    )
    s.add_argument("--dry-run", action="store_true", help="convert and plan only; no network calls")
    s.add_argument("--no-wait", action="store_true", help="return after submitting a hosted job")
    s.add_argument("--interval", type=float, default=30.0, help="seconds between status polls")
    s.add_argument("--workdir", help="where converted files go (default: a temp dir)")
    s.set_defaults(func=cmd_start)

    s = sub.add_parser("status", help="show (and refresh) a job")
    s.add_argument("job")
    s.add_argument("--watch", "-w", action="store_true")
    s.add_argument("--interval", type=float, default=30.0)
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("cancel", help="cancel a job")
    s.add_argument("job")
    s.set_defaults(func=cmd_cancel)

    s = sub.add_parser("models", help="list trainable or trained models on a backend")
    s.add_argument("--backend", "-b", required=True, choices=list(backends.REGISTRY))
    s.add_argument("--config", "-c", help="experiment file for backend_options")
    s.set_defaults(func=cmd_models)

    s = sub.add_parser(
        "export-ultrallm-config", help="print an ultrallm model_list entry for a trained job"
    )
    s.add_argument("job")
    s.add_argument(
        "--model-name", help="model_name clients will call (default: the experiment name)"
    )
    s.add_argument("--output", "-o")
    s.set_defaults(func=cmd_export)

    sub.add_parser("jobs", help="list local job records").set_defaults(func=cmd_jobs)
    s = sub.add_parser("backends", help="show the backend capability matrix")
    s.set_defaults(func=cmd_backends)

    d = sub.add_parser("dataset", help="build canonical datasets").add_subparsers(
        dest="dataset_command", required=True
    )
    s = d.add_parser(
        "import", help="captures (lmdistill export) or OpenAI chat JSONL -> canonical JSONL"
    )
    s.add_argument("source", nargs="?")
    s.add_argument(
        "--from-proxy", help="read straight from a running proxy, e.g. http://127.0.0.1:8000"
    )
    s.add_argument("--tenant", default="default")
    s.add_argument("--cluster", help="keep one discovered cluster")
    s.add_argument("--keep-duplicates", action="store_true")
    s.add_argument("--output", "-o", required=True)
    s.set_defaults(func=cmd_dataset_import)

    s = d.add_parser(
        "generate", help="answer prompts with a teacher on any OpenAI-compatible endpoint"
    )
    s.add_argument("--prompts", required=True, help="JSONL of prompts (messages, or prompt fields)")
    s.add_argument("--base-url", required=True, help="e.g. https://api.openai.com/v1")
    s.add_argument("--model", required=True)
    s.add_argument("--api-key-env", help="environment variable holding the key")
    s.add_argument("--logprobs", action="store_true", help="also record teacher token logprobs")
    s.add_argument("--max-tokens", type=int)
    s.add_argument("--temperature", type=float)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--output", "-o", required=True)
    s.set_defaults(func=cmd_dataset_generate)

    s = d.add_parser("stats", help="summarise a dataset")
    s.add_argument("path")
    s.set_defaults(func=cmd_dataset_stats)

    s = d.add_parser("convert", help="write a backend's upload files without submitting")
    s.add_argument("path")
    s.add_argument("--backend", "-b", required=True, choices=list(backends.REGISTRY))
    s.add_argument("--recipe", default="sft", choices=["sft", "dpo"])
    s.add_argument("--base-model", required=True)
    s.add_argument("--validation-fraction", type=float, default=0.0)
    s.add_argument("--output", "-o", required=True, help="output directory")
    s.set_defaults(func=cmd_dataset_convert)

    s = sub.add_parser("eval", help="score a trained student on held-out prompts")
    s.add_argument("job", nargs="?", help="job id (optional if --base-url and --model are given)")
    s.add_argument("--dataset", required=True, help="held-out canonical JSONL with teacher answers")
    s.add_argument("--base-url", help="OpenAI-compatible endpoint serving the student")
    s.add_argument("--model", help="model name at that endpoint")
    s.add_argument("--api-key-env")
    s.add_argument("--threshold", type=float, default=0.5, help="token-F1 pass threshold")
    s.add_argument("--min-samples", type=int, default=50)
    s.add_argument("--min-pass-rate", type=float, default=0.9)
    s.add_argument("--min-mean-score", type=float, default=0.8)
    s.add_argument("--limit", type=int)
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--lmstore-otlp", help="LMStore OTLP/HTTP endpoint, e.g. http://127.0.0.1:4318")
    s.set_defaults(func=cmd_eval)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # `lmdistill train --backend x --config y` means `start`.
    first = next((a for a in argv if a not in ("-v", "--verbose")), None)
    if (
        first is not None
        and first not in SUBCOMMANDS
        and first not in ("-h", "--help", "--version")
    ):
        idx = argv.index(first)
        argv.insert(idx, "start")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    install_redaction()
    try:
        return int(args.func(args))
    except LmdistillError as exc:
        note(f"error: {exc}")
        return 1
    except KeyboardInterrupt:
        note("interrupted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
