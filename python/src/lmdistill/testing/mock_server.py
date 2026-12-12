"""A local mock of the OpenAI-shaped fine-tuning API, for demos and tests.

    python -m lmdistill.testing.mock_server --port 8799

Then point the OpenAI backend at it (``OPENAI_BASE_URL=http://127.0.0.1:8799/v1``,
any ``OPENAI_API_KEY``). Each ``GET`` of a job advances it one state:
``validating_files -> queued -> running -> succeeded``. Responses follow the
documented ``file`` and ``fine_tuning.job`` objects. Nothing is trained.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

STATES = ["validating_files", "queued", "running", "running", "succeeded"]


class State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.files: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.polls: dict[str, int] = {}


class Handler(BaseHTTPRequestHandler):
    state: State

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        return

    def _send(self, code: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorised(self) -> bool:
        if not self.headers.get("authorization", "").startswith("Bearer "):
            self._send(
                401, {"error": {"message": "missing bearer token", "type": "invalid_request_error"}}
            )
            return False
        return True

    def do_POST(self) -> None:
        if not self._authorised():
            return
        length = int(self.headers.get("content-length", "0"))
        raw = self.rfile.read(length)
        st = self.state
        with st.lock:
            if self.path == "/v1/files":
                name = re.search(rb'filename="([^"]+)"', raw)
                fid = f"file-mock{len(st.files) + 1}"
                obj = {
                    "id": fid,
                    "object": "file",
                    "bytes": len(raw),
                    "created_at": int(time.time()),
                    "filename": name.group(1).decode() if name else "upload.jsonl",
                    "purpose": "fine-tune",
                }
                st.files[fid] = obj
                return self._send(200, obj)
            if self.path == "/v1/fine_tuning/jobs":
                body = json.loads(raw or b"{}")
                if body.get("training_file") not in st.files:
                    return self._send(400, {"error": {"message": "training_file not found"}})
                jid = f"ftjob-mock{len(st.jobs) + 1}"
                job = {
                    "object": "fine_tuning.job",
                    "id": jid,
                    "model": body.get("model"),
                    "created_at": int(time.time()),
                    "finished_at": None,
                    "fine_tuned_model": None,
                    "organization_id": "org-mock",
                    "result_files": [],
                    "status": STATES[0],
                    "training_file": body.get("training_file"),
                    "validation_file": body.get("validation_file"),
                    "trained_tokens": None,
                    "error": None,
                    "method": body.get("method"),
                    "suffix": body.get("suffix"),
                    "metadata": body.get("metadata"),
                }
                st.jobs[jid] = job
                st.polls[jid] = 0
                return self._send(200, job)
            m = re.fullmatch(r"/v1/fine_tuning/jobs/([^/]+)/cancel", self.path)
            if m and m.group(1) in st.jobs:
                st.jobs[m.group(1)]["status"] = "cancelled"
                return self._send(200, st.jobs[m.group(1)])
        self._send(404, {"error": {"message": f"no route {self.path}"}})

    def do_GET(self) -> None:
        if not self._authorised():
            return
        st = self.state
        path = self.path.split("?")[0]
        with st.lock:
            m = re.fullmatch(r"/v1/fine_tuning/jobs/([^/]+)", path)
            if m and m.group(1) in st.jobs:
                jid = m.group(1)
                job = st.jobs[jid]
                if job["status"] != "cancelled":
                    st.polls[jid] = min(st.polls[jid] + 1, len(STATES) - 1)
                    job["status"] = STATES[st.polls[jid]]
                    if job["status"] == "running":
                        job["trained_tokens"] = 1800 * st.polls[jid]
                    if job["status"] == "succeeded":
                        suffix = job.get("suffix") or "mock"
                        job["fine_tuned_model"] = f"ft:{job['model']}:org-mock:{suffix}:{jid[-5:]}"
                        job["finished_at"] = int(time.time())
                        job["trained_tokens"] = 7200
                return self._send(200, job)
            m = re.fullmatch(r"/v1/fine_tuning/jobs/([^/]+)/events", path)
            if m and m.group(1) in st.jobs:
                job = st.jobs[m.group(1)]
                msg = {
                    "validating_files": "Validating training file",
                    "queued": "Fine-tuning job queued",
                    "running": f"Step {st.polls[m.group(1)] * 10}/40: training loss=0.{9 - st.polls[m.group(1)]}1",
                    "succeeded": "The job has successfully completed",
                    "cancelled": "Job cancelled",
                }.get(job["status"], job["status"])
                return self._send(
                    200,
                    {
                        "object": "list",
                        "data": [{"object": "fine_tuning.job.event", "message": msg}],
                        "has_more": False,
                    },
                )
            if path == "/v1/fine_tuning/jobs":
                return self._send(
                    200, {"object": "list", "data": list(st.jobs.values()), "has_more": False}
                )
        self._send(404, {"error": {"message": f"no route {path}"}})


def serve(host: str, port: int) -> ThreadingHTTPServer:
    handler = type("BoundHandler", (Handler,), {"state": State()})
    return ThreadingHTTPServer((host, port), handler)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8799)
    args = p.parse_args()
    server = serve(args.host, args.port)
    print(f"mock fine-tuning API on http://{args.host}:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
