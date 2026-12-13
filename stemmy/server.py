"""Local web UI: upload a track, watch progress, mix the stems in the browser."""

from __future__ import annotations

import argparse
import io
import json
import os
import queue
import shutil
import threading
import uuid
import webbrowser
import zipfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from .separate import safe_name

STATIC = Path(__file__).parent / "static"


class Worker:
    """Runs one separation at a time (a single GPU) on a background thread."""

    def __init__(self, out_dir: Path, device: str):
        self.out_dir = out_dir
        self.device = device
        self.jobs: dict[str, dict] = {}
        self.q: queue.Queue[str] = queue.Queue()
        self._sep = None
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, upload_path: Path, title: str, overlap: int) -> dict:
        jid = uuid.uuid4().hex[:12]
        self.jobs[jid] = {"id": jid, "title": title, "status": "queued", "progress": 0.0,
                          "message": "queued", "track": None, "error": None,
                          "_path": str(upload_path), "_overlap": overlap}
        self.q.put(jid)
        return self.public(jid)

    def public(self, jid: str) -> dict:
        return {k: v for k, v in self.jobs[jid].items() if not k.startswith("_")}

    def _loop(self):
        while True:
            jid = self.q.get()
            job = self.jobs[jid]
            try:
                job.update(status="running", message="loading model")
                if self._sep is None:
                    from .separate import Separator
                    self._sep = Separator(device=self.device, log=lambda m: job.update(message=m))

                def progress(frac, msg):
                    job.update(progress=round(frac, 4), message=msg)

                folder = self._sep.separate_file(job["_path"], self.out_dir, overlap=job["_overlap"],
                                                 progress=progress, name=job["title"])
                job.update(status="done", progress=1.0, message=f"done on {self._sep.device_label}",
                           track=folder.name)
            except Exception as e:  # noqa: BLE001
                job.update(status="error", error=f"{type(e).__name__}: {e}", message="failed")
            finally:
                Path(job["_path"]).unlink(missing_ok=True)


def create_app(out_dir: Path, device: str = "auto") -> FastAPI:
    out_dir.mkdir(parents=True, exist_ok=True)
    uploads = out_dir / ".uploads"
    uploads.mkdir(exist_ok=True)
    worker = Worker(out_dir, device)
    app = FastAPI(title="Stemmy")

    def track_dir(track: str) -> Path:
        d = (out_dir / track).resolve()
        if d.parent != out_dir.resolve() or not (d / "meta.json").exists():
            raise HTTPException(404, "track not found")
        return d

    @app.post("/api/jobs")
    async def create_job(file: UploadFile = File(...), overlap: int = Form(2)):
        if overlap not in (2, 4):
            raise HTTPException(400, "overlap must be 2 or 4")
        name = Path(file.filename or "track").name
        dest = uploads / f"{uuid.uuid4().hex}{Path(name).suffix}"
        with open(dest, "wb") as f:
            shutil.copyfileobj(file.file, f)
        return worker.submit(dest, safe_name(Path(name).stem), overlap)

    @app.get("/api/jobs")
    def list_jobs():
        return [worker.public(j) for j in worker.jobs]

    @app.get("/api/jobs/{jid}")
    def get_job(jid: str):
        if jid not in worker.jobs:
            raise HTTPException(404)
        return worker.public(jid)

    @app.get("/api/tracks")
    def list_tracks():
        items = []
        for d in out_dir.iterdir():
            meta = d / "meta.json"
            if d.is_dir() and meta.exists():
                m = json.loads(meta.read_text(encoding="utf-8"))
                items.append({"id": d.name, "title": m.get("title", d.name), "duration": m.get("duration"),
                              "mtime": meta.stat().st_mtime})
        return sorted(items, key=lambda x: -x["mtime"])

    @app.get("/api/tracks/{track}")
    def get_track(track: str):
        return json.loads((track_dir(track) / "meta.json").read_text(encoding="utf-8"))

    @app.get("/api/tracks/{track}/stems/{stem}.wav")
    def get_stem(track: str, stem: str):
        f = track_dir(track) / f"{safe_name(stem)}.wav"
        if not f.exists():
            raise HTTPException(404)
        return FileResponse(f, media_type="audio/wav")

    @app.get("/api/tracks/{track}/zip")
    def zip_track(track: str):
        d = track_dir(track)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(d.glob("*.wav")):
                z.write(f, f"{d.name}/{f.name}")
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": f'attachment; filename="{d.name}.zip"'})

    @app.post("/api/tracks/{track}/open")
    def open_folder(track: str):
        d = track_dir(track)
        if hasattr(os, "startfile"):
            os.startfile(d)  # noqa: S606 - local desktop convenience
        return {"path": str(d)}

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    p = argparse.ArgumentParser(prog="stemmy-ui", description="Stemmy web UI")
    p.add_argument("-o", "--output", type=Path, default=Path("output"))
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "dml", "cuda"])
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args(argv)

    app = create_app(args.output.resolve(), args.device)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Stemmy running at {url}  (stems saved to {args.output.resolve()})")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
