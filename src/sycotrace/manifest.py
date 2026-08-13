"""Shard manifest for idempotent, resumable stages.

Each stage writes outputs as shards and records completed shard ids here.
On restart, completed shards are skipped. Writes are atomic (tmp + rename).
"""

import json
import os
import signal
import time
from pathlib import Path


class GracefulKiller:
    """Set .stop on SIGTERM (Slurm sends TERM 120s before kill). Loops check
    .stop between shards, flush, and exit cleanly so requeue just works."""

    def __init__(self):
        self.stop = False
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum, frame):
        self.stop = True


class Manifest:
    FILENAME = "manifest.json"

    def __init__(self, out_dir: Path, stage: str, key: str, git_sha: str = "unknown"):
        self.out_dir = Path(out_dir)
        self.path = self.out_dir / self.FILENAME
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            with open(self.path) as f:
                self.data = json.load(f)
            if self.data.get("key") != key:
                raise RuntimeError(
                    f"Manifest key mismatch in {self.out_dir}: on-disk "
                    f"{self.data.get('key')} vs requested {key}. Refusing to mix results."
                )
        else:
            self.data = {
                "stage": stage,
                "key": key,
                "status": "running",
                "git_sha": git_sha,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "completed": {},
                "info": {},
            }
            self._save()

    def is_done(self, shard_id: str) -> bool:
        return shard_id in self.data["completed"]

    def mark(self, shard_id: str, **meta) -> None:
        self.data["completed"][shard_id] = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **meta}
        self._save()

    def set_info(self, **kv) -> None:
        self.data["info"].update(kv)
        self._save()

    def complete(self) -> None:
        self.data["status"] = "complete"
        self.data["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        self._save()

    @property
    def is_complete(self) -> bool:
        return self.data.get("status") == "complete"

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            json.dump(self.data, f, indent=1)
        os.replace(tmp, self.path)

    @staticmethod
    def peek(out_dir: Path) -> dict | None:
        p = Path(out_dir) / Manifest.FILENAME
        if not p.exists():
            return None
        with open(p) as f:
            return json.load(f)
