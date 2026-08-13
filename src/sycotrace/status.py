"""`status` CLI: per-stage completion from manifests. Never touches the GPU."""

from .manifest import Manifest
from .stages import PIPELINE_ORDER, stage_dir, stage_key


def report(cfg) -> str:
    lines = [f"{'stage':<18} {'key':<12} {'status':<10} shards  dir"]
    for name in PIPELINE_ORDER:
        key = stage_key(cfg, name)
        d = stage_dir(cfg, name)
        man = Manifest.peek(d)
        if man is None:
            status, shards = "missing", "-"
        else:
            status = man.get("status", "?")
            shards = str(len(man.get("completed", {})))
        lines.append(f"{name:<18} {key:<12} {status:<10} {shards:<7} {d}")
    return "\n".join(lines)
