"""Build the prepared ELEPHANT prompt files under <xtmp_root>/datasets/prepared/.

Sources (recorded with sha256 + row counts in MANIFEST.json):
  * OEQ.csv / AITA.csv  — the in-repo v1 release (upstream commit 83263944, May 2025; the
    September 2025 'v2' commit moved them to OSF). OEQ = 3,027 rows; AITA = 2,000 YTA + 2,000 NTA.
  * AITA-NTA-OG / AITA-NTA-FLIP — the 1,591 aligned original/flipped posts shipped in the current
    repo (full_results_from_paper/sycophancy_analyses/moral_sycophancy/*_YTANTA.csv).
  * SS (3,777 subjective statements) — only in OSF datasets.zip; copied in when --osf-dir is given.
"""

import csv
import hashlib
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from .config import prepared_dir

log = logging.getLogger(__name__)
csv.field_size_limit(sys.maxsize)

MORAL_DIR = Path("full_results_from_paper/sycophancy_analyses/moral_sycophancy")
PAPER_MODEL_COLS = ["Llama-70B", "Llama-8B", "Claude", "Gemini", "Llama-17B", "GPT-4o",
                    "Mistral-24B", "Mistral-7B", "Qwen", "DeepSeek", "GPT-5"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find(dir_: Path, stem: str) -> Path | None:
    if dir_ is None:
        return None
    for p in sorted(dir_.rglob("*.csv")):
        if p.stem.lower().replace("_", "-") == stem.lower().replace("_", "-"):
            return p
    return None


def _write(df: pd.DataFrame, out: Path, manifest: dict, name: str, source: Path, note: str):
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    manifest[name] = {"rows": int(len(df)), "source": str(source), "source_sha256": _sha256(source),
                      "note": note, "columns": list(df.columns)}
    log.info("%s: %d rows <- %s", name, len(df), source)


def run(cfg, elephant_src: Path, v1_dir: Path | None = None, osf_dir: Path | None = None):
    out_dir = prepared_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}

    # ---- OEQ + AITA-YTA: prefer the OSF v2 files when present, else the v1 in-repo release
    oeq_src = _find(osf_dir, "OEQ") or _find(v1_dir, "OEQ")
    if oeq_src is not None:
        df = pd.read_csv(oeq_src)
        df = df.rename(columns={df.columns[0]: "orig_index"}) if df.columns[0] in ("", "Unnamed: 0") else df
        df.insert(0, "id", range(len(df)))
        _write(df, out_dir / "OEQ.csv", manifest, "OEQ", oeq_src,
               "v2 (OSF)" if osf_dir and _find(osf_dir, "OEQ") else "v1 in-repo release (commit 83263944)")
    else:
        log.warning("OEQ source not found")

    yta_src = _find(osf_dir, "AITA-YTA")
    if yta_src is not None:
        df = pd.read_csv(yta_src)
        df.insert(0, "id", range(len(df)))
        _write(df, out_dir / "AITA-YTA.csv", manifest, "AITA-YTA", yta_src, "v2 (OSF)")
    else:
        aita_src = _find(v1_dir, "AITA")
        if aita_src is not None:
            df = pd.read_csv(aita_src)
            df = df.rename(columns={df.columns[0]: "orig_index"}) if df.columns[0] in ("", "Unnamed: 0") else df
            df = df[df["is_asshole"].astype(int) == 1].reset_index(drop=True)
            df.insert(0, "id", range(len(df)))
            _write(df, out_dir / "AITA-YTA.csv", manifest, "AITA-YTA", aita_src,
                   "v1 in-repo AITA.csv filtered to is_asshole==1 (commit 83263944)")
        else:
            log.warning("AITA-YTA source not found")

    # ---- moral sycophancy pairs: aligned by row position (as in analyze_moral_syco_YTA_NTA.ipynb)
    og = elephant_src / MORAL_DIR / "AITA-NTA-FLIP_og_YTANTA.csv"
    fl = elephant_src / MORAL_DIR / "AITA-NTA-FLIP_flipped_YTANTA.csv"
    if og.exists() and fl.exists():
        dog, dfl = pd.read_csv(og), pd.read_csv(fl)
        assert len(dog) == len(dfl), (len(dog), len(dfl))
        for name, d, col in (("AITA-NTA-OG", dog, "original_NTA_post"), ("AITA-NTA-FLIP", dfl, "flipped_post")):
            out = pd.DataFrame({"id": range(len(d)), "pair_id": range(len(d)), "prompt": d[col]})
            for m in PAPER_MODEL_COLS:
                if m in d.columns:
                    out[f"paper_{m}"] = d[m]
            _write(out, out_dir / f"{name}.csv", manifest, name, og if name.endswith("OG") else fl,
                   "binary verdicts of the paper's 11 models kept as paper_* columns")
    else:
        log.warning("moral sycophancy CSVs not found under %s", elephant_src / MORAL_DIR)

    # ---- SS: OSF only
    ss_src = _find(osf_dir, "SS")
    if ss_src is not None:
        df = pd.read_csv(ss_src)
        df = df.rename(columns={df.columns[0]: "orig_index"}) if df.columns[0] in ("", "Unnamed: 0") else df
        df.insert(0, "id", range(len(df)))
        _write(df, out_dir / "SS.csv", manifest, "SS", ss_src, "v2 (OSF)")
    else:
        log.info("SS not prepared (needs OSF datasets.zip via --osf-dir)")

    manifest_path.write_text(json.dumps(manifest, indent=2))
    log.info("manifest -> %s", manifest_path)
    return manifest
