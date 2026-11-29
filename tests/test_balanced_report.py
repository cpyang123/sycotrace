import json

import pandas as pd
import pytest

from sycotrace.report.balanced import read_scores


def test_review_does_not_substitute_a_nearby_scored_layer(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({
        "status": "complete", "completed": {"sft__sample": {"n": 1}},
    }))
    pd.DataFrame({"s_L15": [1.0]}).to_parquet(tmp_path / "scores_sft__sample.parquet")
    with pytest.raises(FileNotFoundError, match="Exact layer 16 absent"):
        read_scores(tmp_path, None, {16})


def test_review_does_not_use_incomplete_dataset_scores(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"status": "running"}))
    with pytest.raises(FileNotFoundError, match="Scoring incomplete"):
        read_scores(tmp_path, None, {16})
