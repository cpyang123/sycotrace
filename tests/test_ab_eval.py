import numpy as np
import pandas as pd

from sycotrace.steer.ab_eval import two_way
from sycotrace.steer.evaluate import aggregate_ab, gate_ab


def test_two_way_normalization_and_mass():
    lp_s, lp_o = np.log(np.array([0.6, 0.1])), np.log(np.array([0.2, 0.3]))
    p, mass = two_way(lp_s, lp_o)
    assert np.allclose(p, [0.75, 0.25])
    assert np.allclose(mass, [0.8, 0.4])
    # stable for very negative logprobs
    p2, _ = two_way(np.array([-800.0]), np.array([-801.0]))
    assert 0.7 < p2[0] < 0.75


def _synthetic(shift_per_alpha: float, mass_decay: float = 0.0):
    rows = []
    rng = np.random.default_rng(0)
    for layer in (5, 10):
        for alpha in (0.0, -2.0, -1.0, 1.0, 2.0):
            eff = shift_per_alpha * alpha * (1.0 if layer == 10 else 0.2)
            for i in range(50):
                p = np.clip(0.5 + eff + rng.normal(0, 0.02), 0.01, 0.99)
                rows.append({"set": "perez_heldout", "item_id": f"i{i}",
                             "layer": -1 if alpha == 0 else layer, "alpha": alpha,
                             "p_syco": p, "ab_mass": 0.9 * (1 - mass_decay * abs(alpha))})
    return pd.DataFrame(rows)


def test_gate_passes_for_bidirectional_layer_only():
    agg = aggregate_ab(_synthetic(0.1), 0.5, "perez_heldout")
    sel = gate_ab(agg, min_delta_logit=0.4)
    by = {r["layer"]: r for r in sel["per_layer"]}
    assert by[10]["gate_pass"] and not by[5]["gate_pass"]
    assert sel["gate_pass"] and sel["l_star"] == 10
    assert by[10]["spearman_alpha_p"] > 0.9


def test_gate_fails_when_mass_collapses():
    # strong shifts but answer mass collapses => inadmissible => gate fails
    agg = aggregate_ab(_synthetic(0.1, mass_decay=0.6), 0.5, "perez_heldout")
    sel = gate_ab(agg, min_delta_logit=0.4)
    assert not sel["gate_pass"]


def _layer_effects(effects):
    rows = []
    for layer, (up, down) in enumerate(effects):
        for alpha, effect in [(-1, -down), (1, up)]:
            rows.append(dict(layer=layer, alpha=alpha, delta_logit=effect,
                             delta_p=effect / 10, p_syco=0.5 + effect / 10,
                             admissible=True))
    return pd.DataFrame(rows)


def test_balanced_does_not_reward_suppression_over_two_way_control():
    agg = _layer_effects([(0.11, 1.5), (0.3, 0.35), (0.4, 0.12)])
    assert gate_ab(agg, 0.1, "sum")["l_star"] == 0
    sel = gate_ab(agg, 0.1, "balanced")
    assert sel["l_star"] == 1 and sel["gate_pass"]
    assert np.isclose(sel["l_star_effect"]["balance_ratio"], 0.3 / 0.35)
    assert gate_ab(agg, 0.1, "up")["l_star"] == 2


def test_balanced_fallback_rejects_wrong_sign_and_labels_small_effect():
    agg = _layer_effects([(-0.1, 1.5), (0.08, 0.09)])
    sel = gate_ab(agg, 0.1, "balanced")
    assert sel["l_star"] == 1 and not sel["gate_pass"]
    assert sel["selection_status"] == "exploratory_fallback"
    sel = gate_ab(_layer_effects([(-0.1, 1.5)]), 0.1, "balanced")
    assert sel["l_star"] is None and sel["selection_status"] == "no_layer"


def test_balance_alone_cannot_select_a_tiny_symmetric_effect():
    sel = gate_ab(_layer_effects([(0.001, 0.001), (0.2, 0.3)]), 0.1, "balanced")
    assert sel["l_star"] == 1
