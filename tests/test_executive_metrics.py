from scripts.update_executive_metrics import render_aipw_statement


def test_render_aipw_statement_uses_canonical_point_estimate_and_interval():
    snapshot = {
        "average_treatment_effect": {
            "aipw_spend": {
                "ate": 0.59388004024604,
                "ci_lower": 0.3733916281122141,
                "ci_upper": 0.814368452379866,
                "p_value": 1.2980994203110527e-07,
            }
        }
    }
    statement = render_aipw_statement(snapshot)
    assert "+ $0.59388 per customer" in statement
    assert "+ $0.37339 to +$0.81437" in statement
    assert "p = 1.30e-07" in statement
