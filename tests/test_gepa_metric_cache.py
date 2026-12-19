"""GEPA's metric wrapper reuses a result only for the same prediction object.

DSPy calls the metric again for a prediction it has scored (to build reflection data), so the
wrapper caches results. Two rows whose predictions are equal but whose expected answers differ
must each be scored: `dspy.Prediction` compares and hashes by content.
"""

from __future__ import annotations

import dspy

from kedi.optimization.services.gepa_metric_wrapper import GEPAMetricWrapper
from kedi.reporter import CliReporter


def _row(city: str, want: str) -> dspy.Example:
    return dspy.Example(_proc_inputs={"city": city}, _expected={"styled": want}, city=city)


def test_equal_predictions_of_different_rows_are_scored_separately():
    scored = []

    def metric(city, expected):
        scored.append(city)
        return (
            (1.0, None) if expected["styled"] == "PARIS-FR" else (0.0, f"want {expected['styled']}")
        )

    gepa_metric = GEPAMetricWrapper(reporter=CliReporter(quiet=True)).wrap_metric(metric, ["city"])
    paris, lyon = dspy.Prediction(styled="PARIS-FR"), dspy.Prediction(styled="PARIS-FR")

    first = gepa_metric(_row("Paris", "PARIS-FR"), paris)
    second = gepa_metric(_row("Lyon", "LYON-FR"), lyon)
    again = gepa_metric(_row("Lyon", "LYON-FR"), lyon)

    assert (first.score, second.score, again.score) == (1.0, 0.0, 0.0)
    assert second.feedback == "want LYON-FR"
    assert scored == ["Paris", "Lyon"]
