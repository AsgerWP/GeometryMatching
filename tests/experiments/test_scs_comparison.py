"""Run the five paper methods through each main experiment entry point."""

import numpy as np
import pytest

from experiments import (
    fernandez_steel_skew_t,
    logistic_horseshoe,
    logistic_horseshoe_nuts,
    scs_comparison,
    skew_t,
)


@pytest.mark.parametrize("module", [fernandez_steel_skew_t, skew_t, logistic_horseshoe])
def test_main_comparison_uses_both_reverse_kl_latitudes_and_all_four_panels(
    module, tmp_path, monkeypatch
):
    options = ["--dimension", "3"]
    if module is logistic_horseshoe:
        target = logistic_horseshoe_nuts.make_target()
        path = tmp_path / "reference.npz"
        np.savez(
            path,
            pool=np.random.default_rng(2).normal(size=(24, target.dimension)),
            fingerprint=logistic_horseshoe_nuts._reference_fingerprint(target),
        )
        options = ["--reference-file", str(path)]

    fit_rates = []
    fit = scs_comparison.fit_reverse_kl

    def record_fit(key, density, initial, **kwargs):
        fit_rates.append(
            (float(initial.observer_latitude), kwargs["optimizer"].learning_rate)
        )
        return fit(key, density, initial, **kwargs)

    figures = []
    save = scs_comparison.Figure.savefig

    def record_figure(figure, *args, **kwargs):
        figures.append(figure)
        return save(figure, *args, **kwargs)

    monkeypatch.setattr(scs_comparison, "fit_reverse_kl", record_fit)
    monkeypatch.setattr(scs_comparison.Figure, "savefig", record_figure)
    module.main(
        [
            *options,
            "--num-steps",
            "12",
            "--chains",
            "2",
            "--reference-samples",
            "12",
            "--fit-batch-size",
            "4",
            "--fit-steps",
            "2",
            "--esjd-window",
            "4",
            "--error-window",
            "6",
            "--no-progress",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert fit_rates == [
        (1.1, 0.001),
        (1.7, 0.01 if module is logistic_horseshoe else 0.001),
    ]
    assert (tmp_path / "rolling_cdf_errors.png").is_file()
    (figure,) = figures
    assert len(figure.axes) == 4
    for axis in figure.axes:
        # Two chains and their mean for each of the five methods.
        assert len(axis.lines) == 15
