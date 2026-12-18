import numpy as np
import pytest
from dataclasses import replace

from deep_learning.config import get_tft_config
from deep_learning.training import metrics as metrics_module
from deep_learning.training.reproducibility import configure_tft_reproducibility
from deep_learning.training.trainer import (
    _compute_test_metrics_from_quantiles,
    _log_weekly_alignment_sample,
    _predict_quantiles_to_np,
    _require_promotable_metrics,
    _runtime_environment_metadata,
)


def _prediction_fixture(n: int = 12):
    actual = np.array(
        [[0.01, 0.005, -0.002, 0.003, 0.004] if i % 2 == 0 else [-0.01, -0.005, 0.002, -0.003, -0.004] for i in range(n)],
        dtype=float,
    )
    pred = np.zeros((n, 5, 7), dtype=float)
    offsets = np.array([-0.02, -0.01, -0.005, 0.0, 0.005, 0.01, 0.02])
    for q_idx, offset in enumerate(offsets):
        pred[:, :, q_idx] = actual + offset
    return actual, pred


class _DummyModel:
    def __init__(self, prediction):
        self.prediction = prediction
        self.mode = None

    def predict(self, _dataloader, mode=None):
        self.mode = mode
        return self.prediction


def test_quantile_prediction_helper_requires_quantile_mode():
    cfg = get_tft_config()
    _actual, pred = _prediction_fixture()
    model = _DummyModel(pred)

    out = _predict_quantiles_to_np(model, dataloader=object(), cfg=cfg)

    assert model.mode == "quantiles"
    assert out.shape == pred.shape


def test_compute_test_metrics_from_quantiles_emits_t1_and_weekly_metrics():
    cfg = get_tft_config()
    actual, pred = _prediction_fixture()

    metrics = _compute_test_metrics_from_quantiles(actual, pred, cfg)

    assert metrics["directional_accuracy"] == 1.0
    assert metrics["quantile_crossing_rate"] == 0.0
    assert metrics["weekly_directional_accuracy"] == 1.0
    assert metrics["weekly_quantile_crossing_rate"] == 0.0
    assert metrics["weekly_sample_count"] == len(actual)


def test_compute_test_metrics_from_quantiles_uses_shared_evaluator(monkeypatch, caplog):
    caplog.set_level("INFO")
    cfg = get_tft_config()
    cfg = replace(cfg, weekly_loss=replace(cfg.weekly_loss, weekly_median_cap=0.08))
    actual, pred = _prediction_fixture()
    calls = []
    real_evaluator = metrics_module.evaluate_quantile_predictions

    def spy_evaluator(y_actual_path, pred_np, *, quantiles, horizon, weekly_median_cap=None):
        calls.append(
            (
                y_actual_path.shape,
                pred_np.shape,
                tuple(quantiles),
                horizon,
                weekly_median_cap,
            )
        )
        return real_evaluator(
            y_actual_path,
            pred_np,
            quantiles=quantiles,
            horizon=horizon,
            weekly_median_cap=weekly_median_cap,
        )

    monkeypatch.setattr(metrics_module, "evaluate_quantile_predictions", spy_evaluator)

    metrics = _compute_test_metrics_from_quantiles(actual, pred, cfg)

    assert calls == [
        (
            actual.shape,
            pred.shape,
            tuple(cfg.model.quantiles),
            cfg.forecast.primary_horizon_days,
            0.08,
        )
    ]
    assert "weekly_magnitude_ratio" in metrics
    assert "weekly_mae_vs_naive_zero" in metrics
    assert "WEEKLY ALIGNMENT SAMPLE:" in caplog.text


def test_log_weekly_alignment_sample_emits_first_rows(caplog):
    caplog.set_level("INFO")
    cfg = get_tft_config()
    actual, pred = _prediction_fixture(n=3)

    _log_weekly_alignment_sample(actual, pred, cfg, max_rows=2)

    assert "WEEKLY ALIGNMENT SAMPLE:" in caplog.text
    assert "sample=0" in caplog.text
    assert "actual_weekly=" in caplog.text
    assert "pred_weekly=" in caplog.text
    assert "actual_sign=" in caplog.text
    assert "pred_sign=" in caplog.text
    assert "sample=2" not in caplog.text


@pytest.mark.parametrize(
    ("bad_prediction", "message"),
    [
        (np.zeros((8, 7)), "Expected quantile prediction tensor"),
        (np.zeros((8, 4, 7)), "Prediction horizon too short"),
        (np.zeros((8, 5, 6)), "Quantile dim mismatch"),
    ],
)
def test_quantile_prediction_shape_guard_rejects_invalid_outputs(bad_prediction, message):
    cfg = get_tft_config()
    model = _DummyModel(bad_prediction)

    with pytest.raises(RuntimeError, match=message):
        _predict_quantiles_to_np(model, dataloader=object(), cfg=cfg)


def test_required_promotable_metrics_guard_blocks_incomplete_metadata():
    with pytest.raises(RuntimeError, match="Required TFT promotion metrics missing"):
        _require_promotable_metrics({"directional_accuracy": 0.55})


def test_runtime_environment_metadata_records_reproducibility_state():
    configure_tft_reproducibility()
    metadata = _runtime_environment_metadata()

    assert "packages" in metadata
    assert set(metadata["process_controls"]) == {
        "PYTHONHASHSEED",
        "CUBLAS_WORKSPACE_CONFIG",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "TOKENIZERS_PARALLELISM",
    }
    assert metadata["torch_runtime"] is not None
    assert metadata["torch_runtime"]["num_threads"] >= 1
    assert metadata["torch_runtime"]["deterministic_algorithms"] is True


def test_filter_ensemble_members_avoids_overpruning_and_preserves_top2_fallback():
    from deep_learning.training.trainer import _filter_ensemble_members

    # On ~19 validation weeks, realistic mae=1.02 and sample val_mean=0.004 should pass together
    healthy = [
        {"seed": 42, "path": "a.ckpt", "val_loss": 1.00, "val_mae_vs_naive": 1.02, "val_pred_mean": 0.004, "train_pred_mean": 0.002},
        {"seed": 137, "path": "b.ckpt", "val_loss": 1.04, "val_mae_vs_naive": 1.03, "val_pred_mean": -0.005, "train_pred_mean": -0.003},
        {"seed": 256, "path": "c.ckpt", "val_loss": 1.35, "val_mae_vs_naive": 1.15, "val_pred_mean": 0.025, "train_pred_mean": 0.015},
    ]
    accepted, _ = _filter_ensemble_members(healthy)
    assert [m["seed"] for m in accepted] == [42, 137]

    # When all 3 exceed strict bounds modestly, fallback preserves top-2 finite seeds instead of 1 noisy seed
    borderline = [
        {"seed": 42, "path": "a.ckpt", "val_loss": 1.00, "val_mae_vs_naive": 1.08, "val_pred_mean": 0.008, "train_pred_mean": 0.004},
        {"seed": 137, "path": "b.ckpt", "val_loss": 1.02, "val_mae_vs_naive": 1.09, "val_pred_mean": 0.009, "train_pred_mean": 0.004},
        {"seed": 256, "path": "c.ckpt", "val_loss": 1.50, "val_mae_vs_naive": 1.30, "val_pred_mean": 0.050, "train_pred_mean": 0.020},
    ]
    fb_acc, _ = _filter_ensemble_members(borderline)
    assert [m["seed"] for m in fb_acc] == [42, 137]


def test_hybrid_blend_macro_zscore_and_theta_rolling_invariance():
    import pandas as pd
    from deep_learning.calibration.hybrid import (
        apply_theta_hybrid_shift_to_path,
        compute_causal_macro_fair_value_zscore,
        compute_causal_theta_5d_series,
        fit_theta_hybrid_blend,
    )

    rng = np.random.default_rng(11)
    y = rng.normal(0.0, 0.03, size=80)
    # TFT has slight real edge; Theta correlates modestly with opposite timing -> blending worsens score
    p_tft = y * 0.40 + rng.normal(0.0, 0.005, size=80)
    p_theta = -y * 0.10 + rng.normal(0.0, 0.010, size=80)
    blend = fit_theta_hybrid_blend(y, p_tft, p_theta)
    assert blend["enabled"] is False
    assert blend["w_theta"] == 0.0

    # apply_theta_hybrid_shift_to_path(..., already_ordered=True) shifts all channels coherently
    ord_path = np.tile(np.array([[-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03]]), (80, 5, 1))
    shifted = apply_theta_hybrid_shift_to_path(
        ord_path,
        np.full(80, 0.02),
        hybrid_blend={"enabled": True, "w_theta": 0.5},
        already_ordered=True,
    )
    assert np.all(np.diff(shifted, axis=-1) > 0)
    assert np.allclose(shifted[:, :, 5] - shifted[:, :, 1], 0.04)

    # Low-vol macro proxy (std ~ 0.002) should contribute comparably to high-vol target in Ridge zscore
    idx = pd.bdate_range("2023-01-02", periods=100)
    dxy = rng.normal(0.0, 0.002, size=100)
    hg = -3.0 * dxy + rng.normal(0.0, 0.001, size=100)
    df = pd.DataFrame({"HG=F_ret20": hg, "DX_Y_NYB_ret20": dxy}, index=idx)
    z = compute_causal_macro_fair_value_zscore(df, window=60, min_periods=40, ridge_alpha=1.0)
    # Without standardization, ridge_alpha=1 on variance 4e-6 would leave residual == hg (std ~0.006);
    # with standardized X, strong linear signal removes explained variance cleanly and standardizes z
    assert np.isfinite(z.to_numpy()).all()
    assert abs(float(z.iloc[-1])) <= 4.0

    # Rolling theta_5d_prior depends only on trailing lookback_window bars, invariant to earlier years
    px_base = pd.Series(4.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=200))), index=pd.bdate_range("2022-01-03", periods=200))
    px_shifted_early = px_base.copy()
    px_shifted_early.iloc[:50] = px_shifted_early.iloc[:50] * 0.5
    s1 = compute_causal_theta_5d_series(px_base, lookback_window=126, max_eval_tail=10)
    s2 = compute_causal_theta_5d_series(px_shifted_early, lookback_window=126, max_eval_tail=10)
    assert np.allclose(s1.iloc[-10:].to_numpy(), s2.iloc[-10:].to_numpy(), atol=1e-9)

    # Heavily single-sign skewed Theta prior (>70% positive on balanced validation truth) must be rejected
    y_bal = rng.normal(0.0, 0.03, size=92)
    p_tft_ok = 0.25 * y_bal + rng.normal(0.0, 0.005, size=92)
    p_theta_skewed = np.abs(rng.normal(0.004, 0.002, size=92)) + 0.001  # ~100% positive
    skew_blend = fit_theta_hybrid_blend(y_bal, p_tft_ok, p_theta_skewed)
    assert skew_blend["enabled"] is False
    assert skew_blend["w_theta"] == 0.0
    assert skew_blend["reason"] == "tft_standalone_preferred"

    # Pareto-degrading Theta candidate (worse MAE + worse DA even if Sharpe increases) is rejected,
    # and helpful Theta candidates are capped at w_theta <= 0.25 and must not worsen MAE or center skew.
    y_mix = rng.normal(0.0, 0.03, size=100)
    p_tft_base = 0.20 * y_mix + rng.normal(0.0, 0.004, size=100)
    p_theta_pareto_worse = np.where(np.abs(y_mix) > 0.04, 0.25 * y_mix, -0.02 * np.sign(y_mix))
    pareto_blend = fit_theta_hybrid_blend(y_mix, p_tft_base, p_theta_pareto_worse)
    assert pareto_blend["w_theta"] <= 0.25
    if pareto_blend["enabled"]:
        assert not (
            pareto_blend["val_hybrid_mae_vs_naive"] > pareto_blend["val_tft_mae_vs_naive"] + 1e-4
            and pareto_blend["val_hybrid_da"] < pareto_blend["val_tft_da"] - 1e-4
        )
    p_theta_helpful = 0.35 * y_mix + rng.normal(0.0, 0.003, size=100)
    capped_blend = fit_theta_hybrid_blend(y_mix, p_tft_base, p_theta_helpful)
    assert capped_blend["enabled"] is True
    assert capped_blend["w_theta"] <= 0.25
    assert capped_blend["w_tft"] >= 0.75

    # Reject Theta when it worsens MAE or worsens center skew even if validation DA/Sharpe rises
    y_bull = rng.normal(0.005, 0.025, size=100)
    p_tft_centered = 0.25 * (y_bull - np.mean(y_bull)) + rng.normal(0.0, 0.002, size=100)
    p_theta_skew_mae = np.where(y_bull > -0.005, 0.008, -0.001)
    rejected_skew = fit_theta_hybrid_blend(y_bull, p_tft_centered, p_theta_skew_mae)
    assert rejected_skew["enabled"] is False
    assert rejected_skew["w_theta"] == 0.0


def test_ordered_space_ensemble_averaging_avoids_jensen_pi80_shrinkage():
    from types import SimpleNamespace
    from deep_learning.models.tft_copper import ensure_ordered_quantiles_from_model_output

    # Raw crossed logits vs pre-ordered WeeklyASROPFLoss output handling
    ordered_loss_mdl = SimpleNamespace(loss=SimpleNamespace(emits_ordered_quantiles=True))
    cfg = get_tft_config()
    seed1_ord = np.tile(np.array([[-0.03, -0.02, -0.01, -0.01, 0.00, 0.01, 0.02]]), (6, 5, 1))
    seed2_ord = np.tile(np.array([[-0.01, 0.00, 0.01, 0.02, 0.03, 0.04, 0.05]]), (6, 5, 1))

    p1 = _predict_quantiles_to_np(_DummyModel(seed1_ord), dataloader=object(), cfg=cfg, ordered=True)
    # Bypass re-softplussing when emits_ordered_quantiles=True
    p1_checked = ensure_ordered_quantiles_from_model_output(p1, model=ordered_loss_mdl)
    p2 = _predict_quantiles_to_np(_DummyModel(seed2_ord), dataloader=object(), cfg=cfg, ordered=True)
    avg_ord = np.mean(np.stack([p1_checked, p2], axis=0), axis=0)

    # Mean of two ordered spreads (0.03 and 0.04) keeps 0.035 exact without Jensen collapse
    assert np.allclose(avg_ord[:, :, 5] - avg_ord[:, :, 1], 0.035)
    assert np.all(np.diff(avg_ord, axis=-1) > 0)

    # Crossed raw logits on legacy mock without emits_ordered_quantiles are ordered once
    crossed = np.tile(np.array([[-2.5, -1.8, -1.5, 0.001, -1.5, -1.8, -2.5]]), (4, 5, 1))
    converted = ensure_ordered_quantiles_from_model_output(crossed, model=_DummyModel(crossed))
    assert np.all(np.diff(converted, axis=-1) > 0)


def test_direct_predict_quantiles_matches_model_predict_bit_for_bit():
    pytest.importorskip("pytorch_forecasting")
    import pandas as pd
    import torch
    from deep_learning.data.dataset import build_datasets, create_eval_dataloader
    from deep_learning.models.tft_copper import create_tft_model

    n = 140
    df = pd.DataFrame(
        {
            "time_idx": np.arange(n, dtype=int),
            "group_id": "copper",
            "HG=F_ret1": np.sin(np.linspace(0, 8, n)).astype(np.float32) * 0.01,
            "day_of_week": (np.arange(n) % 5) / 4.0,
            "target": np.cos(np.linspace(0, 8, n)).astype(np.float32) * 0.01,
        }
    )
    cfg = get_tft_config()
    tr_ds, va_ds, _ = build_datasets(df, ["HG=F_ret1"], ["day_of_week"], ["target"], cfg)
    va_dl = create_eval_dataloader(va_ds, cfg)
    mdl = create_tft_model(tr_ds, cfg, use_asro=True, weekly_target_scale=0.02)

    direct_q, direct_y = _predict_quantiles_to_np(mdl, va_dl, cfg, return_y=True, ordered=True)
    pred_out = mdl.predict(va_dl, mode="quantiles", return_y=True)
    native_q = pred_out.output.detach().cpu().numpy()
    native_y = pred_out.y[0].detach().cpu().numpy()

    assert np.allclose(direct_q, native_q, atol=1e-6)
    assert np.allclose(direct_y, native_y, atol=1e-6)
    assert torch.is_grad_enabled()


def test_create_tft_model_disables_logging_metrics_and_roundtrips_checkpoint(tmp_path):
    pytest.importorskip("pytorch_forecasting")
    import lightning.pytorch as pl
    import pandas as pd
    from deep_learning.data.dataset import build_datasets, create_dataloaders
    from deep_learning.models.tft_copper import create_tft_model, load_tft_model

    n = 140
    df = pd.DataFrame(
        {
            "time_idx": np.arange(n, dtype=int),
            "group_id": "copper",
            "HG=F_ret1": np.sin(np.linspace(0, 8, n)).astype(np.float32) * 0.01,
            "day_of_week": (np.arange(n) % 5) / 4.0,
            "target": np.cos(np.linspace(0, 8, n)).astype(np.float32) * 0.01,
        }
    )
    cfg = get_tft_config()
    tr_ds, va_ds, _ = build_datasets(df, ["HG=F_ret1"], ["day_of_week"], ["target"], cfg)
    tr_dl, va_dl, _ = create_dataloaders(tr_ds, va_ds, cfg=cfg)
    mdl = create_tft_model(tr_ds, cfg, use_asro=True, weekly_target_scale=0.02)
    assert len(mdl.logging_metrics) == 0
    assert mdl.hparams.log_interval == -1

    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        enable_checkpointing=False,
        num_sanity_val_steps=0,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )
    trainer.fit(mdl, train_dataloaders=tr_dl, val_dataloaders=va_dl)
    ckpt = tmp_path / "roundtrip.ckpt"
    trainer.save_checkpoint(str(ckpt))
    reloaded = load_tft_model(str(ckpt))
    assert reloaded is not None
    q_reloaded = _predict_quantiles_to_np(reloaded, va_dl, cfg, ordered=True)
    assert q_reloaded.shape[1:] == (cfg.forecast.primary_horizon_days, len(cfg.model.quantiles))


def test_filter_ensemble_members_rejects_constant_sign_collapsed_seed():
    from deep_learning.training.trainer import _filter_ensemble_members

    candidates = [
        {
            "seed": 42,
            "path": "s0.ckpt",
            "val_loss": 0.349,
            "val_mae_vs_naive": 0.992,
            "val_pred_mean": -0.00197,
            "train_pred_mean": 0.00095,
            "val_pred_pos_rate": 0.403,
            "val_sign_corr": 0.228,
        },
        {
            "seed": 137,
            "path": "s1.ckpt",
            "val_loss": 0.336,
            "val_mae_vs_naive": 0.984,
            "val_pred_mean": 0.00182,
            "train_pred_mean": 0.00207,
            "val_pred_pos_rate": 0.978,
            "val_sign_corr": -0.029,
        },
        {
            "seed": 256,
            "path": "s2.ckpt",
            "val_loss": 0.339,
            "val_mae_vs_naive": 0.994,
            "val_pred_mean": -0.00147,
            "train_pred_mean": -0.00034,
            "val_pred_pos_rate": 0.281,
            "val_sign_corr": 0.258,
        },
    ]
    accepted, diags = _filter_ensemble_members(candidates)
    assert [c["seed"] for c in accepted] == [42, 256]
    assert diags[1]["accepted"] is False
    assert any("val_pred_pos_rate" in r for r in diags[1]["reject_reasons"])
    assert any("val_sign_corr" in r for r in diags[1]["reject_reasons"])


def test_fit_theta_hybrid_blend_rejects_zero_corr_bull_drift_prior():
    from deep_learning.calibration.hybrid import fit_theta_hybrid_blend

    rng = np.random.default_rng(77)
    n = 140
    # Bullish validation regime (+0.009/wk) where constant positive Theta improves MAE trivially
    y = rng.normal(0.009, 0.032, size=n)
    p_tft = 0.25 * (y - np.mean(y)) + rng.normal(0.0, 0.003, size=n)
    p_theta_zero_corr = 0.003 + rng.normal(0.0, 0.004, size=n)  # uncorrelated bull intercept

    blend = fit_theta_hybrid_blend(y, p_tft, p_theta_zero_corr)
    assert blend["enabled"] is False
    assert blend["w_theta"] == 0.0
    assert abs(blend["val_theta_corr"]) < 0.25


def test_compute_test_metrics_uses_causal_empirical_train_weekly_for_crps_skill():
    from deep_learning.training.trainer import _compute_test_metrics_from_quantiles

    rng = np.random.default_rng(12)
    cfg = get_tft_config()
    n = 40
    # Test actuals have tight bear regime while causal historical train has wider bull regime
    y_actual_path = rng.normal(-0.002, 0.005, size=(n, 5))
    pred_np = np.tile(np.array([[-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03]]) / 5.0, (n, 5, 1))
    emp_hist = rng.normal(0.005, 0.045, size=200)

    oracle_m = _compute_test_metrics_from_quantiles(y_actual_path, pred_np, cfg, already_ordered=True)
    causal_m = _compute_test_metrics_from_quantiles(
        y_actual_path,
        pred_np,
        cfg,
        empirical_train_weekly=emp_hist,
        already_ordered=True,
    )
    assert causal_m["weekly_crps_skill"] > oracle_m["weekly_crps_skill"]


def test_fit_causal_linear_prior_is_strictly_causal_and_zero_intercept():
    import json
    import pandas as pd
    from deep_learning.calibration.hybrid import (
        fit_causal_linear_prior,
        predict_causal_linear_prior,
    )

    rng = np.random.default_rng(101)
    n = 320
    f1 = rng.normal(0.0, 0.02, n)
    f2 = rng.normal(0.0, 0.03, n)
    f3 = rng.normal(0.0, 0.30, n)
    f4 = rng.normal(0.0, 1.00, n)
    y = 0.40 * f1 - 0.30 * f2 + 0.015 * f3 - 0.005 * f4 + rng.normal(0.0, 0.01, n)
    df = pd.DataFrame(
        {
            "HG=F_ret5": f1,
            "HG=F_close_sma_20_ratio": f2,
            "HG=F_signed_vol_ratio": f3,
            "macro_fair_value_zscore": f4,
            "target_5d_log_return": y,
        }
    )

    p1 = fit_causal_linear_prior(df, train_end_pos=220, horizon=5, ridge_alpha=100.0)
    assert p1["enabled"] is True
    assert p1["n_train"] == 215
    # Verify JSON roundtrip purity
    p1_rt = json.loads(json.dumps(p1))

    # Mutate validation/test partition AND purge boundary severely; fit must be bit-identical
    df_mut = df.copy()
    df_mut.loc[215:, "target_5d_log_return"] = -9.9
    df_mut.loc[215:, "HG=F_ret5"] = 99.0
    p2 = fit_causal_linear_prior(df_mut, train_end_pos=220, horizon=5, ridge_alpha=100.0)
    assert np.allclose(p1_rt["coef"], p2["coef"], atol=1e-12)
    assert np.allclose(p1_rt["scaler_mean"], p2["scaler_mean"], atol=1e-12)

    preds = predict_causal_linear_prior(df, np.arange(220, 320), p1_rt)
    assert preds is not None
    assert len(preds) == 100
    # Zero-intercept centered predictions stay nearly balanced around zero
    assert abs(float(np.mean(preds))) < 0.005


def test_fit_linear_hybrid_blend_activates_when_skillful_and_rejects_weak_prior():
    import pandas as pd
    from deep_learning.calibration.hybrid import (
        fit_linear_hybrid_blend,
        resolve_hybrid_prior_values,
    )

    rng = np.random.default_rng(202)
    n = 140
    y = rng.normal(0.004, 0.025, n)
    p_lin_good = 0.50 * (y - np.mean(y)) + rng.normal(0.0, 0.012, n)
    p_tft = 0.15 * (y - np.mean(y)) + 0.003 + rng.normal(0.0, 0.010, n)
    lin_params = {
        "enabled": True,
        "version": 1,
        "model_family": "causal_zero_intercept_ridge_v1",
        "features": ["HG=F_ret5", "macro_fair_value_zscore"],
        "scaler_mean": [0.0, 0.0],
        "scaler_scale": [1.0, 1.0],
        "coef": [0.01, -0.01],
        "alpha": 500.0,
        "n_train": 500,
    }

    # Default orthogonal_additive mode preserves centered TFT alongside Ridge prior
    orth = fit_linear_hybrid_blend(y, p_tft, p_lin_good, linear_prior_params=lin_params)
    assert orth["enabled"] is True
    assert orth["combine_mode"] == "orthogonal_additive"
    assert orth["prior_type"] == "causal_linear_ridge"
    assert 0.45 <= orth["w_tft"] <= 0.70
    assert 1.05 <= orth["w_prior"] <= 1.25
    assert 0.25 <= orth["tft_scale"] <= 1.0

    # Catastrophically anti-directional / failing prior is rejected in orthogonal mode
    p_lin_anti = -0.60 * (y - np.mean(y))
    anti = fit_linear_hybrid_blend(y, p_tft, p_lin_anti, linear_prior_params=lin_params)
    assert anti["enabled"] is False
    assert anti["w_prior"] == 0.0

    # Legacy convex mode preserves simplex bounds and strict weak-prior gate
    blend = fit_linear_hybrid_blend(
        y, p_tft, p_lin_good, linear_prior_params=lin_params, combine_mode="convex"
    )
    assert blend["enabled"] is True
    assert blend["combine_mode"] == "convex"
    assert blend["prior_type"] == "causal_linear_ridge"
    assert 0.10 <= blend["w_tft"] <= 0.25
    assert 0.75 <= blend["w_theta"] <= 0.90
    assert 0.10 <= blend["tft_scale"] <= 1.0

    p_lin_weak = rng.normal(0.0, 0.005, n)
    weak = fit_linear_hybrid_blend(
        y, p_tft, p_lin_weak, linear_prior_params=lin_params, combine_mode="convex"
    )
    assert weak["enabled"] is False
    assert weak["w_tft"] == 1.0
    assert weak["w_theta"] == 0.0

    # resolve_hybrid_prior_values handles both linear ridge and legacy theta checkpoints
    df_test = pd.DataFrame(
        {
            "HG=F_ret5": [1.0, -1.0],
            "macro_fair_value_zscore": [0.5, -0.5],
            "HG=F_theta_5d_prior": [0.012, -0.008],
        }
    )
    resolved_lin = resolve_hybrid_prior_values(df_test, [0, 1], blend)
    assert np.allclose(resolved_lin, [0.005, -0.005])
    legacy_hb = {"enabled": True, "prior_feature": "HG=F_theta_5d_prior", "w_theta": 0.25}
    resolved_th = resolve_hybrid_prior_values(df_test, [0, 1], legacy_hb)
    assert np.allclose(resolved_th, [0.012, -0.008])


def test_orthogonal_anchor_fallback_does_not_sabotage_strong_tft():
    from deep_learning.calibration.hybrid import fit_linear_hybrid_blend

    rng = np.random.default_rng(14)
    n = 140
    y = rng.normal(0.0, 0.025, n)
    # Strong standalone TFT (DA ~ 0.76) on realistic smaller magnitude
    p_tft = 0.25 * y + rng.normal(0.0, 0.005, n)
    # Weak orthogonal prior that passes prior_gate_ok (corr ~ 0.0, DA ~ 0.43, mae_vs_naive <= 1.08)
    # yet degrades every heavy-prior pair in orth_pairs
    noise = rng.normal(0.0, 0.010, n)
    noise -= (np.dot(noise, y) / np.dot(y, y)) * y
    p_lin_weak = -0.60 * noise
    lin_params = {
        "enabled": True,
        "version": 1,
        "model_family": "causal_sign_guarded_ridge_v3",
        "features": ["HG=F_ret5", "macro_fair_value_zscore"],
        "scaler_mean": [0.0, 0.0],
        "scaler_scale": [1.0, 1.0],
        "coef": [0.01, -0.01],
        "alpha": 45.0,
        "n_train": 500,
    }

    res = fit_linear_hybrid_blend(y, p_tft, p_lin_weak, linear_prior_params=lin_params)
    assert res["val_tft_da"] >= 0.70
    assert res["val_prior_mae_vs_naive"] <= 1.08
    assert res["val_prior_da"] >= 0.40
    assert res["val_prior_corr"] >= -0.10
    assert res["reason"] != "orthogonal_anchor_fallback"
    assert res["enabled"] is True
    assert res["reason"] == "orthogonal_light_prior_stabilizer"
    assert res["val_hybrid_da"] >= res["val_tft_da"] - 0.05

    # Under a tight DA degradation cap, even light_pairs are rejected -> keep standalone TFT untouched
    res_strict = fit_linear_hybrid_blend(
        y,
        p_tft,
        p_lin_weak,
        linear_prior_params=lin_params,
        max_da_degradation=0.01,
    )
    assert res_strict["enabled"] is False
    assert res_strict["reason"] == "tft_standalone_strong_on_validation"
    assert res_strict["w_tft"] == 1.0
    assert res_strict["w_prior"] == 0.0


def test_filter_ensemble_members_uses_train_centered_pos_rate():
    from pathlib import Path
    from deep_learning.training.trainer import _filter_ensemble_members

    candidates = [
        # Healthy anchor seed
        {
            "seed": 42,
            "path": Path("seed0.ckpt"),
            "val_loss": 0.3164,
            "val_mae_vs_naive": 0.9600,
            "val_pred_mean": 0.0012,
            "train_pred_mean": 0.0008,
            "val_pred_pos_rate": 0.777,
            "val_centered_pos_rate": 0.540,
            "val_sign_corr": 0.305,
        },
        # Dec 14-style shifted but genuinely healthy seed: raw pos_rate=0.89, centered=0.56
        {
            "seed": 137,
            "path": Path("seed1.ckpt"),
            "val_loss": 0.3180,
            "val_mae_vs_naive": 0.9542,
            "val_pred_mean": 0.0024,
            "train_pred_mean": 0.0019,
            "val_pred_pos_rate": 0.890,
            "val_centered_pos_rate": 0.560,
            "val_sign_corr": 0.250,
        },
        # Truly collapsed directional seed even after train_mean centering (0.96)
        {
            "seed": 256,
            "path": Path("seed2.ckpt"),
            "val_loss": 0.3200,
            "val_mae_vs_naive": 0.9700,
            "val_pred_mean": 0.0035,
            "train_pred_mean": 0.0015,
            "val_pred_pos_rate": 0.970,
            "val_centered_pos_rate": 0.960,
            "val_sign_corr": 0.180,
        },
        # Excessive training drift (|train_pred_mean| = 0.008 > 0.004)
        {
            "seed": 512,
            "path": Path("seed3.ckpt"),
            "val_loss": 0.3190,
            "val_mae_vs_naive": 0.9650,
            "val_pred_mean": 0.0030,
            "train_pred_mean": 0.0080,
            "val_pred_pos_rate": 0.650,
            "val_centered_pos_rate": 0.520,
            "val_sign_corr": 0.220,
        },
    ]

    accepted, diags = _filter_ensemble_members(candidates)
    assert [c["seed"] for c in accepted] == [42, 137]
    assert diags[0]["accepted"] is True
    assert diags[1]["accepted"] is True
    assert diags[1]["val_centered_pos_rate"] == pytest.approx(0.560)
    assert diags[2]["accepted"] is False
    assert any("val_centered_pos_rate" in r for r in diags[2]["reject_reasons"])
    assert diags[3]["accepted"] is False
    assert any("train_pred_mean" in r for r in diags[3]["reject_reasons"])


def test_predictor_and_backtest_runner_parity_with_causal_linear_hybrid():
    import pandas as pd
    from deep_learning.calibration.hybrid import (
        apply_theta_hybrid_shift_to_path,
        resolve_hybrid_prior_values,
    )

    lin_hb = {
        "enabled": True,
        "prior_type": "causal_linear_ridge",
        "prior_feature": "causal_core4_ridge_5d",
        "w_tft": 0.40,
        "w_theta": 0.60,
        "linear_prior": {
            "enabled": True,
            "features": ["HG=F_ret5", "macro_fair_value_zscore"],
            "scaler_mean": [0.0, 0.0],
            "scaler_scale": [0.02, 1.0],
            "coef": [-0.01, -0.01],
        },
    }
    eval_df = pd.DataFrame(
        {
            "HG_F_ret5": [0.02, -0.02, 0.0],
            "macro_fair_value_zscore": [1.0, -1.0, 0.5],
        }
    )
    prior_batch = resolve_hybrid_prior_values(eval_df, [0, 1, 2], lin_hb)
    prior_single = resolve_hybrid_prior_values(eval_df, [2], lin_hb)
    assert prior_batch is not None and prior_single is not None
    assert prior_batch[2] == pytest.approx(prior_single[0])

    ord_path = np.tile(np.array([[-0.04, -0.02, -0.01, 0.002, 0.012, 0.022, 0.042]]), (3, 5, 1))
    shifted_batch = apply_theta_hybrid_shift_to_path(ord_path, prior_batch, hybrid_blend=lin_hb, already_ordered=True)
    shifted_single = apply_theta_hybrid_shift_to_path(ord_path[2], float(prior_single[0]), hybrid_blend=lin_hb, already_ordered=True)
    assert np.all(np.diff(shifted_batch, axis=-1) > 0)
    assert np.allclose(shifted_batch[2], shifted_single, atol=1e-12)


def test_apply_theta_hybrid_shift_centers_train_mean_and_matches_variance():
    from deep_learning.calibration.hybrid import apply_theta_hybrid_shift_to_path

    # 3 samples x 5 days x 7 quantiles; raw weekly median is 5 * 0.002 = +0.010
    ord_path = np.tile(
        np.array([[-0.04, -0.02, -0.01, 0.002, 0.012, 0.022, 0.042]]),
        (3, 5, 1),
    )
    prior_vals = np.array([0.005, -0.004, 0.0], dtype=np.float64)
    hb = {
        "enabled": True,
        "w_tft": 0.30,
        "w_theta": 0.70,
        "tft_train_mean": 0.003,
        "tft_scale": 0.50,
    }
    shifted_batch = apply_theta_hybrid_shift_to_path(
        ord_path, prior_vals, hybrid_blend=hb, already_ordered=True
    )
    shifted_single = apply_theta_hybrid_shift_to_path(
        ord_path[1], float(prior_vals[1]), hybrid_blend=hb, already_ordered=True
    )
    # tft_adj = (0.010 - 0.003) * 0.50 = 0.0035; blended = 0.30 * 0.0035 + 0.70 * prior
    expected_weekly_med = 0.30 * ((0.010 - 0.003) * 0.50) + 0.70 * prior_vals
    actual_weekly_med = shifted_batch[:, :, 3].sum(axis=1)
    assert np.allclose(actual_weekly_med, expected_weekly_med, atol=1e-12)
    assert np.all(np.diff(shifted_batch, axis=-1) > 0)
    assert np.allclose(shifted_batch[1], shifted_single, atol=1e-12)


def test_filter_ensemble_members_keeps_unbiased_high_corr_skew_and_rejects_collapse():
    from deep_learning.training.trainer import _filter_ensemble_members

    candidates = [
        {
            "seed": 42,
            "path": "s0.ckpt",
            "val_loss": 0.360,
            "val_mae_vs_naive": 0.985,
            "val_pred_mean": 0.0018,
            "train_pred_mean": 0.0020,
            "val_pred_pos_rate": 0.70,
            "val_sign_corr": 0.08,
        },
        {
            # High-correlation zero-train-bias seed on bullish validation window -> kept
            "seed": 137,
            "path": "s1.ckpt",
            "val_loss": 0.353,
            "val_mae_vs_naive": 0.968,
            "val_pred_mean": 0.0008,
            "train_pred_mean": 0.00004,
            "val_pred_pos_rate": 0.892,
            "val_sign_corr": 0.232,
        },
        {
            # Hard constant sign collapse (> 0.92) -> rejected despite low train bias
            "seed": 256,
            "path": "s2.ckpt",
            "val_loss": 0.361,
            "val_mae_vs_naive": 0.990,
            "val_pred_mean": 0.0015,
            "train_pred_mean": 0.0002,
            "val_pred_pos_rate": 0.978,
            "val_sign_corr": 0.18,
        },
    ]
    accepted, diags = _filter_ensemble_members(candidates)
    assert [c["seed"] for c in accepted] == [42, 137]
    assert diags[1]["accepted"] is True
    assert diags[2]["accepted"] is False
    assert any("val_pred_pos_rate" in r for r in diags[2]["reject_reasons"])


