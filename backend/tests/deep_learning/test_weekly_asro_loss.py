import pytest
import torch

from deep_learning.models import tft_copper


pytestmark = pytest.mark.skipif(
    getattr(tft_copper, "WeeklyASROPFLoss", None) is None,
    reason="pytorch_forecasting is not installed",
)


QUANTILES = [0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98]


def _path_from_median(median: torch.Tensor, spread: float = 0.004) -> torch.Tensor:
    offsets = torch.tensor([-3, -2, -1, 0, 1, 2, 3], dtype=median.dtype) * spread
    return median.unsqueeze(-1) + offsets.view(1, 1, -1)


def test_correct_weekly_direction_has_lower_loss_than_anti_direction():
    actual = torch.tensor([[0.01, 0.01, 0.0, 0.0, 0.0], [-0.01, -0.01, 0.0, 0.0, 0.0]])
    pred_good = _path_from_median(actual)
    pred_bad = _path_from_median(-actual)
    loss = tft_copper.WeeklyASROPFLoss(QUANTILES)
    assert loss.loss(pred_good, actual) < loss.loss(pred_bad, actual)


def test_t1_directional_loss_prefers_same_sign_first_step():
    actual = torch.tensor([[0.010, 0.0, 0.0, 0.0, 0.0], [-0.010, 0.0, 0.0, 0.0, 0.0]])
    pred_good = _path_from_median(actual)
    pred_bad = _path_from_median(-actual)
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_t1_directional=1.0,
        lambda_dispersion=0.0,
        lambda_magnitude=0.0,
        lambda_naive=0.0,
        lambda_bias=0.0,
        lambda_directional=0.0,
        lambda_saturation=0.0,
        lambda_positive_rate=0.0,
        lambda_interval=0.0,
    )

    assert loss.loss(pred_good, actual) < loss.loss(pred_bad, actual)


def test_dispersion_loss_prefers_matching_weekly_median_scale():
    actual = torch.tensor(
        [
            [0.010, 0.005, 0.000, 0.000, 0.000],
            [-0.010, -0.005, 0.000, 0.000, 0.000],
            [0.020, 0.005, 0.000, 0.000, 0.000],
            [-0.020, -0.005, 0.000, 0.000, 0.000],
        ]
    )
    pred_matched = _path_from_median(actual)
    pred_overdispersed = _path_from_median(actual * 5.0)
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_dispersion=1.0,
        lambda_magnitude=0.0,
        lambda_naive=0.0,
        lambda_directional=0.0,
    )

    assert loss.loss(pred_matched, actual) < loss.loss(pred_overdispersed, actual)


def test_naive_relative_loss_penalizes_worse_than_zero_weekly_median():
    actual = torch.tensor(
        [
            [0.010, 0.005, 0.000, 0.000, 0.000],
            [-0.010, -0.005, 0.000, 0.000, 0.000],
            [0.020, 0.005, 0.000, 0.000, 0.000],
            [-0.020, -0.005, 0.000, 0.000, 0.000],
        ]
    )
    pred_matched = _path_from_median(actual)
    pred_bad = _path_from_median(actual * -5.0)
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_dispersion=0.0,
        lambda_magnitude=0.0,
        lambda_naive=1.0,
        lambda_directional=0.0,
    )

    assert loss.loss(pred_matched, actual) < loss.loss(pred_bad, actual)


def test_bias_loss_prefers_matching_weekly_mean():
    actual = torch.tensor(
        [
            [0.010, 0.005, 0.000, 0.000, 0.000],
            [-0.010, -0.005, 0.000, 0.000, 0.000],
            [0.020, 0.000, 0.000, 0.000, 0.000],
            [-0.020, 0.000, 0.000, 0.000, 0.000],
        ]
    )
    pred_matched = _path_from_median(actual)
    pred_biased = _path_from_median(actual + 0.02)
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_dispersion=0.0,
        lambda_magnitude=0.0,
        lambda_naive=0.0,
        lambda_bias=1.0,
        lambda_directional=0.0,
    )

    assert loss.loss(pred_matched, actual) < loss.loss(pred_biased, actual)


def test_positive_rate_penalty_prefers_balanced_weekly_signs_for_mixed_actuals():
    actual = torch.tensor(
        [
            [-0.006, -0.004, 0.000, 0.000, 0.000],
            [0.005, 0.004, 0.000, 0.000, 0.000],
            [0.006, 0.006, 0.000, 0.000, 0.000],
            [0.007, 0.006, 0.000, 0.000, 0.000],
        ]
    )
    pred_balanced = _path_from_median(actual, spread=0.002)
    pred_all_positive = _path_from_median(actual.abs() + 0.004, spread=0.002)
    pred_all_negative = _path_from_median(-(actual.abs() + 0.004), spread=0.002)
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_dispersion=0.0,
        lambda_magnitude=0.0,
        lambda_naive=0.0,
        lambda_bias=0.0,
        lambda_directional=0.0,
        lambda_saturation=0.0,
        lambda_positive_rate=1.0,
        lambda_interval=0.0,
    )

    assert loss.loss(pred_balanced, actual).item() > 0.0
    assert loss.loss(pred_balanced, actual) < loss.loss(pred_all_positive, actual)
    assert loss.loss(pred_balanced, actual) < loss.loss(pred_all_negative, actual)


def test_interval_loss_prefers_wider_weekly_pi80_without_changing_q50():
    actual = torch.tensor(
        [
            [-0.008, -0.008, -0.008, -0.008, -0.008],
            [-0.004, -0.004, -0.004, -0.004, -0.004],
            [0.004, 0.004, 0.004, 0.004, 0.004],
            [0.008, 0.008, 0.008, 0.008, 0.008],
        ]
    )
    median = actual * 0.25
    pred_narrow = _path_from_median(median, spread=0.0002)
    pred_wide = _path_from_median(median, spread=0.0040)
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_dispersion=0.0,
        lambda_magnitude=0.0,
        lambda_naive=0.0,
        lambda_bias=0.0,
        lambda_directional=0.0,
        lambda_saturation=0.0,
        lambda_positive_rate=0.0,
        lambda_interval=1.0,
    )

    assert torch.equal(pred_narrow[..., 3], pred_wide[..., 3])
    assert torch.sign(pred_narrow[..., 3].sum(dim=1)).tolist() == torch.sign(
        pred_wide[..., 3].sum(dim=1)
    ).tolist()
    assert loss.loss(pred_wide, actual) < loss.loss(pred_narrow, actual)


def test_weekly_loss_rejects_removed_soft_guard_parameters():
    with pytest.raises(TypeError):
        tft_copper.WeeklyASROPFLoss(QUANTILES, lambda_crossing=10.0)
    with pytest.raises(TypeError):
        tft_copper.WeeklyASROPFLoss(QUANTILES, lambda_width=10.0)
    with pytest.raises(TypeError):
        tft_copper.WeeklyASROPFLoss(QUANTILES, lambda_tail_width=10.0)
    with pytest.raises(TypeError):
        tft_copper.WeeklyASROPFLoss(QUANTILES, lambda_sanity=10.0)


def test_weekly_loss_tracks_component_means():
    actual = torch.tensor([[0.01, 0.01, 0.0, 0.0, 0.0], [-0.01, -0.01, 0.0, 0.0, 0.0]])
    pred = _path_from_median(actual)
    loss = tft_copper.WeeklyASROPFLoss(QUANTILES)

    loss.reset_component_accumulators()
    total = loss.loss(pred, actual)
    means = loss.component_means()

    assert means["n_batches"] == 1
    assert means["weekly_q_loss_mean"] >= 0.0
    assert means["t1_q_loss_mean"] >= 0.0
    assert means["t1_directional_loss_mean"] >= 0.0
    assert means["dispersion_loss_mean"] >= 0.0
    assert means["magnitude_loss_mean"] >= 0.0
    assert means["naive_loss_mean"] >= 0.0
    assert means["bias_loss_mean"] >= 0.0
    assert means["saturation_loss_mean"] >= 0.0
    assert means["positive_rate_loss_mean"] >= 0.0
    assert means["interval_loss_mean"] >= 0.0
    assert means["directional_loss_mean"] >= 0.0
    assert means["total_loss_mean"] == pytest.approx(float(total.detach()))
    assert means["dominant_component"] in {
        "weekly_q",
        "t1_q",
        "t1_directional",
        "dispersion",
        "magnitude",
        "naive",
        "bias",
        "saturation",
        "positive_rate",
        "interval",
        "directional",
    }


def test_weekly_loss_applies_median_cap_before_monotonic_transform():
    actual = torch.tensor([[0.010, 0.000, 0.000, 0.000, 0.000]])
    median = torch.full_like(actual, 0.20)
    raw_pred = _path_from_median(median, spread=0.002).requires_grad_(True)
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        weekly_median_cap=0.08,
        debug_mode=True,
    )

    bounded = tft_copper._bound_weekly_median_path(
        raw_pred,
        median_idx=3,
        weekly_median_cap=0.08,
        horizon=5,
    )
    ordered = tft_copper.enforce_monotonic_quantiles(
        bounded,
        median_idx=3,
        min_gap=1e-5,
        gap_scale=tft_copper.DEFAULT_MONOTONIC_GAP_SCALE,
        init_bias=-3.0,
    )
    diagnostics = tft_copper.validate_monotonicity(ordered)

    assert diagnostics["crossing_rate"] == 0.0
    assert torch.abs(ordered[:, :5, 3].sum(dim=1)).max().item() <= 0.080001

    total = loss.loss(raw_pred, actual)
    total.backward()
    assert torch.isfinite(raw_pred.grad).all()


def test_weekly_loss_penalizes_raw_q50_saturation_before_bounding():
    actual = torch.tensor(
        [
            [0.004, 0.004, 0.004, 0.004, 0.004],
            [-0.004, -0.004, -0.004, -0.004, -0.004],
        ]
    )
    pred_in_range = _path_from_median(actual * 2.0, spread=0.001)
    pred_saturated = _path_from_median(actual * 12.5, spread=0.001)
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_dispersion=0.0,
        lambda_magnitude=0.0,
        lambda_naive=0.0,
        lambda_bias=0.0,
        lambda_directional=0.0,
        lambda_saturation=1.0,
        weekly_median_cap=0.05,
    )

    assert loss.loss(pred_saturated, actual) > loss.loss(pred_in_range, actual)


def test_weekly_loss_preserves_nonzero_raw_scale_gradient_above_cap():
    actual = torch.tensor(
        [
            [0.004, 0.004, 0.002, 0.002, 0.002],
            [-0.004, -0.004, -0.002, -0.002, -0.002],
            [0.005, 0.003, 0.002, 0.001, 0.001],
            [-0.005, -0.003, -0.002, -0.001, -0.001],
        ]
    )
    # 5x actual exceeds weekly_median_cap=0.025 cleanly on every sample
    raw_pred = _path_from_median(actual * 5.0, spread=0.002).requires_grad_(True)
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_t1_directional=0.0,
        lambda_dispersion=0.0,
        lambda_magnitude=1.0,
        lambda_naive=0.0,
        lambda_bias=0.0,
        lambda_directional=0.0,
        lambda_saturation=0.0,
        lambda_positive_rate=0.0,
        lambda_interval=0.0,
        weekly_median_cap=0.025,
    )

    total = loss.loss(raw_pred, actual)
    total.backward()

    assert raw_pred.grad is not None
    median_grad = raw_pred.grad[..., 3]
    assert torch.isfinite(median_grad).all()
    assert median_grad.abs().max().item() > 1e-4


def test_weekly_interval_undercoverage_loss_stays_bounded_on_extreme_width():
    actual_weekly = torch.tensor([-0.02, -0.01, 0.01, 0.02])
    median = torch.zeros_like(actual_weekly)
    extreme_wide = torch.stack(
        [median - 1.0, median - 0.8, median - 0.4, median, median + 0.4, median + 0.8, median + 1.0],
        dim=1,
    )
    loss_val = tft_copper._weekly_interval_undercoverage_loss(
        extreme_wide,
        actual_weekly,
        QUANTILES,
    )
    assert torch.isfinite(loss_val)
    assert loss_val.item() < 5.0


def test_raw_pinball_shift_shortcut_matches_explicit_monotonic_transform():
    from deep_learning.models.monotonic_quantiles import (
        aggregate_weekly_quantiles_torch,
        enforce_monotonic_quantiles,
    )

    torch.manual_seed(7)
    y_pred = torch.randn(4, 5, 7) * 0.03
    y_actual = torch.randn(4, 5) * 0.01
    bounded_pred = tft_copper._bound_weekly_median_path(
        y_pred, median_idx=3, weekly_median_cap=0.025, horizon=5
    )
    ordered_pred = enforce_monotonic_quantiles(bounded_pred, median_idx=3)
    weekly_ordered = aggregate_weekly_quantiles_torch(ordered_pred, median_idx=3)

    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=1.0,
        lambda_t1_quantile=0.0,
        lambda_t1_directional=0.0,
        lambda_dispersion=0.0,
        lambda_magnitude=0.0,
        lambda_naive=0.0,
        lambda_bias=0.0,
        lambda_directional=0.0,
        lambda_saturation=0.0,
        lambda_positive_rate=0.0,
        lambda_interval=0.0,
        weekly_median_cap=0.025,
    )
    actual_weekly = y_actual.sum(dim=1)
    scale_w = (actual_weekly ** 2).mean().sqrt().clamp_min(0.005)
    median_shift_sum = (y_pred[..., 3] - ordered_pred[..., 3]).sum(dim=1, keepdim=True)
    expected = (
        0.85 * loss._pinball(weekly_ordered, actual_weekly)
        + 0.15 * loss._pinball(weekly_ordered + median_shift_sum, actual_weekly)
    ) / scale_w
    assert torch.allclose(loss.loss(y_pred, y_actual), expected, atol=1e-6, rtol=1e-6)
    # Verify MultiHorizonMetric forward/update does NOT dilute loss by B*H (160x fix)
    metric_val = loss(y_pred, y_actual)
    assert torch.allclose(metric_val, expected, atol=1e-6, rtol=1e-6)


def test_directional_sign_loss_minimum_at_ground_truth_without_explosion():
    actual = torch.tensor([-0.025, -0.010, 0.012, 0.028], dtype=torch.float32)

    loss_exact = tft_copper._directional_sign_loss(actual, actual, tanh_scale=20.0)
    loss_inflated = tft_copper._directional_sign_loss(actual * 6.0, actual, tanh_scale=20.0)
    loss_inverted = tft_copper._directional_sign_loss(-actual, actual, tanh_scale=20.0)

    assert loss_exact.item() < 1e-5
    assert loss_exact.item() < loss_inflated.item()
    assert loss_inflated.item() < loss_inverted.item()


def test_weekly_loss_retains_directional_and_positive_rate_gradients_past_cap():
    # Every sample overshoots -weekly_median_cap (-0.025), creating a zero-gradient
    # dead-zone in the bounded median path unless the leaky raw blend is active.
    raw_pred = torch.full((8, 5, 7), -0.02, dtype=torch.float32, requires_grad=True)
    actual = torch.tensor(
        [
            [0.003] * 5,
            [-0.003] * 5,
            [0.004] * 5,
            [-0.004] * 5,
            [0.002] * 5,
            [-0.002] * 5,
            [0.005] * 5,
            [-0.005] * 5,
        ],
        dtype=torch.float32,
    )
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_t1_directional=1.0,
        lambda_dispersion=0.0,
        lambda_magnitude=0.0,
        lambda_naive=0.0,
        lambda_bias=0.0,
        lambda_directional=1.0,
        lambda_saturation=0.0,
        lambda_positive_rate=1.0,
        lambda_interval=0.0,
        weekly_median_cap=0.025,
    )

    total = loss.loss(raw_pred, actual)
    total.backward()

    assert raw_pred.grad is not None
    median_grad = raw_pred.grad[..., 3]
    assert torch.isfinite(median_grad).all()
    assert median_grad.abs().max().item() > 1e-4


def test_weekly_loss_to_quantiles_l2_drift_subhorizon_and_eval_non_demeaned():
    loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_subhorizon_quantile=1.0,
        lambda_t1_directional=0.0,
        lambda_dispersion=0.0,
        lambda_magnitude=0.0,
        lambda_naive=0.0,
        lambda_bias=0.0,
        lambda_drift_prior=0.0,
        lambda_directional=0.0,
        lambda_saturation=0.0,
        lambda_positive_rate=0.0,
        lambda_interval=0.0,
    )
    assert getattr(loss, "emits_ordered_quantiles", False) is True

    # Break decoder nullspace: intermediate steps h=1..3 (days 2..4) must receive non-zero gradient
    raw_pred = torch.zeros((4, 5, 7), dtype=torch.float32, requires_grad=True)
    actual = torch.full((4, 5), 0.01, dtype=torch.float32)
    ordered = loss.to_quantiles(raw_pred)
    assert ordered.shape == raw_pred.shape
    assert torch.all(torch.diff(ordered, dim=-1) > 0)

    sub_loss = loss.loss(raw_pred, actual)
    sub_loss.backward()
    assert raw_pred.grad is not None
    for step_idx in range(4):  # t+1..t+4
        assert raw_pred.grad[:, step_idx, 3].abs().max().item() > 1e-4

    # Smooth L2 drift prior: pure (mean/scale)^2 (zero L1 kink at 0)
    drift_loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_subhorizon_quantile=0.0,
        lambda_bias=0.0,
        lambda_drift_prior=1.0,
        lambda_directional=0.0,
        weekly_target_scale=0.02,
    )
    tiny_pos = torch.full((4, 5, 7), 0.0002, dtype=torch.float32)
    actual_mix = torch.tensor([[0.01] * 5, [-0.01] * 5, [0.005] * 5, [-0.005] * 5])
    expected_l2 = (0.001 / 0.02) ** 2
    assert drift_loss.loss(tiny_pos, actual_mix).item() == pytest.approx(expected_l2, rel=1e-4)

    # Validation eval() mode must NOT batch-demean positive-trend directional targets
    dir_loss = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_subhorizon_quantile=0.0,
        lambda_directional=1.0,
        weekly_target_scale=0.02,
    )
    trend_actual = torch.tensor([[0.002] * 5, [0.004] * 5, [0.006] * 5, [0.008] * 5])
    pos_pred = _path_from_median(torch.full_like(trend_actual, 0.004))
    neg_pred = _path_from_median(torch.full_like(trend_actual, -0.004))
    dir_loss.eval()
    assert dir_loss.loss(pos_pred, trend_actual).item() < dir_loss.loss(neg_pred, trend_actual).item()


def test_decoupled_quantile_head_frees_outer_spread_grad_and_roundtrips_native_ckpt():
    from types import SimpleNamespace

    quantiles = QUANTILES
    linear = torch.nn.Linear(12, 7)
    tft_copper._initialize_tft_output_layer(SimpleNamespace(output_layer=linear), quantiles)
    ref_x = torch.randn(16, 5, 12)
    expected_out = linear(ref_x).detach()

    head = tft_copper._DecoupledQuantileHead(linear, median_idx=3)
    assert torch.allclose(head(ref_x), expected_out, atol=1e-6)

    # State dict exports canonical Linear weight+bias compatible with vanilla nn.Linear
    sd = head.state_dict()
    assert set(sd.keys()) == {"weight", "bias"}
    restored_linear = torch.nn.Linear(12, 7)
    restored_linear.load_state_dict(sd, strict=True)
    assert torch.allclose(restored_linear(ref_x), expected_out, atol=1e-6)

    # Reverse reload into _DecoupledQuantileHead works bit-for-bit
    head2 = tft_copper._DecoupledQuantileHead(torch.nn.Linear(12, 7), median_idx=3)
    head2.load_state_dict(sd, strict=True)
    assert torch.allclose(head2(ref_x), expected_out, atol=1e-6)

    # Backward pass: spread_bias gets meaningful amplified gradient relative to median_bias
    loss_fn = tft_copper.WeeklyASROPFLoss(
        quantiles,
        lambda_weekly_quantile=1.0,
        lambda_t1_quantile=0.20,
        lambda_subhorizon_quantile=0.15,
        lambda_drift_prior=0.15,
        lambda_directional=0.10,
        weekly_target_scale=0.03,
    )
    actual = torch.randn(16, 5) * 0.01
    out = head(ref_x)
    loss_val = loss_fn.loss(out, actual)
    loss_val.backward()
    assert head.spread_bias.grad is not None
    assert head.median_bias.grad is not None
    assert head.spread_bias.grad.abs().mean().item() > 1e-3


def test_weekly_loss_directional_handles_variable_and_constant_batches_without_cuda_sync():
    loss_fn = tft_copper.WeeklyASROPFLoss(
        QUANTILES,
        lambda_weekly_quantile=0.0,
        lambda_t1_quantile=0.0,
        lambda_subhorizon_quantile=0.0,
        lambda_drift_prior=0.0,
        lambda_directional=1.0,
        weekly_target_scale=0.02,
    )
    loss_fn.train()

    actual_var = torch.tensor([[0.01, 0.0, 0.0, 0.0, 0.0], [-0.01, 0.0, 0.0, 0.0, 0.0]])
    pred_good = _path_from_median(actual_var).requires_grad_(True)
    out_var = loss_fn.loss(pred_good, actual_var)
    out_var.backward()
    assert torch.isfinite(out_var)
    assert pred_good.grad is not None

    # Constant batch should follow un-demeaned fallback branch cleanly
    actual_const = torch.tensor([[0.01, 0.0, 0.0, 0.0, 0.0], [0.01, 0.0, 0.0, 0.0, 0.0]])
    pred_const = _path_from_median(actual_const).requires_grad_(True)
    out_const = loss_fn.loss(pred_const, actual_const)
    out_const.backward()
    assert torch.isfinite(out_const)
    assert pred_const.grad is not None
