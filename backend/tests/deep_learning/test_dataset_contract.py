import numpy as np
import pandas as pd
import pytest

from deep_learning.config import get_tft_config
from deep_learning.data.dataset import (
    _identity_target_normalizer,
    _resolve_num_workers,
    build_cv_folds,
    build_datasets,
    compute_dataset_split_bounds,
    create_train_dataloader,
    make_dataloader_generator,
)


def test_zero_workers_remains_zero_on_posix_for_reproducibility(monkeypatch):
    monkeypatch.setattr("deep_learning.data.dataset.os.name", "posix", raising=False)
    assert _resolve_num_workers(0) == 0


def test_tft_dataset_uses_identity_target_normalizer():
    pytest.importorskip("pytorch_forecasting")
    normalizer = _identity_target_normalizer()
    assert getattr(normalizer, "method", None) == "identity"
    assert getattr(normalizer, "center", None) is False
    assert getattr(normalizer, "transformation", None) is None


def test_build_datasets_enforces_chronological_purge_gaps():
    pytest.importorskip("pytorch_forecasting")
    n = 160
    df = pd.DataFrame(
        {
            "time_idx": np.arange(n, dtype=int),
            "group_id": "copper",
            "HG=F_ret1": np.sin(np.linspace(0, 10, n)).astype(np.float32) * 0.01,
            "day_of_week": (np.arange(n) % 5) / 4.0,
            "target": np.cos(np.linspace(0, 10, n)).astype(np.float32) * 0.01,
        }
    )
    cfg = get_tft_config()
    bounds = compute_dataset_split_bounds(df, cfg, purge_gap=5)
    tr_ds, va_ds, te_ds = build_datasets(df, ["HG=F_ret1"], ["day_of_week"], ["target"], cfg, purge_gap=5)

    tr_dl = tr_ds.to_dataloader(train=False, batch_size=len(tr_ds), num_workers=0)
    va_dl = va_ds.to_dataloader(train=False, batch_size=len(va_ds), num_workers=0)
    te_dl = te_ds.to_dataloader(train=False, batch_size=len(te_ds), num_workers=0)

    tr_x, _ = next(iter(tr_dl))
    va_x, _ = next(iter(va_dl))
    te_x, _ = next(iter(te_dl))

    tr_max_dec = int(tr_x["decoder_time_idx"].max())
    va_min_dec = int(va_x["decoder_time_idx"].min())
    va_max_dec = int(va_x["decoder_time_idx"].max())
    te_min_dec = int(te_x["decoder_time_idx"].min())

    assert tr_max_dec == bounds["train_cutoff"]
    assert va_min_dec - tr_max_dec == 6  # 5 unpredicted purge-gap bars in between
    assert va_max_dec <= bounds["val_cutoff"]
    assert te_min_dec - va_max_dec >= 6  # 5 unpredicted purge-gap bars in between


def test_per_seed_train_dataloader_is_isolated_from_other_seeds():
    pytest.importorskip("pytorch_forecasting")
    n = 140
    df = pd.DataFrame(
        {
            "time_idx": np.arange(n, dtype=int),
            "group_id": "copper",
            "HG=F_ret1": np.linspace(-0.02, 0.02, n, dtype=np.float32),
            "day_of_week": (np.arange(n) % 5) / 4.0,
            "target": np.linspace(-0.01, 0.01, n, dtype=np.float32),
        }
    )
    cfg = get_tft_config()
    tr_ds, _, _ = build_datasets(df, ["HG=F_ret1"], ["day_of_week"], ["target"], cfg)

    dl_137_a = create_train_dataloader(tr_ds, cfg, seed=137)
    first_137_a = [b[0]["decoder_time_idx"].clone() for b in dl_137_a]

    # Exhaust multiple epochs on seed 42 in between
    dl_42 = create_train_dataloader(tr_ds, cfg, seed=42)
    for _ in range(3):
        list(dl_42)

    dl_137_b = create_train_dataloader(tr_ds, cfg, seed=137)
    first_137_b = [b[0]["decoder_time_idx"].clone() for b in dl_137_b]

    assert len(first_137_a) == len(first_137_b)
    for a, b in zip(first_137_a, first_137_b):
        assert (a == b).all()
    assert make_dataloader_generator(137).initial_seed() == 137


def test_build_cv_folds_runs_per_fold_mrmr_without_leakage():
    pytest.importorskip("pytorch_forecasting")
    rng = np.random.default_rng(101)
    n = 200
    y = rng.normal(0.0, 0.02, size=n)
    df = pd.DataFrame(
        {
            "time_idx": np.arange(n, dtype=int),
            "group_id": "copper",
            "target": rng.normal(0.0, 0.01, size=n),
            "target_5d_log_return": y,
            "day_of_week": (np.arange(n) % 5) / 4.0,
            "f1": y * 0.5 + rng.normal(0.0, 0.01, size=n),
            "f2": -y * 0.4 + rng.normal(0.0, 0.01, size=n),
            "f3": rng.normal(0.0, 1.0, size=n),
            "f4": rng.normal(0.0, 1.0, size=n),
        }
    )
    cfg = get_tft_config()
    folds = build_cv_folds(
        df,
        ["f1", "f2", "f3", "f4"],
        ["day_of_week"],
        ["target"],
        cfg,
        n_folds=2,
        purge_gap=5,
        mrmr_top_k=2,
    )
    assert len(folds) == 2
    for tr_ds, va_ds in folds:
        assert len(tr_ds) > 0
        assert len(va_ds) > 0
        assert len(tr_ds.time_varying_unknown_reals) == 2


def test_precollated_dataloader_matches_native_dataloader_bit_for_bit():
    pytest.importorskip("pytorch_forecasting")
    import torch
    from torch.utils.data import DataLoader
    from pytorch_forecasting import TimeSeriesDataSet

    from deep_learning.data.dataset import create_dataloaders, create_train_dataloader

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

    fast_tr_dl = create_train_dataloader(tr_ds, cfg, seed=137)
    native_gen = make_dataloader_generator(137)
    native_tr_dl = tr_ds.to_dataloader(
        train=True,
        batch_size=cfg.training.batch_size,
        num_workers=0,
        shuffle=True,
        generator=native_gen,
    )
    assert isinstance(fast_tr_dl, DataLoader)
    assert isinstance(fast_tr_dl.dataset, TimeSeriesDataSet)
    assert type(fast_tr_dl).__name__ == "_PrecollatedTimeSeriesDataLoader"

    fast_batches = list(fast_tr_dl)
    native_batches = list(native_tr_dl)
    assert len(fast_batches) == len(native_batches)
    for (fx, fy), (nx, ny) in zip(fast_batches, native_batches):
        assert set(fx.keys()) == set(nx.keys())
        for k in fx:
            assert torch.equal(fx[k], nx[k])
        assert torch.equal(fy[0], ny[0])

    _, fast_va_dl, _ = create_dataloaders(tr_ds, va_ds, cfg=cfg)
    native_va_dl = va_ds.to_dataloader(train=False, batch_size=cfg.training.batch_size, num_workers=0)
    fast_va = list(fast_va_dl)
    native_va = list(native_va_dl)
    assert len(fast_va) == len(native_va)
    for (fx, fy), (nx, ny) in zip(fast_va, native_va):
        for k in fx:
            assert torch.equal(fx[k], nx[k])
        assert torch.equal(fy[0], ny[0])


def test_precollated_dataloader_falls_back_cleanly_for_mock_dataset():
    from dataclasses import replace
    from deep_learning.data.dataset import create_eval_dataloader

    calls = []

    class _MockDS:
        def __len__(self):
            return 10

        def _collate_fn(self, x):
            return x

        def to_dataloader(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise RuntimeError("synthetic_mock_no_batches")
            return "fallback_loader"

    cfg = replace(get_tft_config(), training=replace(get_tft_config().training, num_workers=0))
    assert create_eval_dataloader(_MockDS(), cfg) == "fallback_loader"
    assert len(calls) == 2


def test_precollated_dataloader_works_inside_lightning_trainer_fit_and_predict():
    pytest.importorskip("pytorch_forecasting")
    import lightning.pytorch as pl
    from dataclasses import replace
    from deep_learning.data.dataset import create_dataloaders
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
    cfg = replace(get_tft_config(), training=replace(get_tft_config().training, max_epochs=1))
    tr_ds, va_ds, _ = build_datasets(df, ["HG=F_ret1"], ["day_of_week"], ["target"], cfg)
    tr_dl, va_dl, _ = create_dataloaders(tr_ds, va_ds, cfg=cfg)
    mdl = create_tft_model(tr_ds, cfg, use_asro=True, weekly_target_scale=0.02)

    trainer = pl.Trainer(
        max_epochs=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(mdl, train_dataloaders=tr_dl, val_dataloaders=va_dl)
    out = mdl.predict(va_dl, mode="quantiles")
    assert out.shape[0] == len(va_ds)
