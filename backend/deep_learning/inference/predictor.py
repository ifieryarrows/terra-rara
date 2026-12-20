"""
TFT-ASRO Inference Pipeline.

Produces live multi-quantile predictions by:
    1. Assembling the latest feature vector from all data sources
    2. Running through the trained TFT model
    3. Formatting the output as a structured prediction dict

Designed to run in parallel with the existing XGBoost inference pipeline
for A/B comparison.
"""

from __future__ import annotations

import json
import inspect
import logging
import math
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import os
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
    category=UserWarning,
    module="sklearn",
)
warnings.filterwarnings(
    "ignore",
    message=".*is an instance of `nn.Module` and is already saved during checkpointing.*",
    category=UserWarning,
    module="lightning.pytorch.utilities",
)
warnings.filterwarnings(
    "ignore",
    category=DeprecationWarning,
    module="lightning.pytorch.utilities",
)
warnings.filterwarnings(
    "ignore",
    message=r"`isinstance\(treespec, LeafSpec\)` is deprecated.*",
    category=FutureWarning,
    module=r"lightning\.pytorch\.utilities\._pytree",
)
warnings.filterwarnings(
    "ignore",
    message=r".*does not have many workers which may be a bottleneck.*",
    category=UserWarning,
)

from deep_learning.config import TFTASROConfig, get_tft_config
from app.instruments import TARGET_DISPLAY_NAME, TARGET_SYMBOL
from deep_learning.contract import (
    FORECAST_CONTRACT_VERSION,
    RETURN_SPACE,
    TARGET_RETURN_TYPE,
)

logger = logging.getLogger(__name__)

# Suppress PyTorch Lightning promotional tips ("litlogger", "litmodels")
logging.getLogger("lightning.pytorch.utilities.rank_zero").setLevel(logging.WARNING)


class IncompatibleTFTCheckpointError(RuntimeError):
    """Raised when a checkpoint predates the weekly log-return contract."""


def _checkpoint_dataset_parameters(model: object) -> dict[str, Any]:
    """Return the fitted TimeSeriesDataSet contract stored in the checkpoint."""
    parameters = getattr(model, "dataset_parameters", None)
    if not isinstance(parameters, Mapping):
        hparams = getattr(model, "hparams", None)
        if isinstance(hparams, Mapping):
            parameters = hparams.get("dataset_parameters")
        else:
            parameters = getattr(hparams, "dataset_parameters", None)
    if not isinstance(parameters, Mapping):
        raise IncompatibleTFTCheckpointError(
            "Incompatible TFT checkpoint: fitted dataset parameters are missing. Retraining required."
        )
    parameters = dict(parameters)

    required = {
        "time_varying_unknown_reals",
        "time_varying_known_reals",
        "max_encoder_length",
        "max_prediction_length",
    }
    missing = sorted(required - set(parameters))
    if missing:
        raise IncompatibleTFTCheckpointError(
            "Incompatible TFT checkpoint: incomplete fitted dataset parameters "
            f"({', '.join(missing)}). Retraining required."
        )
    return parameters


def _checkpoint_feature_contract(
    parameters: dict[str, Any],
) -> tuple[list[str], list[str]]:
    """Extract the exact real-valued feature order fitted during training."""
    unknown = [str(name) for name in parameters["time_varying_unknown_reals"]]
    known = [str(name) for name in parameters["time_varying_known_reals"]]
    if not unknown:
        raise IncompatibleTFTCheckpointError(
            "Incompatible TFT checkpoint: fitted unknown feature list is empty. Retraining required."
        )
    if len(unknown) != len(set(unknown)) or len(known) != len(set(known)):
        raise IncompatibleTFTCheckpointError(
            "Incompatible TFT checkpoint: fitted feature lists contain duplicates. Retraining required."
        )
    overlap = sorted(set(unknown) & set(known))
    if overlap:
        raise IncompatibleTFTCheckpointError(
            "Incompatible TFT checkpoint: known and unknown feature lists overlap "
            f"({', '.join(overlap[:5])}). Retraining required."
        )
    return unknown, known


class TFTPredictor:
    """
    Stateful predictor that holds the loaded model and PCA transformer.
    Thread-safe for read-only inference (no internal mutation after init).
    """

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        cfg: Optional[TFTASROConfig] = None,
    ):
        from app.state_machines import TFTPredictorLifecycleMachine

        self.cfg = cfg or get_tft_config()
        self._checkpoint_path = checkpoint_path or self.cfg.training.best_model_path
        self._model = None
        self._pca = None
        self._lifecycle = TFTPredictorLifecycleMachine()
        self._direction_sign_multiplier = 1
        self._daily_sign_multiplier = 1
        self._weekly_sign_threshold = 0.0
        self._weekly_magnitude_scale = 1.0
        self._weekly_median_cap: Optional[float] = None
        self._weekly_direction_model: dict = {}
        self._weekly_interval_scale = 1.0
        self._weekly_interval_conditioning: dict = {}
        self._monotonic_quantile_transform: bool = False
        self._ensemble_checkpoint_names: list[str] = []
        self._ensemble_models: list = []
        self._expected_ensemble_size: Optional[int] = None
        self._hybrid_blend: dict = {}
        self._foundation_prior: dict = {}
        self._har_gjr: dict = {}
        self._tactical_5d: dict = {}

    @property
    def _hub_checked(self) -> bool:
        return self._lifecycle.hub_checked

    @_hub_checked.setter
    def _hub_checked(self, value: bool) -> None:
        self._lifecycle.hub_checked = bool(value)

    @property
    def _metadata_checked(self) -> bool:
        return self._lifecycle.metadata_checked

    @_metadata_checked.setter
    def _metadata_checked(self, value: bool) -> None:
        self._lifecycle.metadata_checked = bool(value)

    @property
    def lifecycle_state(self) -> str:
        return self._lifecycle.state.value

    def _ensure_local_artifacts(self) -> None:
        """Download checkpoint from HF Hub if not present locally."""
        if self._hub_checked:
            return
        self._hub_checked = True

        try:
            from deep_learning.models.hub import validate_tft_artifact_set

            if validate_tft_artifact_set(Path(self._checkpoint_path).parent):
                self._lifecycle.mark_artifacts_ready()
                return
        except Exception as exc:
            logger.debug("TFT artifact validation skipped before Hub download: %s", exc)

        if Path(self._checkpoint_path).exists():
            logger.info(
                "TFT checkpoint exists but companion artifacts are incomplete; attempting HF Hub refresh"
            )
        else:
            logger.info("TFT checkpoint not present locally; attempting HF Hub download")

        try:
            from deep_learning.models.hub import download_tft_artifacts

            tft_dir = Path(self._checkpoint_path).parent
            downloaded = download_tft_artifacts(
                local_dir=tft_dir,
                repo_id=self.cfg.training.hf_model_repo,
            )
            if downloaded:
                self._lifecycle.mark_artifacts_ready()
                logger.info("TFT artifact set downloaded/refreshed from HF Hub")
            else:
                self._lifecycle.mark_degraded("hub_artifacts_unavailable")
                logger.warning("TFT artifact set not available on HF Hub")
            return
        except Exception as exc:
            self._lifecycle.mark_degraded(str(exc))
            logger.warning("HF Hub download attempt failed: %s", exc)

    @property
    def model(self):
        if self._model is None:
            self._ensure_local_artifacts()
            if not Path(self._checkpoint_path).exists():
                self._lifecycle.mark_degraded("checkpoint_missing")
                raise FileNotFoundError(
                    f"TFT checkpoint not found: {self._checkpoint_path}"
                )
            self._validate_checkpoint_contract()
            from deep_learning.models.tft_copper import load_tft_model
            self._model = load_tft_model(self._checkpoint_path)
            self._lifecycle.mark_model_loaded()
        return self._model

    def _validate_checkpoint_contract(self) -> None:
        if self._metadata_checked:
            return

        metadata_path = Path(self._checkpoint_path).parent / "tft_metadata.json"
        try:
            from deep_learning.models.hub import validate_artifact_manifest

            if not validate_artifact_manifest(metadata_path.parent):
                raise IncompatibleTFTCheckpointError(
                    "Incompatible TFT checkpoint: missing or invalid artifact manifest. Retraining required."
                )
        except IncompatibleTFTCheckpointError:
            raise
        except Exception as exc:
            raise IncompatibleTFTCheckpointError(
                f"Incompatible TFT checkpoint: artifact manifest validation failed ({exc}). Retraining required."
            ) from exc

        if not metadata_path.exists():
            raise IncompatibleTFTCheckpointError(
                "Incompatible TFT checkpoint: missing weekly_log_v1 metadata. Retraining required."
            )

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise IncompatibleTFTCheckpointError(
                f"Incompatible TFT checkpoint: unreadable metadata ({exc}). Retraining required."
            ) from exc

        config = metadata.get("config") or {}
        version = metadata.get("forecast_contract_version") or config.get("forecast_contract_version")
        target_return_type = metadata.get("target_return_type") or config.get("target_return_type")
        primary_horizon = metadata.get("primary_horizon_days") or config.get("primary_horizon_days")
        return_space = metadata.get("return_space") or config.get("return_space")

        if (
            version != FORECAST_CONTRACT_VERSION
            or target_return_type != TARGET_RETURN_TYPE
            or int(primary_horizon or 0) != self.cfg.forecast.primary_horizon_days
            or return_space != RETURN_SPACE
        ):
            raise IncompatibleTFTCheckpointError(
                "Incompatible TFT checkpoint: expected weekly_log_v1 contract. Retraining required."
            )
        direction_calibration = metadata.get("direction_calibration") or {}
        multiplier = int(direction_calibration.get("direction_sign_multiplier", 1))
        if multiplier not in (-1, 1):
            raise IncompatibleTFTCheckpointError(
                "Incompatible TFT checkpoint: invalid validation-fitted direction calibration. Retraining required."
            )
        self._direction_sign_multiplier = multiplier
        # T+1-only validation flips are not promoted: the fixed OOS replay
        # showed that they can reverse a useful live/test direction.
        self._daily_sign_multiplier = 1
        weekly_sign_threshold = float(direction_calibration.get("weekly_sign_threshold", 0.0))
        if not np.isfinite(weekly_sign_threshold) or abs(weekly_sign_threshold) > 0.25:
            raise IncompatibleTFTCheckpointError(
                "Incompatible TFT checkpoint: invalid validation-fitted weekly sign threshold. Retraining required."
            )
        self._weekly_sign_threshold = weekly_sign_threshold
        magnitude_cal = metadata.get("magnitude_calibration") or {}
        weekly_magnitude_scale = float(
            direction_calibration.get(
                "weekly_magnitude_scale",
                magnitude_cal.get("scale", 1.0),
            )
            or 1.0
        )
        if not np.isfinite(weekly_magnitude_scale) or weekly_magnitude_scale <= 0.0 or weekly_magnitude_scale > 5.0:
            raise IncompatibleTFTCheckpointError(
                "Incompatible TFT checkpoint: invalid validation-fitted weekly magnitude scale. Retraining required."
            )
        self._weekly_magnitude_scale = weekly_magnitude_scale
        raw_cap = config.get(
            "weekly_median_cap",
            (metadata.get("target_scale_audit") or {}).get(
                "weekly_median_cap",
                metadata.get("weekly_median_cap"),
            ),
        )
        if raw_cap is not None:
            cap_val = float(raw_cap)
            if not np.isfinite(cap_val) or cap_val <= 0.0:
                raise IncompatibleTFTCheckpointError(
                    "Incompatible TFT checkpoint: invalid training weekly_median_cap. Retraining required."
                )
            self._weekly_median_cap = cap_val
        else:
            self._weekly_median_cap = None
        weekly_direction_model = metadata.get("weekly_direction_model") or {}
        if weekly_direction_model.get("enabled"):
            required_fields = {"feature_names", "mean", "scale", "coef", "intercept"}
            if not required_fields.issubset(weekly_direction_model):
                raise IncompatibleTFTCheckpointError(
                    "Incompatible TFT checkpoint: incomplete weekly direction model. Retraining required."
                )
            self._weekly_direction_model = weekly_direction_model
        else:
            self._weekly_direction_model = {}
        interval_calibration = metadata.get("interval_calibration") or {}
        interval_scale = float(interval_calibration.get("weekly_interval_scale", 1.0))
        if not np.isfinite(interval_scale) or interval_scale <= 0.0:
            raise IncompatibleTFTCheckpointError(
                "Incompatible TFT checkpoint: invalid validation-fitted weekly interval scale. Retraining required."
            )
        self._weekly_interval_scale = interval_scale
        if interval_calibration.get("weekly_interval_conditioning_enabled"):
            conditioning_feature = str(
                interval_calibration.get("weekly_interval_conditioning_feature", "")
            ).strip()
            conditioning_reference = float(
                interval_calibration.get("weekly_interval_conditioning_reference", 0.0)
            )
            conditioning_power = float(
                interval_calibration.get("weekly_interval_conditioning_power", 0.35)
            )
            min_factor = float(
                interval_calibration.get("weekly_interval_conditioning_min_factor", 0.5)
            )
            max_factor = float(
                interval_calibration.get("weekly_interval_conditioning_max_factor", 2.0)
            )
            min_scale = float(
                interval_calibration.get("weekly_interval_conditioning_min_scale", 0.20)
            )
            max_scale = float(
                interval_calibration.get("weekly_interval_conditioning_max_scale", 2.50)
            )
            if (
                not conditioning_feature
                or not np.isfinite(conditioning_reference)
                or conditioning_reference <= 1e-12
                or not np.isfinite(conditioning_power)
                or min_factor <= 0.0
                or max_factor < min_factor
                or min_scale <= 0.0
                or max_scale < min_scale
            ):
                raise IncompatibleTFTCheckpointError(
                    "Incompatible TFT checkpoint: invalid validation-fitted weekly interval conditioning. Retraining required."
                )
            self._weekly_interval_conditioning = {
                "feature": conditioning_feature,
                "reference": conditioning_reference,
                "power": conditioning_power,
                "min_factor": min_factor,
                "max_factor": max_factor,
                "min_scale": min_scale,
                "max_scale": max_scale,
            }
        else:
            self._weekly_interval_conditioning = {}
        self._monotonic_quantile_transform = bool(
            config.get("monotonic_quantile_transform")
            or metadata.get("monotonic_quantile_transform")
        )
        raw_ensemble = metadata.get("ensemble_checkpoints") or []
        self._ensemble_checkpoint_names = (
            [str(name) for name in raw_ensemble if name]
            if isinstance(raw_ensemble, list)
            else []
        )
        meta_test_metrics = metadata.get("test_metrics") if isinstance(metadata.get("test_metrics"), dict) else {}
        expected_ens = meta_test_metrics.get("ensemble_size")
        self._expected_ensemble_size = int(expected_ens) if expected_ens is not None else None
        raw_hybrid = metadata.get("hybrid_blend") or {}
        self._hybrid_blend = dict(raw_hybrid) if isinstance(raw_hybrid, dict) else {}
        raw_foundation = metadata.get("foundation_prior") or {}
        self._foundation_prior = dict(raw_foundation) if isinstance(raw_foundation, dict) else {}
        raw_har = metadata.get("har_gjr") or {}
        self._har_gjr = dict(raw_har) if isinstance(raw_har, dict) else {}
        raw_tactical = metadata.get("tactical_5d") or {}
        self._tactical_5d = dict(raw_tactical) if isinstance(raw_tactical, dict) else {}
        self._metadata_checked = True

    def _load_ensemble_models(self) -> list:
        primary = self.model
        expected_size = getattr(self, "_expected_ensemble_size", None)
        if not self._ensemble_checkpoint_names or not self._checkpoint_path:
            if expected_size is not None and int(expected_size) > 1:
                raise IncompatibleTFTCheckpointError(
                    f"Incomplete TFT ensemble: expected {int(expected_size)} checkpoints, loaded 1."
                )
            return [primary]
        if len(self._ensemble_models) > 1:
            return self._ensemble_models
        ckpt_dir = Path(self._checkpoint_path).parent
        primary_name = Path(self._checkpoint_path).name
        from deep_learning.models.tft_copper import load_tft_model

        models = [primary]
        for name in self._ensemble_checkpoint_names:
            if not name or name == primary_name:
                continue
            candidate = ckpt_dir / name
            if not candidate.exists():
                raise IncompatibleTFTCheckpointError(
                    f"Missing required TFT ensemble checkpoint: {candidate}. Retraining required."
                )
            try:
                models.append(load_tft_model(str(candidate)))
            except Exception as exc:
                raise IncompatibleTFTCheckpointError(
                    f"Failed to load TFT ensemble checkpoint {candidate}: {exc}"
                ) from exc
        if expected_size is not None and int(expected_size) > len(models):
            raise IncompatibleTFTCheckpointError(
                f"Incomplete TFT ensemble: expected {int(expected_size)} checkpoints, loaded {len(models)}."
            )
        self._ensemble_models = models
        return models

    @property
    def pca(self):
        if self._pca is None:
            self._ensure_local_artifacts()
            pca_path = self.cfg.embedding.pca_model_path
            if Path(pca_path).exists():
                from deep_learning.data.embeddings import load_pca
                self._pca = load_pca(pca_path)
        return self._pca

    def predict(
        self,
        session,
        symbol: str = TARGET_SYMBOL,
        include_explain: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate a TFT-ASRO prediction for the given symbol.

        Non-intrusively checks PriceBar freshness for the target. If older
        than the freshness threshold, flags the forecast as stale/unhealthy
        without triggering inline ingestion (preserving HTTP API worker separation).

        When ``include_explain`` is true the result additionally carries an
        ``explain`` key with the per-forecast VSN/attention payload for the
        latest encoder window, or ``None`` when it cannot be built; building
        an explanation is best-effort and never fails the prediction.

        Returns a dict with:
            - predicted_return_median, q10, q90
            - predicted_price_median, q10, q90
            - confidence_band_96
            - volatility_estimate
            - quantiles (all 7)
            - model_info
            - instrument:          {"symbol": "HG=F", "kind": "futures", "name": ...}
            - reference_price_date
            - baseline_staleness_days (int, 0 = fresh)
            - explain (only when include_explain=True)
        """
        from deep_learning.data.feature_store import build_tft_dataframe
        from deep_learning.data.future_frame import build_future_decoder_rows
        from deep_learning.models.tft_copper import format_prediction
        from pytorch_forecasting import TimeSeriesDataSet

        # 1. Pre-flight: check PriceBar freshness
        staleness_days, is_stale = self._check_price_freshness(session, symbol)

        # A TFT checkpoint is fitted against an exact feature order, category
        # encoder and set of scalers.  Re-running MRMR on a rolling live window
        # can choose a different feature set even though all training features
        # are still available.  Load the fitted dataset contract before feature
        # assembly and use it as the sole inference schema.
        try:
            model = self.model
            dataset_parameters = _checkpoint_dataset_parameters(model)
            checkpoint_unknown, checkpoint_known = _checkpoint_feature_contract(
                dataset_parameters
            )
        except IncompatibleTFTCheckpointError as exc:
            logger.warning("TFT checkpoint incompatible: %s", exc)
            return self._degraded_retrain_required(str(exc))

        needs_news = any(
            name.startswith(("emb_pca_", "sent_", "sentiment_", "event_", "evt_"))
            or name in {"news_count", "material_news_count", "after_close_news_count", "days_since_last_material_news", "stale_sentiment_flag"}
            for name in checkpoint_unknown
        )
        inference_cfg = replace(
            self.cfg,
            feature_store=replace(
                self.cfg.feature_store,
                mrmr_top_k=0,
                include_news_features=bool(needs_news or self.cfg.feature_store.include_news_features),
            ),
        )

        (
            master_df,
            tv_unknown,
            tv_known,
            _target_cols,
            last_known_price,
        ) = build_tft_dataframe(session, inference_cfg, drop_missing_target=False)
        missing_checkpoint_features = [
            name
            for name in checkpoint_known + checkpoint_unknown
            if name not in master_df.columns
        ]
        if missing_checkpoint_features:
            # One-shot atomic self-heal: download to staging directory, validate
            # full artifact set before replacing cached files in-place.
            try:
                import shutil
                import tempfile
                from deep_learning.models.hub import (
                    download_tft_artifacts,
                    validate_tft_artifact_set,
                )

                tft_dir = Path(self._checkpoint_path).parent
                tft_dir.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(
                    dir=str(tft_dir.parent),
                    prefix=".tft_refresh_",
                ) as tmp_stage:
                    stage_dir = Path(tmp_stage)
                    refreshed = download_tft_artifacts(
                        local_dir=stage_dir,
                        repo_id=self.cfg.training.hf_model_repo,
                        force_all=True,
                    )
                    if refreshed and validate_tft_artifact_set(stage_dir):
                        for item in stage_dir.iterdir():
                            if item.is_file():
                                shutil.copy2(item, tft_dir / item.name)
                        self._model = None
                        self._ensemble_models = []
                        self._pca = None
                        self._metadata_checked = False
                        model = self.model
                        dataset_parameters = _checkpoint_dataset_parameters(model)
                        checkpoint_unknown, checkpoint_known = _checkpoint_feature_contract(
                            dataset_parameters
                        )
                        missing_checkpoint_features = [
                            name
                            for name in checkpoint_known + checkpoint_unknown
                            if name not in master_df.columns
                        ]
            except Exception as refresh_exc:
                logger.warning(
                    "Forced HF Hub checkpoint refresh after feature mismatch failed: %s",
                    refresh_exc,
                )

        if missing_checkpoint_features:
            message = (
                "Incompatible live TFT features: checkpoint features are missing "
                f"({', '.join(missing_checkpoint_features[:10])}). "
                "Retraining or data repair required."
            )
            logger.warning(message)
            return self._degraded_retrain_required(message)
        logger.info(
            "TFT inference feature contract: checkpoint unknown=%d known=%d; raw unknown=%d known=%d",
            len(checkpoint_unknown),
            len(checkpoint_known),
            len(tv_unknown),
            len(tv_known),
        )
        tv_unknown = checkpoint_unknown
        tv_known = checkpoint_known

        # Track feature freshness separately from the baseline close. In live
        # inference the feature frame keeps the final bar with a dummy target,
        # while training still drops it.
        feature_last_date: Optional[str] = None
        try:
            if hasattr(master_df.index, "max"):
                last_date = master_df.index.max()
                feature_last_date = self._date_label(last_date)
        except Exception:
            feature_last_date = None

        baseline_price, reference_price_date = self._latest_price_baseline(
            session,
            symbol,
            fallback_price=last_known_price,
            fallback_date=feature_last_date,
        )

        logger.info(
            "TFT predict: baseline_price=%.4f reference_price_date=%s "
            "feature_last_date=%s baseline_staleness_days=%s for %s",
            baseline_price,
            reference_price_date,
            feature_last_date,
            staleness_days,
            symbol,
        )

        encoder_length = int(dataset_parameters["max_encoder_length"])
        prediction_length = int(dataset_parameters["max_prediction_length"])

        history = master_df.tail(encoder_length).copy()
        future = build_future_decoder_rows(history, prediction_length, self.cfg)
        recent = pd.concat([history, future], axis=0)
        if len(recent) < encoder_length + 1:
            return {"error": f"Insufficient data: {len(recent)} rows, need {encoder_length + 1}"}

        recent["time_idx"] = np.arange(len(recent))

        try:
            ds = TimeSeriesDataSet.from_parameters(
                dataset_parameters,
                recent,
                predict=True,
                stop_randomization=True,
            )
        except Exception as exc:
            logger.error("Failed to create inference dataset: %s", exc)
            return {"error": str(exc)}

        dl = ds.to_dataloader(train=False, batch_size=1, num_workers=0)

        try:
            ensemble_models = self._load_ensemble_models()
        except IncompatibleTFTCheckpointError as ens_err:
            logger.warning("TFT ensemble incomplete/incompatible: %s", ens_err)
            return self._degraded_retrain_required(str(ens_err))
        except Exception as ens_exc:
            logger.debug("Using primary TFT model only: %s", ens_exc)
            ensemble_models = [model]

        try:
            import torch
            from deep_learning.training.metrics import monotonic_quantiles_np

            quantiles_tuple = tuple(self.cfg.model.quantiles)
            median_idx = len(quantiles_tuple) // 2

            member_preds = []
            all_members_ordered = True
            for member_model in ensemble_models:
                member_predict_kwargs: Dict[str, Any] = {"mode": "quantiles"}
                try:
                    predict_parameters = inspect.signature(member_model.predict).parameters
                except (TypeError, ValueError):
                    predict_parameters = {}
                if "trainer_kwargs" in predict_parameters:
                    # Allocate a fresh dict per member because pytorch_forecasting mutates
                    # trainer_kwargs["callbacks"] in place across predict() calls.
                    member_predict_kwargs["trainer_kwargs"] = {"logger": False}
                pred_tensor = member_model.predict(dl, **member_predict_kwargs)
                if isinstance(pred_tensor, torch.Tensor):
                    member_arr = pred_tensor.cpu().numpy()
                else:
                    member_arr = np.array(pred_tensor)
                if member_arr.ndim == 3:
                    member_sample = member_arr[0]
                elif member_arr.ndim == 2:
                    member_sample = member_arr
                else:
                    member_sample = member_arr.reshape(1, -1)
                member_sample = np.asarray(member_sample, dtype=np.float64)
                emits_ordered = bool(
                    getattr(getattr(member_model, "loss", None), "emits_ordered_quantiles", False)
                )
                is_logits = bool(
                    self._monotonic_quantile_transform
                    or getattr(getattr(member_model, "loss", None), "__class__", type(None)).__name__
                    == "WeeklyASROPFLoss"
                    or (
                        member_sample.ndim == 2
                        and member_sample.shape[-1] > 1
                        and np.any(np.diff(member_sample, axis=-1) < -1e-12)
                    )
                )
                if not emits_ordered and (len(ensemble_models) > 1 or is_logits):
                    member_sample = monotonic_quantiles_np(
                        member_sample[None, ...],
                        median_idx=median_idx,
                    )[0]
                elif not emits_ordered and not is_logits:
                    all_members_ordered = False
                member_preds.append(member_sample)

            pred_for_format = (
                np.mean(np.stack(member_preds, axis=0), axis=0)
                if len(member_preds) > 1
                else member_preds[0]
            )

            h_diag = min(int(self.cfg.forecast.primary_horizon_days), int(pred_for_format.shape[0]))
            tft_raw_weekly_ret: Optional[float] = (
                float(pred_for_format[:h_diag, median_idx].sum()) if h_diag > 0 else None
            )
            if tft_raw_weekly_ret is not None and not math.isfinite(tft_raw_weekly_ret):
                tft_raw_weekly_ret = None

            ridge_weekly_ret: Optional[float] = None
            vol_regime_gate_info: Optional[dict[str, Any]] = None
            hybrid_applied = False

            if self._hybrid_blend.get("enabled") and not master_df.empty:
                from deep_learning.calibration.hybrid import (
                    apply_theta_hybrid_shift_to_path,
                    predict_causal_linear_prior_details,
                    resolve_hybrid_prior_values,
                )

                origin_idx = np.array([len(master_df) - 1], dtype=int)
                prior_scalar: Optional[float] = None
                if self._hybrid_blend.get("prior_type") == "causal_linear_ridge":
                    details = predict_causal_linear_prior_details(
                        master_df,
                        origin_idx,
                        self._hybrid_blend.get("linear_prior"),
                    )
                    if isinstance(details, dict):
                        blended_arr = details.get("blended")
                        if blended_arr is not None and len(blended_arr) > 0 and np.isfinite(float(blended_arr[0])):
                            prior_scalar = float(blended_arr[0])
                        if details.get("vol_regime_enabled"):
                            g_arr = details.get("gate_high_vol")
                            lo_arr = details.get("low_vol_return")
                            hi_arr = details.get("high_vol_return")
                            if (
                                g_arr is not None and len(g_arr) > 0 and math.isfinite(float(g_arr[0]))
                                and lo_arr is not None and len(lo_arr) > 0 and math.isfinite(float(lo_arr[0]))
                                and hi_arr is not None and len(hi_arr) > 0 and math.isfinite(float(hi_arr[0]))
                                and prior_scalar is not None
                            ):
                                g_val = float(g_arr[0])
                                p_lo_val = float(lo_arr[0])
                                p_hi_val = float(hi_arr[0])
                                active_branch = (
                                    "high_vol_mean_reversion"
                                    if g_val >= 0.60
                                    else ("low_vol_miners_spread" if g_val <= 0.40 else "balanced_transition")
                                )
                                vol_regime_gate_info = {
                                    "enabled": True,
                                    "gate_high_vol": round(g_val, 4),
                                    "gate_high_vol_pct": round(g_val * 100.0, 1),
                                    "active_branch": active_branch,
                                    "low_vol_return": round(p_lo_val, 6),
                                    "high_vol_return": round(p_hi_val, 6),
                                    "blended_return": round(prior_scalar, 6),
                                    "branches_disagree": bool(
                                        (p_lo_val > 0.001 and p_hi_val < -0.001)
                                        or (p_lo_val < -0.001 and p_hi_val > 0.001)
                                    ),
                                }
                    if prior_scalar is None:
                        prior_arr = resolve_hybrid_prior_values(
                            master_df,
                            origin_idx,
                            self._hybrid_blend,
                        )
                        if prior_arr is not None and len(prior_arr) > 0 and np.isfinite(float(prior_arr[0])):
                            prior_scalar = float(prior_arr[0])
                else:
                    prior_arr = resolve_hybrid_prior_values(
                        master_df,
                        origin_idx,
                        self._hybrid_blend,
                    )
                    if prior_arr is not None and len(prior_arr) > 0 and np.isfinite(float(prior_arr[0])):
                        prior_scalar = float(prior_arr[0])

                if prior_scalar is not None and math.isfinite(prior_scalar):
                    ridge_weekly_ret = prior_scalar
                    hybrid_applied = True
                    if "already_ordered" in inspect.signature(apply_theta_hybrid_shift_to_path).parameters:
                        pred_for_format = apply_theta_hybrid_shift_to_path(
                            pred_for_format,
                            prior_scalar,
                            hybrid_blend=self._hybrid_blend,
                            quantiles=quantiles_tuple,
                            horizon=int(self.cfg.forecast.primary_horizon_days),
                            already_ordered=all_members_ordered,
                        )
                    elif all_members_ordered:
                        w_theta = float(np.clip(float(self._hybrid_blend.get("w_theta", 0.0) or 0.0), 0.0, 1.0))
                        w_tft = 1.0 - w_theta
                        tft_tr_mu = float(self._hybrid_blend.get("tft_train_mean", 0.0) or 0.0)
                        if not np.isfinite(tft_tr_mu):
                            tft_tr_mu = 0.0
                        tft_scale = float(self._hybrid_blend.get("tft_scale", 1.0) or 1.0)
                        if not np.isfinite(tft_scale) or tft_scale <= 0.0:
                            tft_scale = 1.0
                        h = min(int(self.cfg.forecast.primary_horizon_days), pred_for_format.shape[0])
                        if w_theta > 0.0 and h > 0:
                            tft_med = float(pred_for_format[:h, median_idx].sum())
                            tft_adj = (tft_med - tft_tr_mu) * tft_scale
                            blended = w_tft * tft_adj + w_theta * prior_scalar
                            delta_per_day = (blended - tft_med) / float(max(h, 1))
                            pred_for_format[:h, :] = pred_for_format[:h, :] + delta_per_day
                    else:
                        pred_for_format = apply_theta_hybrid_shift_to_path(
                            pred_for_format,
                            prior_scalar,
                            hybrid_blend=self._hybrid_blend,
                            quantiles=quantiles_tuple,
                            horizon=int(self.cfg.forecast.primary_horizon_days),
                        )

            foundation_applied = False
            chronos_weekly_ret: Optional[float] = None
            if (
                self._foundation_prior.get("enabled")
                and "target_close" in master_df.columns
                and not master_df.empty
            ):
                try:
                    from deep_learning.calibration.foundation_prior import (
                        CHRONOS2_MODEL_ID,
                        apply_foundation_prior_to_ordered_path,
                        predict_chronos2_weekly_log_quantiles,
                    )

                    fnd_cfg = getattr(self.cfg, "foundation_prior", None)
                    fnd_closes = pd.to_numeric(
                        master_df["target_close"], errors="coerce"
                    ).to_numpy(dtype=np.float64)
                    fnd_q = predict_chronos2_weekly_log_quantiles(
                        fnd_closes,
                        [len(fnd_closes) - 1],
                        horizon=int(self.cfg.forecast.primary_horizon_days),
                        context_len=int(
                            self._foundation_prior.get(
                                "context_len",
                                getattr(fnd_cfg, "context_len", 252),
                            )
                        ),
                        batch_size=1,
                        model_id=str(
                            self._foundation_prior.get(
                                "model_id",
                                getattr(fnd_cfg, "model_id", CHRONOS2_MODEL_ID),
                            )
                        ),
                    )
                    if fnd_q is not None and np.isfinite(fnd_q[0]).all():
                        chronos_val = float(fnd_q[0][median_idx])
                        if math.isfinite(chronos_val):
                            chronos_weekly_ret = chronos_val
                        if not all_members_ordered:
                            pred_for_format = monotonic_quantiles_np(
                                pred_for_format[None, ...],
                                median_idx=median_idx,
                            )[0]
                            all_members_ordered = True
                        pred_for_format = apply_foundation_prior_to_ordered_path(
                            pred_for_format,
                            fnd_q[0],
                            foundation_prior=self._foundation_prior,
                            quantiles=quantiles_tuple,
                            horizon=int(self.cfg.forecast.primary_horizon_days),
                        )
                        foundation_applied = True
                except Exception as fnd_pred_exc:
                    logger.warning(
                        "Live foundation prior skipped (fail-open): %s",
                        fnd_pred_exc,
                    )

            if int(self._direction_sign_multiplier) != 1:
                from deep_learning.training.metrics import apply_direction_sign_multiplier_np

                pred_for_format = apply_direction_sign_multiplier_np(
                    pred_for_format,
                    self._direction_sign_multiplier,
                )
            if abs(self._weekly_sign_threshold) > 1e-12:
                from deep_learning.training.metrics import apply_weekly_sign_correction_np

                pred_for_format = apply_weekly_sign_correction_np(
                    pred_for_format[None, ...],
                    self._weekly_sign_threshold,
                    horizon=self.cfg.forecast.primary_horizon_days,
                )[0]
            if self._weekly_direction_model:
                from deep_learning.training.direction_model import (
                    apply_weekly_direction_model,
                    predict_weekly_direction,
                )

                latest_time_idx = int(master_df["time_idx"].iloc[-1])
                direction_probability = predict_weekly_direction(
                    self._weekly_direction_model,
                    master_df,
                    start_exclusive=latest_time_idx - 1,
                    end_inclusive=latest_time_idx,
                )
                if len(direction_probability) != 1:
                    raise IncompatibleTFTCheckpointError(
                        "Weekly direction model could not score the latest forecast origin. Retraining required."
                    )
                pred_for_format = apply_weekly_direction_model(
                    pred_for_format[None, ...],
                    direction_probability,
                    threshold=float(self._weekly_direction_model.get("decision_threshold", 0.50)),
                    horizon=self.cfg.forecast.primary_horizon_days,
                )[0]
            if abs(self._weekly_magnitude_scale - 1.0) > 1e-6:
                from deep_learning.training.metrics import apply_weekly_magnitude_scale_np

                pred_for_format = apply_weekly_magnitude_scale_np(
                    pred_for_format[None, ...],
                    self._weekly_magnitude_scale,
                    quantiles=tuple(self.cfg.model.quantiles),
                )[0]
            if self._weekly_interval_conditioning:
                from deep_learning.training.metrics import apply_weekly_interval_scale_np

                conditioning_feature = self._weekly_interval_conditioning["feature"]
                if conditioning_feature not in master_df.columns:
                    raise IncompatibleTFTCheckpointError(
                        "Weekly interval conditioning feature is missing from live features. Retraining required."
                    )
                conditioning_value = pd.to_numeric(
                    pd.Series([master_df.iloc[-1][conditioning_feature]]),
                    errors="coerce",
                ).to_numpy(dtype=np.float64)
                pred_for_format = apply_weekly_interval_scale_np(
                    pred_for_format[None, ...],
                    self._weekly_interval_scale,
                    quantiles=tuple(self.cfg.model.quantiles),
                    conditioning_values=conditioning_value,
                    conditioning_reference=self._weekly_interval_conditioning["reference"],
                    conditioning_power=self._weekly_interval_conditioning["power"],
                    conditioning_min_factor=self._weekly_interval_conditioning["min_factor"],
                    conditioning_max_factor=self._weekly_interval_conditioning["max_factor"],
                    conditioning_min_scale=self._weekly_interval_conditioning["min_scale"],
                    conditioning_max_scale=self._weekly_interval_conditioning["max_scale"],
                )[0]
            elif self._weekly_interval_scale != 1.0:
                from deep_learning.training.metrics import apply_weekly_interval_scale_np

                pred_for_format = apply_weekly_interval_scale_np(
                    pred_for_format[None, ...],
                    self._weekly_interval_scale,
                    quantiles=tuple(self.cfg.model.quantiles),
                )[0]
            if self._weekly_median_cap is not None and self._weekly_median_cap > 0.0:
                from deep_learning.training.metrics import apply_weekly_median_cap_np

                effective_horizon = min(
                    int(self.cfg.forecast.primary_horizon_days),
                    int(pred_for_format.shape[0]),
                )
                if effective_horizon > 0:
                    pred_for_format = apply_weekly_median_cap_np(
                        pred_for_format[None, ...],
                        weekly_median_cap=self._weekly_median_cap,
                        quantiles=tuple(self.cfg.model.quantiles),
                        horizon=effective_horizon,
                        already_ordered=all_members_ordered,
                    )[0][0]

        except IncompatibleTFTCheckpointError as exc:
            logger.warning("TFT checkpoint incompatible: %s", exc)
            return self._degraded_retrain_required(str(exc))
        except Exception as exc:
            logger.error("TFT prediction failed: %s", exc)
            return {"error": str(exc)}

        conformal_artifact = self._load_conformal_artifact()
        conformal_adjustment = self._conformal_adjustment_for_latest_regime(master_df)
        latest_realized_vol = None
        if "realized_vol_20d" in master_df.columns and not master_df.empty:
            val_vol = pd.to_numeric(master_df.iloc[-1].get("realized_vol_20d"), errors="coerce")
            if pd.notna(val_vol) and np.isfinite(float(val_vol)) and float(val_vol) > 0.0:
                latest_realized_vol = float(val_vol)

        volatility_stress = None
        effective_cqr_vol = latest_realized_vol
        har_params = (
            self._har_gjr
            if self._har_gjr.get("enabled")
            else (conformal_artifact.get("har_gjr") if isinstance(conformal_artifact, dict) else None)
        )
        try:
            from deep_learning.calibration.volatility_stress import predict_latest_volatility_stress

            har_cqr_vol, volatility_stress = predict_latest_volatility_stress(master_df, har_params)
            if har_cqr_vol is not None and har_cqr_vol > 0.0:
                effective_cqr_vol = har_cqr_vol
        except Exception as har_pred_exc:
            logger.debug("Live HAR-GJR stress evaluation skipped (fail-open): %s", har_pred_exc)

        tactical_5d = None
        try:
            from deep_learning.calibration.tactical_5d import predict_latest_tactical_5d

            tactical_params = (
                self._tactical_5d
                if self._tactical_5d.get("enabled")
                else (conformal_artifact.get("tactical_5d") if isinstance(conformal_artifact, dict) else None)
            )
            h_days = min(int(self.cfg.forecast.primary_horizon_days), int(pred_for_format.shape[0]))
            stack_q50_val = float(pred_for_format[:h_days, median_idx].sum()) if h_days > 0 else None
            tactical_5d = predict_latest_tactical_5d(
                master_df,
                tactical_params,
                har_gjr_params=har_params,
                stack_q50=stack_q50_val,
                reference_price=baseline_price,
            )
        except Exception as tac_pred_exc:
            logger.debug("Live tactical_5d evaluation skipped (fail-open): %s", tac_pred_exc)

        format_kwargs: Dict[str, Any] = {
            "quantiles": self.cfg.model.quantiles,
            "baseline_price": baseline_price,
            "reference_price_date": reference_price_date,
            "conformal_adjustment": conformal_adjustment,
            "weekly_cqr_params": conformal_artifact if conformal_artifact.get("cqr_enabled") else None,
            "realized_vol": effective_cqr_vol,
            "is_monotonic_logits": bool(
                self._monotonic_quantile_transform
                or getattr(getattr(model, "loss", None), "__class__", type(None)).__name__
                == "WeeklyASROPFLoss"
            ),
        }
        format_sig_params = inspect.signature(format_prediction).parameters
        if "skew_tilt" in format_sig_params and isinstance(tactical_5d, dict):
            format_kwargs["skew_tilt"] = tactical_5d.get("skew_tilt")
        if "already_ordered" in format_sig_params:
            format_kwargs["already_ordered"] = all_members_ordered
        result = format_prediction(pred_for_format, **format_kwargs)

        # The decoder frame is the authority for horizon/date alignment. Do
        # not let the API or frontend recreate forecast dates from "today".
        future_dates = [self._date_label(value) for value in future.index]
        decoder_is_after_baseline = bool(
            future_dates
            and reference_price_date
            and future_dates[0]
            and future_dates[0] > reference_price_date
        )
        if decoder_is_after_baseline:
            for index, forecast in enumerate(result.get("daily_forecasts", [])):
                if index < len(future_dates) and future_dates[index]:
                    forecast["forecast_date"] = future_dates[index]

        result["model_info"] = {
            "type": "TFT-ASRO",
            "checkpoint": self._checkpoint_path,
            "encoder_length": encoder_length,
            "prediction_length": prediction_length,
            "n_features_unknown": len(tv_unknown),
            "n_features_known": len(tv_known),
            "feature_contract_source": "checkpoint_dataset_parameters",
            "forecast_contract_version": FORECAST_CONTRACT_VERSION,
            "target_return_type": TARGET_RETURN_TYPE,
            "return_space": RETURN_SPACE,
            "direction_sign_multiplier": self._direction_sign_multiplier,
            "daily_sign_multiplier": self._daily_sign_multiplier,
            "weekly_sign_threshold": self._weekly_sign_threshold,
            "weekly_magnitude_scale": self._weekly_magnitude_scale,
            "weekly_median_cap": self._weekly_median_cap,
            "weekly_direction_model_enabled": bool(self._weekly_direction_model),
            "weekly_interval_scale": self._weekly_interval_scale,
            "weekly_interval_conditioning_enabled": bool(self._weekly_interval_conditioning),
            "weekly_interval_conditioning_feature": self._weekly_interval_conditioning.get(
                "feature"
            ),
            "ensemble_size": len(ensemble_models),
            "hybrid_blend_enabled": bool(self._hybrid_blend.get("enabled", False)),
            "hybrid_w_theta": float(self._hybrid_blend.get("w_theta", 0.0) or 0.0),
            "foundation_prior_enabled": bool(self._foundation_prior.get("enabled", False)),
            "foundation_prior_applied": bool(foundation_applied),
            "foundation_prior_model_id": self._foundation_prior.get("model_id"),
            "foundation_prior_weight": float(self._foundation_prior.get("weight", 0.0) or 0.0),
            "har_gjr_enabled": bool(volatility_stress and volatility_stress.get("enabled")),
            "tactical_5d_enabled": bool(tactical_5d and tactical_5d.get("enabled")),
        }
        if volatility_stress is not None:
            result["volatility_stress"] = volatility_stress
        if tactical_5d is not None:
            result["tactical_5d"] = tactical_5d
        model_diagnostics: dict[str, Any] = {
            "tft_raw_return": round(tft_raw_weekly_ret, 6) if tft_raw_weekly_ret is not None else None,
            "ridge_return": round(ridge_weekly_ret, 6) if ridge_weekly_ret is not None else None,
            "ridge_prior_type": (
                str(self._hybrid_blend.get("prior_type") or "none")
                if self._hybrid_blend.get("enabled")
                else "none"
            ),
            "hybrid_applied": bool(hybrid_applied),
            "chronos_return": round(chronos_weekly_ret, 6) if chronos_weekly_ret is not None else None,
            "chronos_applied": bool(foundation_applied),
            "weights": {
                "tft": round(float(self._hybrid_blend.get("w_tft", 1.0) or 1.0), 4),
                "ridge": (
                    round(
                        float(self._hybrid_blend.get("w_prior", self._hybrid_blend.get("w_theta", 0.0)) or 0.0),
                        4,
                    )
                    if hybrid_applied
                    else 0.0
                ),
                "chronos": (
                    round(float(self._foundation_prior.get("weight", 0.0) or 0.0), 4)
                    if foundation_applied
                    else 0.0
                ),
            },
            "vol_regime_gate": vol_regime_gate_info,
        }
        result["model_diagnostics"] = model_diagnostics

        # Surface freshness + instrument identity so the UI can label the
        # baseline unambiguously ("Futures HG=F, close of 2026-04-16").
        result["instrument"] = self._describe_instrument(symbol)
        result["baseline_staleness_days"] = staleness_days
        result["is_stale"] = is_stale
        result["lazy_ingest_triggered"] = False
        result["is_forecast_healthy"] = True

        result["generated_at"] = datetime.now(timezone.utc).isoformat()
        result["symbol"] = symbol

        if include_explain:
            result["explain"] = self._latest_window_explain(
                session,
                model,
                dl,
                history,
                symbol,
                reference_price_date,
            )

        return result

    def _latest_window_explain(
        self,
        session,
        model,
        dataloader,
        history: pd.DataFrame,
        symbol: str,
        reference_price_date: Optional[str],
    ) -> Optional[Dict[str, Any]]:
        """Best-effort VSN/attention explanation for the latest encoder window.

        Aggregates raw VSN weights and encoder attention across active ensemble
        members when available. Returns ``None`` whenever extraction or payload
        building fails; an optional explanation must never fail the prediction path.
        """
        try:
            from app.tft_explain import aggregate_interpretations, try_build_explain_payload
            from deep_learning.models.tft_copper import interpret_batch

            # `_run_interpretation` (tft_copper) enforces eval mode for the
            # forward pass and restores the original mode afterwards.
            batch = next(iter(dataloader))
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            active_models = list(getattr(self, "_ensemble_models", None) or [model])
            interpretations: list[dict] = []
            for member_model in active_models:
                try:
                    interpretations.append(interpret_batch(member_model, x))
                except Exception as member_exc:
                    logger.warning("Skipping ensemble member explain extraction: %s", member_exc)
            if not interpretations:
                raise RuntimeError("No ensemble members produced a valid TFT interpretation")
            combined = aggregate_interpretations(interpretations)
            return try_build_explain_payload(
                interpretation=combined,
                window_dates=[self._date_label(value) for value in history.index],
                feature_frame=history,
                reference_price_date=reference_price_date,
                symbol=symbol,
                checkpoint=str(self._checkpoint_path),
                trained_at=(self.get_model_metadata(session) or {}).get("trained_at"),
                generated_at=datetime.now(timezone.utc),
                ensemble_size=len(interpretations) if len(interpretations) > 1 else None,
            )
        except Exception as exc:
            logger.warning(
                "TFT explain extraction failed; skipping explanation: %s", exc
            )
            return None

    @staticmethod
    def _degraded_retrain_required(message: str) -> Dict[str, Any]:
        return {
            "symbol": TARGET_SYMBOL,
            "model_type": "TFT-ASRO",
            "model_state": "retrain_required",
            "quality_state": "degraded",
            "is_forecast_healthy": False,
            "primary_horizon": None,
            "primary_forecast_return": None,
            "primary_forecast_q10": None,
            "primary_forecast_q90": None,
            "t1_impulse": None,
            "t1_return": None,
            "weekly_forecast": None,
            "prediction": None,
            "reference_price_date": None,
            "message": message,
            "return_space": RETURN_SPACE,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    def _load_conformal_artifact(self) -> dict[str, Any]:
        try:
            path = Path(self._checkpoint_path).parent / "conformal_calibration.json"
            if not path.exists():
                return {}
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.debug("Conformal calibration artifact unavailable: %s", exc)
            return {}

    def _conformal_adjustment_for_latest_regime(self, master_df: pd.DataFrame) -> float:
        try:
            from deep_learning.calibration.conformal import bucketize_regime, select_bucket_adjustment

            calibration = self._load_conformal_artifact()
            if not calibration or master_df.empty:
                return 0.0
            bucket = bucketize_regime(master_df.iloc[-1])
            return select_bucket_adjustment(calibration, bucket)
        except Exception as exc:
            logger.debug("Conformal adjustment unavailable: %s", exc)
            return 0.0

    # ------------------------------------------------------------------
    # Freshness helpers
    # ------------------------------------------------------------------

    # How stale (in calendar days) the latest PriceBar can be before we
    # attempt a lazy backfill. Futures markets close Fri→Sun globally, so
    # 3 days covers a standard weekend without spamming yfinance.
    FRESHNESS_THRESHOLD_DAYS = 3

    @staticmethod
    def _describe_instrument(symbol: str) -> Dict[str, str]:
        """Return a structured label for the traded instrument."""
        mapping = {
            TARGET_SYMBOL: {
                "symbol": TARGET_SYMBOL,
                "kind": "futures",
                "name": TARGET_DISPLAY_NAME,
                "note": (
                    "Continuous front-month contract (CME Group). Prices "
                    "are used consistently across training, inference and UI."
                ),
            },
        }
        return mapping.get(
            symbol,
            {"symbol": symbol, "kind": "unknown", "name": symbol, "note": ""},
        )

    @staticmethod
    def _date_label(value: Any) -> Optional[str]:
        """Format a date-like value as YYYY-MM-DD for API/log fields."""
        if value is None:
            return None
        try:
            return value.date().isoformat()
        except AttributeError:
            return str(value)[:10]
        except Exception:
            return None

    @staticmethod
    def _latest_weekday_price_bar(session, symbol: str):
        """Return latest finite positive weekday PriceBar (filtering weekend ghost bars)."""
        from app.models import PriceBar
        from app.price_utils import finite_positive_price, latest_finite_price_bar

        latest_bar = latest_finite_price_bar(session, symbol)
        if latest_bar is not None and latest_bar.date is not None:
            try:
                if latest_bar.date.weekday() < 5 and finite_positive_price(latest_bar.close) is not None:
                    return latest_bar
            except Exception:
                pass

        rows = (
            session.query(PriceBar)
            .filter(PriceBar.symbol == symbol)
            .order_by(PriceBar.date.desc())
            .limit(30)
            .all()
        )
        for bar in rows:
            if bar.date is None:
                continue
            try:
                if bar.date.weekday() < 5 and finite_positive_price(bar.close) is not None:
                    return bar
            except Exception:
                continue
        return None

    def _latest_price_baseline(
        self,
        session,
        symbol: str,
        *,
        fallback_price: float,
        fallback_date: Optional[str],
    ) -> tuple[float, Optional[str]]:
        """
        Return the latest close and date from PriceBar.

        The feature frame may drop or dummy-fill the final target depending on
        training vs inference mode. Baseline reporting must therefore come from
        the canonical price table, not from the post-target-filter frame.
        """
        baseline_price = fallback_price
        reference_price_date = fallback_date

        try:
            from app.price_utils import finite_positive_price

            latest_bar = self._latest_weekday_price_bar(session, symbol)
            if latest_bar is not None and finite_positive_price(latest_bar.close) is not None:
                baseline_price = finite_positive_price(latest_bar.close)
                reference_price_date = self._date_label(latest_bar.date)
        except Exception as exc:
            logger.warning(
                "Latest PriceBar baseline lookup failed for %s; using feature fallback: %s",
                symbol,
                exc,
            )

        return baseline_price, reference_price_date

    def _check_price_freshness(self, session, symbol: str) -> tuple[int, bool]:
        """
        Compute staleness in calendar days for the target symbol.

        Returns:
            (staleness_days, is_stale)
        """
        try:
            latest = self._latest_weekday_price_bar(session, symbol)
        except Exception as exc:
            logger.warning("Freshness check skipped: %s", exc)
            return (0, False)

        if latest is None or latest.date is None:
            logger.warning("No PriceBar rows for %s", symbol)
            return (999, True)

        last_date = latest.date
        if last_date.tzinfo is None:
            last_date = last_date.replace(tzinfo=timezone.utc)
        staleness = (datetime.now(timezone.utc) - last_date).days
        staleness = max(int(staleness), 0)

        is_stale = staleness >= self.FRESHNESS_THRESHOLD_DAYS
        if is_stale:
            logger.warning(
                "PriceBar for %s is %sd stale (last=%s)",
                symbol, staleness, last_date,
            )
        return (staleness, is_stale)

    def get_model_metadata(self, session) -> Optional[Dict]:
        """Load persisted TFT model metadata from DB."""
        from app.models import TFTModelMetadata

        meta = (
            session.query(TFTModelMetadata)
            .filter(
                TFTModelMetadata.symbol == self.cfg.feature_store.target_symbol,
                TFTModelMetadata.quality_gate_passed.is_(True),
            )
            .order_by(TFTModelMetadata.trained_at.desc())
            .first()
        )
        if meta is None:
            return None

        return {
            "symbol": meta.symbol,
            "trained_at": meta.trained_at.isoformat() if meta.trained_at else None,
            "checkpoint_path": meta.checkpoint_path,
            "config": json.loads(meta.config_json) if meta.config_json else {},
            "metrics": json.loads(meta.metrics_json) if meta.metrics_json else {},
        }


# ---------------------------------------------------------------------------
# Ensemble: XGBoost + TFT directional voting
# ---------------------------------------------------------------------------

def ensemble_directional_vote(
    xgb_return: float,
    tft_return: float,
    xgb_bias_correction: float = 0.0,
) -> Dict[str, Any]:
    """
    Combine XGBoost and TFT directional signals into a consensus.

    Rules:
        - Both agree on direction → strong signal, full size
        - Disagree → low confidence, reduced position or wait
        - One near-zero (< 0.2% threshold) → defer to the other

    NOTE: XGBoost is known to have extreme negative bias (rarely predicts
    negative returns, and when it does they're too small).  The
    xgb_bias_correction parameter is subtracted from xgb_return to
    compensate (set via historical calibration).

    Args:
        xgb_return:          XGBoost's predicted next-day return.
        tft_return:          TFT-ASRO's predicted next-day median return.
        xgb_bias_correction: Subtracted from xgb_return to debias.

    Returns:
        Dict with consensus direction, confidence, and component signals.
    """
    NEUTRAL_THRESHOLD = 0.002

    xgb_adj = xgb_return - xgb_bias_correction
    xgb_dir = 1 if xgb_adj > NEUTRAL_THRESHOLD else (-1 if xgb_adj < -NEUTRAL_THRESHOLD else 0)
    tft_dir = 1 if tft_return > NEUTRAL_THRESHOLD else (-1 if tft_return < -NEUTRAL_THRESHOLD else 0)

    if xgb_dir == tft_dir and xgb_dir != 0:
        consensus = "BULLISH" if xgb_dir > 0 else "BEARISH"
        confidence = "HIGH"
        position_scale = 1.0
    elif xgb_dir == 0 and tft_dir != 0:
        consensus = "BULLISH" if tft_dir > 0 else "BEARISH"
        confidence = "MEDIUM"
        position_scale = 0.6
    elif tft_dir == 0 and xgb_dir != 0:
        consensus = "BULLISH" if xgb_dir > 0 else "BEARISH"
        confidence = "MEDIUM"
        position_scale = 0.5
    elif xgb_dir != tft_dir:
        consensus = "NEUTRAL"
        confidence = "LOW"
        position_scale = 0.0
    else:
        consensus = "NEUTRAL"
        confidence = "LOW"
        position_scale = 0.0

    blended_return = 0.4 * xgb_adj + 0.6 * tft_return

    return {
        "consensus_direction": consensus,
        "confidence": confidence,
        "position_scale": position_scale,
        "blended_return": blended_return,
        "xgb_return_raw": xgb_return,
        "xgb_return_adjusted": xgb_adj,
        "tft_return": tft_return,
        "xgb_direction": xgb_dir,
        "tft_direction": tft_dir,
    }


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------

_predictor: Optional[TFTPredictor] = None


def get_tft_predictor(cfg: Optional[TFTASROConfig] = None) -> TFTPredictor:
    """Singleton-style access to the TFT predictor."""
    global _predictor
    if _predictor is None:
        _predictor = TFTPredictor(cfg=cfg)
    return _predictor


def reset_cached_predictor() -> None:
    """Clear the cached predictor singleton so refreshed HF Hub checkpoints reload."""
    global _predictor
    _predictor = None


def _resolve_weekly_signal_bands(
    cfg_forecast: Any,
    metadata: Optional[dict[str, Any]],
) -> tuple[float, float]:
    """Scale 5D neutral/strong signal thresholds by promoted model magnitude ratio.

    Attenuated high-DA models (e.g. Chronos-2 + TFT blends with OOS DA >= 53%
    and magnitude_ratio < 0.50) produce realistic small medians whose genuine
    directional signal would otherwise be silenced by a fixed +/-0.30% gate.
    """
    import math

    base_neutral = float(getattr(cfg_forecast, "weekly_direction_threshold", 0.003))
    base_strong = float(getattr(cfg_forecast, "weekly_strong_direction_threshold", 0.0085))
    min_neutral = float(getattr(cfg_forecast, "weekly_min_adaptive_threshold", 0.0012))
    min_strong = float(getattr(cfg_forecast, "weekly_strong_min_adaptive_threshold", 0.0040))
    min_oos_da = float(getattr(cfg_forecast, "weekly_adaptive_min_oos_da", 0.53))

    if not isinstance(metadata, dict):
        return base_neutral, base_strong
    metrics = metadata.get("metrics") or metadata.get("test_metrics") or {}
    if not isinstance(metrics, dict):
        return base_neutral, base_strong

    raw_mag = metrics.get("weekly_magnitude_ratio")
    raw_da = metrics.get("weekly_directional_accuracy")
    try:
        mag_ratio = float(raw_mag) if raw_mag is not None else None
    except (TypeError, ValueError):
        mag_ratio = None
    try:
        oos_da = float(raw_da) if raw_da is not None else None
    except (TypeError, ValueError):
        oos_da = None

    if (
        mag_ratio is None
        or not math.isfinite(mag_ratio)
        or mag_ratio <= 0.0
        or mag_ratio >= 0.50
    ):
        return base_neutral, base_strong
    if oos_da is not None and math.isfinite(oos_da) and oos_da < min_oos_da:
        return base_neutral, base_strong

    scale = max(0.40, min(1.0, mag_ratio / 0.50))
    neutral_band = max(min_neutral, round(base_neutral * scale, 5))
    strong_band = max(min_strong, round(base_strong * scale, 5))
    return neutral_band, strong_band


def _compute_cone_skew(
    q10: Optional[float],
    q90: Optional[float],
) -> tuple[Optional[float], Optional[str]]:
    """Compute calibrated 80% tail asymmetry ratio ``max(q90, 0) / max(-q10, 0)``."""
    import math

    try:
        f_q10 = float(q10) if q10 is not None else None
        f_q90 = float(q90) if q90 is not None else None
    except (TypeError, ValueError):
        return None, None
    if f_q10 is None or f_q90 is None or not (math.isfinite(f_q10) and math.isfinite(f_q90)):
        return None, None

    up_tail = max(f_q90, 0.0)
    down_tail = max(-f_q10, 0.0)
    if up_tail <= 1e-4 or down_tail <= 1e-4:
        return None, None

    ratio = round(up_tail / down_tail, 2)
    if ratio >= 1.15:
        label = "UPSIDE_SKEW"
    elif ratio <= 0.87:
        label = "DOWNSIDE_SKEW"
    else:
        label = "BALANCED"
    return ratio, label


def _compute_directional_corridor(
    weekly_ret: Any,
    weekly_q10: Any,
    weekly_q25: Any,
    weekly_q75: Any,
    weekly_q90: Any,
    reference_price: Any,
    tactical_5d: Optional[dict],
) -> Optional[dict]:
    """Compute LT-style directional 5D quantile slice gated by Tactical 5D v8 stance."""
    import math

    def _fin(val: Any) -> Optional[float]:
        if isinstance(val, bool) or val is None:
            return None
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    med = _fin(weekly_ret)
    if med is None:
        return None
    q10 = _fin(weekly_q10)
    q90 = _fin(weekly_q90)
    q25 = _fin(weekly_q25)
    q75 = _fin(weekly_q75)

    # Fallback cleanly to Gaussian quartile ratio inside valid [q10, med, q90] bounds.
    if q25 is None or q75 is None or not (q25 <= med <= q75):
        if q10 is not None and q90 is not None and q10 <= med <= q90:
            q25 = med - 0.526 * (med - q10)
            q75 = med + 0.526 * (q90 - med)
        else:
            return None

    ref = _fin(reference_price)
    has_ref = ref is not None and ref > 0.0

    def _px(ret: Optional[float]) -> Optional[float]:
        if ret is None or not has_ref:
            return None
        return round(ref * (1.0 + ret), 4)

    tac = tactical_5d if isinstance(tactical_5d, dict) else {}
    stance = str(tac.get("stance") or "").upper()
    signal_active = bool(tac.get("signal_active"))

    if signal_active and stance == "BULLISH":
        mode = "bull_target"
        z_lo = 0.5 * (med + q75)
        z_hi = q75
        inv = q25
    elif signal_active and stance == "BEARISH":
        mode = "bear_target"
        z_lo = q25
        z_hi = 0.5 * (med + q25)
        inv = q75
    else:
        mode = "hold_zone"
        z_lo = q25
        z_hi = q75
        inv = None

    return {
        "mode": mode,
        "zone_low_return": round(z_lo, 6),
        "zone_high_return": round(z_hi, 6),
        "zone_low_price": _px(z_lo),
        "zone_high_price": _px(z_hi),
        "invalidation_return": round(inv, 6) if inv is not None else None,
        "invalidation_price": _px(inv),
        "hold_low_return": round(q25, 6),
        "hold_high_return": round(q75, 6),
        "hold_low_price": _px(q25),
        "hold_high_price": _px(q75),
    }


def generate_tft_analysis(
    session,
    symbol: str = TARGET_SYMBOL,
    include_explain: bool = False,
) -> Dict[str, Any]:
    """
    High-level API for generating a TFT-ASRO analysis report.

    Designed to mirror the interface of the existing
    ``app.inference.generate_analysis_report``. When ``include_explain`` is
    true the report carries an optional top-level ``explain`` payload (moved
    out of the nested ``prediction`` block) for per-forecast XAI persistence;
    it is absent whenever the explanation could not be built.
    """
    predictor = get_tft_predictor()

    prediction = predictor.predict(session, symbol, include_explain=include_explain)
    if prediction.get("model_state") == "retrain_required":
        prediction["symbol"] = symbol
        return prediction
    if "error" in prediction:
        return prediction

    metadata = predictor.get_model_metadata(session)

    weekly_ret = prediction.get("weekly_return", 0.0)
    t1_ret = prediction.get("predicted_return_median", 0.0)
    neutral_band, strong_band = _resolve_weekly_signal_bands(predictor.cfg.forecast, metadata)

    if weekly_ret > neutral_band:
        direction = "BULLISH"
    elif weekly_ret < -neutral_band:
        direction = "BEARISH"
    else:
        direction = "NEUTRAL"

    if t1_ret > predictor.cfg.forecast.t1_direction_threshold:
        t1_impulse = "BULLISH"
    elif t1_ret < -predictor.cfg.forecast.t1_direction_threshold:
        t1_impulse = "BEARISH"
    else:
        t1_impulse = "NEUTRAL"

    vol = prediction.get("volatility_estimate", 0)
    if vol > 0.02:
        risk_level = "HIGH"
    elif vol > 0.01:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    import math
    def _sanitize_floats(obj: Any) -> Any:
        if isinstance(obj, float):
            if math.isnan(obj) or math.isinf(obj):
                return None
            return obj
        elif isinstance(obj, dict):
            return {k: _sanitize_floats(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return type(obj)(_sanitize_floats(v) for v in obj)
        return obj

    is_forecast_healthy = bool(prediction.get("is_forecast_healthy", True))
    is_stale = bool(prediction.get("is_stale", False))

    weekly_q10 = prediction.get("weekly_return_q10_calibrated")
    weekly_q25 = prediction.get("weekly_return_q25_calibrated")
    weekly_q75 = prediction.get("weekly_return_q75_calibrated")
    weekly_q90 = prediction.get("weekly_return_q90_calibrated")
    cone_skew_ratio, cone_skew_label = _compute_cone_skew(weekly_q10, weekly_q90)
    width_5d = (
        float(weekly_q90) - float(weekly_q10)
        if weekly_q10 is not None and weekly_q90 is not None
        else None
    )
    snr_5d = (
        abs(float(weekly_ret or 0.0)) / max(float(width_5d) * 0.5, 1e-6)
        if width_5d is not None and width_5d > 0.0
        else 0.0
    )
    if not is_forecast_healthy:
        weekly_regime = "degraded"
    elif direction == "BULLISH" and snr_5d >= 0.35:
        weekly_regime = "trending_bull"
    elif direction == "BEARISH" and snr_5d >= 0.35:
        weekly_regime = "trending_bear"
    elif risk_level == "HIGH":
        weekly_regime = "high_vol_range"
    elif direction == "BULLISH":
        weekly_regime = "mild_bull"
    elif direction == "BEARISH":
        weekly_regime = "mild_bear"
    else:
        weekly_regime = "neutral_range"

    volatility_stress = prediction.get("volatility_stress")
    tactical_5d = prediction.get("tactical_5d")
    model_diagnostics = prediction.get("model_diagnostics")
    directional_corridor = _compute_directional_corridor(
        weekly_ret=weekly_ret,
        weekly_q10=weekly_q10,
        weekly_q25=weekly_q25,
        weekly_q75=weekly_q75,
        weekly_q90=weekly_q90,
        reference_price=prediction.get("reference_price"),
        tactical_5d=tactical_5d,
    )
    neutral_band_pct = round(neutral_band * 100.0, 2)
    has_directional_edge = direction != "NEUTRAL"
    abs_weekly_ret = abs(float(weekly_ret or 0.0))
    if direction == "BULLISH":
        signal_state = (
            "STRONG_BULLISH"
            if (abs_weekly_ret >= strong_band or snr_5d >= 0.25)
            else "SLIGHT_BULLISH"
        )
    elif direction == "BEARISH":
        signal_state = (
            "STRONG_BEARISH"
            if (abs_weekly_ret >= strong_band or snr_5d >= 0.25)
            else "SLIGHT_BEARISH"
        )
    else:
        signal_state = "NO_EDGE"
    raw_result = {
        "symbol": symbol,
        "model_type": "TFT-ASRO",
        "model_state": "ok" if is_forecast_healthy else "retrain_required",
        "quality_state": "ok" if is_forecast_healthy else "degraded",
        "is_forecast_healthy": is_forecast_healthy,
        "is_stale": is_stale,
        "baseline_staleness_days": prediction.get("baseline_staleness_days", 0),
        "direction": direction,
        "weekly_trend": direction,
        "signal_state": signal_state,
        "has_directional_edge": has_directional_edge,
        "neutral_band_pct": neutral_band_pct,
        "cone_skew_ratio": cone_skew_ratio,
        "cone_skew_label": cone_skew_label,
        "primary_horizon": "5D",
        "primary_forecast_return": weekly_ret,
        "primary_forecast_q10": weekly_q10,
        "primary_forecast_q90": weekly_q90,
        "t1_impulse": t1_impulse,
        "t1_return": t1_ret,
        "weekly_forecast": {
            "horizon": "5D",
            "expected_return": weekly_ret,
            "q10_return": weekly_q10,
            "q25_return": weekly_q25,
            "q75_return": weekly_q75,
            "q90_return": weekly_q90,
            "calibrated": bool(prediction.get("weekly_interval_calibrated", False)),
            "calibration_adjustment": prediction.get("weekly_interval_calibration_adjustment"),
            "direction": direction,
            "signal_state": signal_state,
            "has_directional_edge": has_directional_edge,
            "neutral_band_pct": neutral_band_pct,
            "cone_skew_ratio": cone_skew_ratio,
            "cone_skew_label": cone_skew_label,
            "t1_impulse": t1_impulse,
            "t1_return": t1_ret,
            "regime": weekly_regime,
            "volatility_stress": volatility_stress,
            "tactical_5d": tactical_5d,
            "model_diagnostics": model_diagnostics,
            "directional_corridor": directional_corridor,
        },
        "volatility_stress": volatility_stress,
        "tactical_5d": tactical_5d,
        "model_diagnostics": model_diagnostics,
        "risk_level": risk_level,
        "prediction": prediction,
        "model_metadata": metadata,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    explain = prediction.pop("explain", None)
    if explain is not None:
        raw_result["explain"] = explain

    return _sanitize_floats(raw_result)
