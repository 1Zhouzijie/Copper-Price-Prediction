"""Sample builders for the CNN + three-GAE model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import GraphSpec, default_graph_specs
from .features import (
    DEFAULT_EOI_PUBLICATION_LAG,
    build_cnn_matrix_from_features,
    build_graph_inputs_from_precomputed,
    build_target,
    build_width_state_features_from_precomputed,
    copper_cnn_features,
    node_feature_frame,
    node_return_series,
)


@dataclass(frozen=True)
class CopperModelInputs:
    """Model inputs at prediction date t."""

    date: pd.Timestamp
    cnn_x: np.ndarray
    width_state_x: np.ndarray
    market_x: np.ndarray | None = None
    market_adj: np.ndarray | None = None
    demand_x: np.ndarray | None = None
    demand_adj: np.ndarray | None = None
    supply_x: np.ndarray | None = None
    supply_adj: np.ndarray | None = None


@dataclass(frozen=True)
class CopperSample:
    """One supervised model sample at prediction date t."""

    date: pd.Timestamp
    cnn_x: np.ndarray
    width_state_x: np.ndarray
    market_x: np.ndarray | None
    market_adj: np.ndarray | None
    demand_x: np.ndarray | None
    demand_adj: np.ndarray | None
    supply_x: np.ndarray | None
    supply_adj: np.ndarray | None
    target: np.ndarray


class CopperGraphSampleBuilder:
    """Build one sample following the documented data construction scheme."""

    def __init__(
        self,
        copper_frame: pd.DataFrame,
        asset_frames: Mapping[str, pd.DataFrame],
        graph_specs: Mapping[str, GraphSpec] | None = None,
        eoi_publication_lag: int = DEFAULT_EOI_PUBLICATION_LAG,
        eoi_feature_enabled: bool = True,
    ) -> None:
        self.uses_graph_data = True
        self.copper_frame = copper_frame.sort_index()
        self.asset_frames = asset_frames
        self.graph_specs = graph_specs or default_graph_specs()
        self.eoi_publication_lag = eoi_publication_lag
        self.eoi_feature_enabled = eoi_feature_enabled
        self.cnn_feature_frame = copper_cnn_features(
            self.copper_frame,
            eoi_publication_lag=eoi_publication_lag,
            eoi_feature_enabled=eoi_feature_enabled,
        )
        self.node_feature_frames: dict[str, pd.DataFrame] = {}
        self.node_return_series: dict[str, pd.Series] = {}
        self.graph_return_frames: dict[str, pd.DataFrame] = {}
        self._input_cache: dict[pd.Timestamp, CopperModelInputs] = {}
        self._sample_cache: dict[pd.Timestamp, CopperSample] = {}

        seen: set[str] = set()
        for graph_spec in self.graph_specs.values():
            for node in graph_spec.nodes:
                if node.name in seen:
                    continue
                if node.name not in self.asset_frames:
                    raise KeyError(f"missing data for node {node.name!r}")
                frame = self.asset_frames[node.name].sort_index()
                self.node_feature_frames[node.name] = node_feature_frame(frame, node)
                self.node_return_series[node.name] = node_return_series(frame, node)
                seen.add(node.name)

        for graph_name, graph_spec in self.graph_specs.items():
            self.graph_return_frames[graph_name] = pd.DataFrame(
                {
                    node.name: self.node_return_series[node.name]
                    for node in graph_spec.nodes
                }
            ).sort_index()

    def build_inputs(self, date: pd.Timestamp) -> CopperModelInputs:
        date = pd.Timestamp(date)
        cached = self._input_cache.get(date)
        if cached is not None:
            return cached

        market_adj, market_x = build_graph_inputs_from_precomputed(
            self.node_feature_frames,
            self.graph_return_frames["market"],
            self.graph_specs["market"],
            date,
        )
        demand_adj, demand_x = build_graph_inputs_from_precomputed(
            self.node_feature_frames,
            self.graph_return_frames["demand"],
            self.graph_specs["demand"],
            date,
        )
        supply_adj, supply_x = build_graph_inputs_from_precomputed(
            self.node_feature_frames,
            self.graph_return_frames["supply"],
            self.graph_specs["supply"],
            date,
        )
        inputs = CopperModelInputs(
            date=date,
            cnn_x=build_cnn_matrix_from_features(self.cnn_feature_frame, date),
            width_state_x=build_width_state_features_from_precomputed(
                self.cnn_feature_frame,
                date,
            ),
            market_x=market_x,
            market_adj=market_adj,
            demand_x=demand_x,
            demand_adj=demand_adj,
            supply_x=supply_x,
            supply_adj=supply_adj,
        )
        self._input_cache[date] = inputs
        return inputs

    def build(self, date: pd.Timestamp) -> CopperSample:
        date = pd.Timestamp(date)
        cached = self._sample_cache.get(date)
        if cached is not None:
            return cached

        inputs = self.build_inputs(date)
        sample = CopperSample(
            date=inputs.date,
            cnn_x=inputs.cnn_x,
            width_state_x=inputs.width_state_x,
            market_x=inputs.market_x,
            market_adj=inputs.market_adj,
            demand_x=inputs.demand_x,
            demand_adj=inputs.demand_adj,
            supply_x=inputs.supply_x,
            supply_adj=inputs.supply_adj,
            target=build_target(self.copper_frame, inputs.date),
        )
        self._sample_cache[date] = sample
        return sample


class CopperCNNSampleBuilder:
    """Build copper-only samples without loading or fabricating graph inputs."""

    def __init__(
        self,
        copper_frame: pd.DataFrame,
        eoi_publication_lag: int = DEFAULT_EOI_PUBLICATION_LAG,
        eoi_feature_enabled: bool = True,
    ) -> None:
        self.uses_graph_data = False
        self.copper_frame = copper_frame.sort_index()
        self.eoi_publication_lag = eoi_publication_lag
        self.eoi_feature_enabled = eoi_feature_enabled
        self.cnn_feature_frame = copper_cnn_features(
            self.copper_frame,
            eoi_publication_lag=eoi_publication_lag,
            eoi_feature_enabled=eoi_feature_enabled,
        )
        self._input_cache: dict[pd.Timestamp, CopperModelInputs] = {}
        self._sample_cache: dict[pd.Timestamp, CopperSample] = {}

    def build_inputs(self, date: pd.Timestamp) -> CopperModelInputs:
        date = pd.Timestamp(date)
        cached = self._input_cache.get(date)
        if cached is not None:
            return cached

        inputs = CopperModelInputs(
            date=date,
            cnn_x=build_cnn_matrix_from_features(self.cnn_feature_frame, date),
            width_state_x=build_width_state_features_from_precomputed(
                self.cnn_feature_frame,
                date,
            ),
        )
        self._input_cache[date] = inputs
        return inputs

    def build(self, date: pd.Timestamp) -> CopperSample:
        date = pd.Timestamp(date)
        cached = self._sample_cache.get(date)
        if cached is not None:
            return cached

        inputs = self.build_inputs(date)
        sample = CopperSample(
            date=inputs.date,
            cnn_x=inputs.cnn_x,
            width_state_x=inputs.width_state_x,
            market_x=None,
            market_adj=None,
            demand_x=None,
            demand_adj=None,
            supply_x=None,
            supply_adj=None,
            target=build_target(self.copper_frame, inputs.date),
        )
        self._sample_cache[date] = sample
        return sample


@dataclass(frozen=True)
class CopperInputNormalizer:
    """Training-only feature statistics used to normalize model inputs."""

    mode: str
    epsilon: float
    statistics: Mapping[str, tuple[np.ndarray, np.ndarray]]

    def normalize(self, name: str, values: np.ndarray) -> np.ndarray:
        """Normalize one input array while preserving its original shape."""

        if name not in self.statistics:
            return values
        mean, scale = self.statistics[name]
        if name == "cnn_x":
            normalized = (values - mean[:, None]) / scale[:, None]
        elif values.ndim == 1:
            normalized = (values - mean) / scale
        else:
            normalized = (values - mean[None, :]) / scale[None, :]
        return np.asarray(normalized, dtype=np.float32)

    def transform_inputs(self, inputs: CopperModelInputs) -> CopperModelInputs:
        """Return normalized feature arrays with adjacency matrices unchanged."""

        return CopperModelInputs(
            date=inputs.date,
            cnn_x=self.normalize("cnn_x", inputs.cnn_x),
            width_state_x=self.normalize("width_state_x", inputs.width_state_x),
            market_x=(
                None
                if inputs.market_x is None
                else self.normalize("market_x", inputs.market_x)
            ),
            market_adj=inputs.market_adj,
            demand_x=(
                None
                if inputs.demand_x is None
                else self.normalize("demand_x", inputs.demand_x)
            ),
            demand_adj=inputs.demand_adj,
            supply_x=(
                None
                if inputs.supply_x is None
                else self.normalize("supply_x", inputs.supply_x)
            ),
            supply_adj=inputs.supply_adj,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize statistics for JSON and PyTorch checkpoints."""

        return {
            "mode": self.mode,
            "epsilon": self.epsilon,
            "statistics": {
                name: {
                    "mean": mean.tolist(),
                    "scale": scale.tolist(),
                }
                for name, (mean, scale) in self.statistics.items()
            },
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, object] | None,
    ) -> CopperInputNormalizer | None:
        """Restore saved statistics; old checkpoints return no normalizer."""

        if not data:
            return None
        raw_statistics = data.get("statistics")
        if not isinstance(raw_statistics, Mapping):
            raise ValueError("input normalization statistics are missing")
        statistics: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for name, raw_values in raw_statistics.items():
            if not isinstance(name, str) or not isinstance(raw_values, Mapping):
                raise ValueError("invalid input normalization statistics")
            mean = np.asarray(raw_values.get("mean"), dtype=np.float64)
            scale = np.asarray(raw_values.get("scale"), dtype=np.float64)
            if mean.ndim != 1 or scale.shape != mean.shape:
                raise ValueError(f"invalid normalization shape for {name}")
            if not np.isfinite(mean).all() or not np.isfinite(scale).all():
                raise ValueError(f"non-finite normalization statistics for {name}")
            if np.any(scale <= 0):
                raise ValueError(f"normalization scale must be positive for {name}")
            statistics[name] = (mean, scale)
        return cls(
            mode=str(data.get("mode", "none")),
            epsilon=float(data.get("epsilon", 1e-6)),
            statistics=statistics,
        )


def fit_input_normalizer(
    builder: CopperGraphSampleBuilder | CopperCNNSampleBuilder,
    dates: Sequence[pd.Timestamp],
    mode: str,
    epsilon: float = 1e-6,
) -> CopperInputNormalizer | None:
    """Fit per-channel statistics from training dates only."""

    if mode == "none":
        return None
    if mode not in {"cnn", "all"}:
        raise ValueError("input normalization mode must be 'none', 'cnn', or 'all'")
    if epsilon <= 0:
        raise ValueError("normalization epsilon must be positive")
    if not dates:
        raise ValueError("cannot fit input normalization without training dates")

    inputs = [builder.build_inputs(pd.Timestamp(date)) for date in dates]
    statistics: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    cnn_values = np.stack([sample.cnn_x for sample in inputs], axis=0)
    cnn_mean = np.mean(cnn_values, axis=(0, 2), dtype=np.float64)
    cnn_scale = np.std(cnn_values, axis=(0, 2), dtype=np.float64)
    statistics["cnn_x"] = (cnn_mean, np.maximum(cnn_scale, epsilon))

    width_state_values = np.stack(
        [sample.width_state_x for sample in inputs],
        axis=0,
    )
    width_state_mean = np.mean(width_state_values, axis=0, dtype=np.float64)
    width_state_scale = np.std(width_state_values, axis=0, dtype=np.float64)
    statistics["width_state_x"] = (
        width_state_mean,
        np.maximum(width_state_scale, epsilon),
    )

    if mode == "all":
        for name in ("market_x", "demand_x", "supply_x"):
            if getattr(inputs[0], name) is None:
                continue
            graph_values = np.concatenate(
                [
                    np.asarray(getattr(sample, name), dtype=np.float64)
                    for sample in inputs
                    if getattr(sample, name) is not None
                ],
                axis=0,
            )
            graph_mean = np.mean(graph_values, axis=0, dtype=np.float64)
            graph_scale = np.std(graph_values, axis=0, dtype=np.float64)
            statistics[name] = (
                graph_mean,
                np.maximum(graph_scale, epsilon),
            )

    return CopperInputNormalizer(
        mode=mode,
        epsilon=epsilon,
        statistics=statistics,
    )


def input_normalizer_from_checkpoint(
    checkpoint: Mapping[str, object],
) -> CopperInputNormalizer | None:
    """Load normalization metadata with a run-config fallback."""

    raw_normalization = checkpoint.get("input_normalization")
    if raw_normalization is None:
        run_config = checkpoint.get("run_config")
        if isinstance(run_config, Mapping):
            raw_normalization = run_config.get("input_normalization")
    if raw_normalization is None:
        return None
    if not isinstance(raw_normalization, Mapping):
        raise ValueError("checkpoint input normalization must be a mapping")
    return CopperInputNormalizer.from_dict(raw_normalization)


def eoi_publication_lag_from_checkpoint(
    checkpoint: Mapping[str, object],
    legacy_default: int = 0,
) -> int:
    """Restore EOI timing while preserving behavior of legacy checkpoints."""

    raw_lag: object = legacy_default
    run_config = checkpoint.get("run_config")
    if isinstance(run_config, Mapping):
        arguments = run_config.get("arguments")
        if isinstance(arguments, Mapping):
            raw_lag = arguments.get("eoi_publication_lag", raw_lag)
        feature_timing = run_config.get("feature_timing")
        if isinstance(feature_timing, Mapping):
            raw_lag = feature_timing.get(
                "eoi_publication_lag_trading_days",
                raw_lag,
            )
    lag = int(raw_lag)
    if lag < 0:
        raise ValueError("checkpoint EOI publication lag must be nonnegative")
    return lag


def eoi_feature_enabled_from_checkpoint(
    checkpoint: Mapping[str, object],
    legacy_default: bool = True,
) -> bool:
    """Restore whether the EOI CNN channel was enabled during training."""

    enabled = legacy_default
    run_config = checkpoint.get("run_config")
    if isinstance(run_config, Mapping):
        arguments = run_config.get("arguments")
        if isinstance(arguments, Mapping) and "disable_eoi_feature" in arguments:
            enabled = not bool(arguments["disable_eoi_feature"])
        feature_timing = run_config.get("feature_timing")
        if isinstance(feature_timing, Mapping):
            enabled = bool(feature_timing.get("eoi_feature_enabled", enabled))
    return enabled


class TorchCopperDataset:
    """Minimal torch-compatible dataset.

    The class avoids importing torch until samples are requested, so the feature
    building code can still be inspected in environments without torch.
    """

    def __init__(
        self,
        builder: CopperGraphSampleBuilder | CopperCNNSampleBuilder,
        dates: Sequence[pd.Timestamp],
        input_normalizer: CopperInputNormalizer | None = None,
    ) -> None:
        self.builder = builder
        self.dates = [pd.Timestamp(date) for date in dates]
        self.input_normalizer = input_normalizer

    def __len__(self) -> int:
        return len(self.dates)

    def __getitem__(self, index: int) -> dict[str, object]:
        import torch

        sample = self.builder.build(self.dates[index])
        cnn_x = sample.cnn_x
        width_state_x = sample.width_state_x
        market_x = sample.market_x
        demand_x = sample.demand_x
        supply_x = sample.supply_x
        if self.input_normalizer is not None:
            cnn_x = self.input_normalizer.normalize("cnn_x", cnn_x)
            width_state_x = self.input_normalizer.normalize(
                "width_state_x",
                width_state_x,
            )
            if market_x is not None:
                market_x = self.input_normalizer.normalize("market_x", market_x)
            if demand_x is not None:
                demand_x = self.input_normalizer.normalize("demand_x", demand_x)
            if supply_x is not None:
                supply_x = self.input_normalizer.normalize("supply_x", supply_x)
        item: dict[str, object] = {
            "date": sample.date,
            "cnn_x": torch.from_numpy(cnn_x).float(),
            "width_state_x": torch.from_numpy(width_state_x).float(),
            "target": torch.from_numpy(sample.target).float(),
        }
        graph_values = {
            "market_x": market_x,
            "market_adj": sample.market_adj,
            "demand_x": demand_x,
            "demand_adj": sample.demand_adj,
            "supply_x": supply_x,
            "supply_adj": sample.supply_adj,
        }
        for name, values in graph_values.items():
            if values is not None:
                item[name] = torch.from_numpy(values).float()
        return item


def collate_copper_batch(samples: Sequence[dict[str, object]]) -> dict[str, object]:
    """Collate samples while keeping dates as a Python list."""

    import torch

    dates = [sample["date"] for sample in samples]
    tensor_keys = [key for key in samples[0].keys() if key != "date"]
    batch: dict[str, object] = {"date": dates}
    for key in tensor_keys:
        batch[key] = torch.stack([sample[key] for sample in samples])  # type: ignore[arg-type]
    return batch
