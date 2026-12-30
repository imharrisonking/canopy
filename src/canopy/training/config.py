"""Loading and validation for versioned experiment configurations."""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from canopy.data.instances import (
    DEFAULT_BOUNDARY_WIDTH_PX,
    DEFAULT_CONTACT_GAP_PX,
)
from canopy.data.spacenet_tiles import (
    RawDataSource,
    SpaceNetPreparationError,
    parse_spacenet_aoi,
)
from canopy.models.spec import model_spec_from_config

DEFAULT_PERSISTENT_WORKERS = False
DEFAULT_PREFETCH_FACTOR: int | None = None
DEFAULT_COMPILE = False
DEFAULT_COMPILE_MODE = "default"
DEFAULT_CHANNELS_LAST = False
DEFAULT_WARMUP_EPOCHS = 0
DEFAULT_BCE_DICE_POSITIVE_WEIGHT = 1.0
DEFAULT_DICE_WEIGHT = 0.5
DEFAULT_DICE_SMOOTH = 1.0
DEFAULT_BOUNDARY_WEIGHT = 1.0
DEFAULT_BOUNDARY_POSITIVE_WEIGHT = 1.0
DEFAULT_PHOTOMETRIC_AUGMENT = False
DEFAULT_PHOTOMETRIC_PROB = 0.8
DEFAULT_BRIGHTNESS_JITTER = 0.15
DEFAULT_CONTRAST_JITTER = 0.15
DEFAULT_GAMMA_JITTER = 0.15
DEFAULT_SCALE_AUGMENT = False
DEFAULT_SCALE_PROB = 0.5
DEFAULT_SCALE_MIN = 0.85
DEFAULT_SCALE_MAX = 1.15
VALID_COMPILE_MODES = frozenset({"default", "reduce-overhead", "max-autotune"})


class LossMode(StrEnum):
    """Supported nodata-aware segmentation training objectives."""

    WEIGHTED_BCE_WITH_LOGITS = "weighted_bce_with_logits"
    BCE_DICE = "bce_dice"


class TargetMode(StrEnum):
    """Supported pixel-level target formulations for building segmentation."""

    BINARY = "binary"
    FOREGROUND_BOUNDARY = "foreground_boundary"


@dataclass(frozen=True)
class TargetSpec:
    """Validated segmentation target formulation and boundary raster settings.

    Attributes:
        mode: ``binary`` (1-channel foreground) or ``foreground_boundary``
            (2-channel foreground + polygon-derived boundary/contact target).
        boundary_weight: Relative loss weight on the boundary channel when
            ``mode == TargetMode.FOREGROUND_BOUNDARY``.
        boundary_positive_weight: Positive-class BCE weight on the boundary
            channel.
        boundary_width_px: Polygon perimeter stroke width in pixels.
        contact_gap_px: Maximum gap in pixels between distinct polygons marked
            as a contact zone.
    """

    mode: TargetMode = TargetMode.BINARY
    boundary_weight: float = DEFAULT_BOUNDARY_WEIGHT
    boundary_positive_weight: float = DEFAULT_BOUNDARY_POSITIVE_WEIGHT
    boundary_width_px: int = DEFAULT_BOUNDARY_WIDTH_PX
    contact_gap_px: int = DEFAULT_CONTACT_GAP_PX

    @property
    def out_channels(self) -> int:
        """Return the number of model output channels required for this target."""
        return 2 if self.mode is TargetMode.FOREGROUND_BOUNDARY else 1


class PrecisionMode(StrEnum):
    """Supported numeric precision modes for training forward/loss computation."""

    FP32 = "fp32"
    BF16 = "bf16"
    FP16 = "fp16"


class LRSchedulerMode(StrEnum):
    """Supported per-epoch learning-rate schedules."""

    NONE = "none"
    COSINE = "cosine"


DEFAULT_PRECISION = PrecisionMode.FP32
DEFAULT_LR_SCHEDULER = LRSchedulerMode.NONE


@dataclass(frozen=True)
class WeightedBCELossSpec:
    """Configuration for nodata-masked positive-weighted BCE loss.

    Attributes:
        positive_weight: Positive-class weight applied to building pixels.
    """

    positive_weight: float

    @property
    def mode(self) -> LossMode:
        """Return the canonical loss mode enum value."""
        return LossMode.WEIGHTED_BCE_WITH_LOGITS

    @property
    def display_name(self) -> str:
        """Return a human-readable chart title for this loss."""
        return "Pixel-weighted BCE loss"


@dataclass(frozen=True)
class BCEDiceLossSpec:
    """Configuration for convex nodata-masked BCE + soft Dice loss.

    Computes ``(1 - dice_weight) * bce + dice_weight * soft_dice_loss`` over
    observed pixels only.

    Attributes:
        positive_weight: Positive-class weight applied to the BCE term.
        dice_weight: Weight of the soft Dice term in ``(0, 1]``.
        smooth: Positive Laplace smoothing constant for the soft Dice term.
    """

    positive_weight: float = DEFAULT_BCE_DICE_POSITIVE_WEIGHT
    dice_weight: float = DEFAULT_DICE_WEIGHT
    smooth: float = DEFAULT_DICE_SMOOTH

    @property
    def mode(self) -> LossMode:
        """Return the canonical loss mode enum value."""
        return LossMode.BCE_DICE

    @property
    def display_name(self) -> str:
        """Return a human-readable chart title for this loss."""
        return "BCE + Dice loss"


type LossSpec = WeightedBCELossSpec | BCEDiceLossSpec


@dataclass(frozen=True)
class AugmentationConfig:
    """Train-only geometric, photometric, and mild scale augmentation settings.

    Attributes:
        geometric: Apply joint horizontal/vertical flips and quarter turns.
        photometric: Apply brightness/contrast/gamma jitter on observed pixels.
        photometric_prob: Probability of applying photometric jitter per tile.
        brightness_jitter: Maximum relative multiplicative brightness delta.
        contrast_jitter: Maximum relative contrast scaling delta.
        gamma_jitter: Maximum gamma exponent delta around ``1.0``.
        scale: Apply mild random scale/crop or zero-padded zoom-out.
        scale_prob: Probability of applying random scaling per tile.
        scale_min: Minimum random scale factor (``> 0``).
        scale_max: Maximum random scale factor (``>= scale_min``).
    """

    geometric: bool = False
    photometric: bool = DEFAULT_PHOTOMETRIC_AUGMENT
    photometric_prob: float = DEFAULT_PHOTOMETRIC_PROB
    brightness_jitter: float = DEFAULT_BRIGHTNESS_JITTER
    contrast_jitter: float = DEFAULT_CONTRAST_JITTER
    gamma_jitter: float = DEFAULT_GAMMA_JITTER
    scale: bool = DEFAULT_SCALE_AUGMENT
    scale_prob: float = DEFAULT_SCALE_PROB
    scale_min: float = DEFAULT_SCALE_MIN
    scale_max: float = DEFAULT_SCALE_MAX


class ExperimentSettings(TypedDict):
    """Run name and random seed."""

    name: str
    seed: int


class ModelSettings(TypedDict):
    """Model architecture and optional backbone/normalization settings."""

    architecture: str
    out_channels: NotRequired[int]
    base_channels: NotRequired[int]
    backbone: NotRequired[str]
    pretrained: NotRequired[bool]
    input_normalization: NotRequired[str]


class DatasetSettings(TypedDict):
    """Training data loading, augmentation, and spatial-split requirements."""

    image_scale: float
    batch_size: int
    num_workers: int
    persistent_workers: NotRequired[bool]
    prefetch_factor: NotRequired[int]
    augment: NotRequired[bool]
    photometric_augment: NotRequired[bool]
    photometric_prob: NotRequired[float]
    brightness_jitter: NotRequired[float]
    contrast_jitter: NotRequired[float]
    gamma_jitter: NotRequired[float]
    scale_augment: NotRequired[bool]
    scale_prob: NotRequired[float]
    scale_min: NotRequired[float]
    scale_max: NotRequired[float]
    block_size_m: NotRequired[float]
    aois: NotRequired[list[str]]
    raw_source: NotRequired[str]


class TrainingSettings(TypedDict):
    """Optimization, metrics, and checkpoint settings."""

    epochs: int
    optimizer: str
    loss: str
    learning_rate: float
    weight_decay: NotRequired[float]
    positive_weight: NotRequired[float]
    dice_weight: NotRequired[float]
    threshold: float
    checkpoint_interval: int
    precision: NotRequired[str]
    compile: NotRequired[bool]
    compile_mode: NotRequired[str]
    channels_last: NotRequired[bool]
    lr_scheduler: NotRequired[str]
    warmup_epochs: NotRequired[int]
    target_mode: NotRequired[str]
    boundary_weight: NotRequired[float]
    boundary_positive_weight: NotRequired[float]
    boundary_width_px: NotRequired[int]
    contact_gap_px: NotRequired[int]


class ExperimentConfig(TypedDict):
    """The versioned configuration shared by training and checkpoint evaluation."""

    schema_version: int
    experiment: ExperimentSettings
    model: ModelSettings
    dataset: DatasetSettings
    training: TrainingSettings


def load_experiment_config(path: Path) -> ExperimentConfig:
    """Load and validate a Canopy experiment configuration from TOML.

    Args:
        path: Versioned experiment configuration file.

    Returns:
        Parsed configuration with its model, dataset, and training settings.

    Raises:
        ValueError: If required sections or values are invalid.
        TypeError: If a setting has an unsupported TOML value type.
        OSError: If the configuration file cannot be read.
        tomllib.TOMLDecodeError: If the file is not valid TOML.
    """
    with path.open("rb") as stream:
        raw_config: object = tomllib.load(stream)
    config = _normalize_experiment_config(raw_config)
    validate_experiment_config(config)
    return config


def _normalize_experiment_config(raw_config: object) -> ExperimentConfig:
    """Validate TOML value types and normalize numeric settings."""
    config = _require_mapping(raw_config, "experiment config")
    required = {"experiment", "model", "dataset", "training"}
    missing = required - config.keys()
    if missing:
        raise ValueError(
            f"Experiment config is missing sections: {', '.join(sorted(missing))}"
        )

    experiment = _require_mapping(config["experiment"], "experiment")
    model = _require_mapping(config["model"], "model")
    dataset = _require_mapping(config["dataset"], "dataset")
    training = _require_mapping(config["training"], "training")

    config["schema_version"] = _require_integer(
        config.get("schema_version"), "schema_version"
    )
    experiment["name"] = _require_string(experiment.get("name"), "experiment.name")
    experiment["seed"] = _require_integer(experiment.get("seed"), "experiment.seed")
    model["architecture"] = _require_string(
        model.get("architecture"), "model.architecture"
    )
    if "base_channels" in model:
        model["base_channels"] = _require_integer(
            model["base_channels"], "model.base_channels"
        )
    if "out_channels" in model:
        model["out_channels"] = _require_integer(
            model["out_channels"], "model.out_channels"
        )
    if "backbone" in model:
        model["backbone"] = _require_string(model["backbone"], "model.backbone")
    if "pretrained" in model and not isinstance(model["pretrained"], bool):
        raise TypeError("model.pretrained must be a boolean")
    if "input_normalization" in model:
        model["input_normalization"] = _require_string(
            model["input_normalization"], "model.input_normalization"
        )
    dataset["image_scale"] = _require_float(
        dataset.get("image_scale"), "dataset.image_scale"
    )
    dataset["batch_size"] = _require_integer(
        dataset.get("batch_size"), "dataset.batch_size"
    )
    dataset["num_workers"] = _require_integer(
        dataset.get("num_workers"), "dataset.num_workers"
    )
    if "persistent_workers" in dataset and not isinstance(
        dataset["persistent_workers"], bool
    ):
        raise TypeError("dataset.persistent_workers must be a boolean")
    if "prefetch_factor" in dataset:
        dataset["prefetch_factor"] = _require_integer(
            dataset["prefetch_factor"], "dataset.prefetch_factor"
        )
    if "augment" in dataset and not isinstance(dataset["augment"], bool):
        raise TypeError("dataset.augment must be a boolean")
    if "photometric_augment" in dataset and not isinstance(
        dataset["photometric_augment"], bool
    ):
        raise TypeError("dataset.photometric_augment must be a boolean")
    for field in (
        "photometric_prob",
        "brightness_jitter",
        "contrast_jitter",
        "gamma_jitter",
    ):
        if field in dataset:
            dataset[field] = _require_float(dataset[field], f"dataset.{field}")
    if "scale_augment" in dataset and not isinstance(dataset["scale_augment"], bool):
        raise TypeError("dataset.scale_augment must be a boolean")
    for field in ("scale_prob", "scale_min", "scale_max"):
        if field in dataset:
            dataset[field] = _require_float(dataset[field], f"dataset.{field}")
    if "block_size_m" in dataset:
        dataset["block_size_m"] = _require_float(
            dataset["block_size_m"], "dataset.block_size_m"
        )
    if "aois" in dataset:
        raw_aois = dataset["aois"]
        if not isinstance(raw_aois, list) or not all(
            isinstance(item, str) for item in raw_aois
        ):
            raise TypeError("dataset.aois must be a list of SpaceNet AOI strings")
        dataset["aois"] = list(raw_aois)
    if "raw_source" in dataset:
        dataset["raw_source"] = _require_string(
            dataset["raw_source"], "dataset.raw_source"
        )

    training["epochs"] = _require_integer(training.get("epochs"), "training.epochs")
    training["optimizer"] = _require_string(
        training.get("optimizer"), "training.optimizer"
    )
    training["loss"] = _require_string(training.get("loss"), "training.loss")
    training["learning_rate"] = _require_float(
        training.get("learning_rate"), "training.learning_rate"
    )
    if "weight_decay" in training:
        training["weight_decay"] = _require_float(
            training["weight_decay"], "training.weight_decay"
        )
    if "positive_weight" in training:
        training["positive_weight"] = _require_float(
            training["positive_weight"], "training.positive_weight"
        )
    if "dice_weight" in training:
        training["dice_weight"] = _require_float(
            training["dice_weight"], "training.dice_weight"
        )
    training["threshold"] = _require_float(
        training.get("threshold"), "training.threshold"
    )
    training["checkpoint_interval"] = _require_integer(
        training.get("checkpoint_interval"), "training.checkpoint_interval"
    )
    if "precision" in training:
        training["precision"] = _require_string(
            training["precision"], "training.precision"
        )
    if "compile" in training and not isinstance(training["compile"], bool):
        raise TypeError("training.compile must be a boolean")
    if "compile_mode" in training:
        training["compile_mode"] = _require_string(
            training["compile_mode"], "training.compile_mode"
        )
    if "channels_last" in training and not isinstance(training["channels_last"], bool):
        raise TypeError("training.channels_last must be a boolean")
    if "lr_scheduler" in training:
        training["lr_scheduler"] = _require_string(
            training["lr_scheduler"], "training.lr_scheduler"
        )
    if "warmup_epochs" in training:
        training["warmup_epochs"] = _require_integer(
            training["warmup_epochs"], "training.warmup_epochs"
        )
    if "target_mode" in training:
        training["target_mode"] = _require_string(
            training["target_mode"], "training.target_mode"
        )
    if "boundary_weight" in training:
        training["boundary_weight"] = _require_float(
            training["boundary_weight"], "training.boundary_weight"
        )
    if "boundary_positive_weight" in training:
        training["boundary_positive_weight"] = _require_float(
            training["boundary_positive_weight"], "training.boundary_positive_weight"
        )
    if "boundary_width_px" in training:
        training["boundary_width_px"] = _require_integer(
            training["boundary_width_px"], "training.boundary_width_px"
        )
    if "contact_gap_px" in training:
        training["contact_gap_px"] = _require_integer(
            training["contact_gap_px"], "training.contact_gap_px"
        )

    config.update(
        experiment=experiment,
        model=model,
        dataset=dataset,
        training=training,
    )
    return cast(ExperimentConfig, config)


def _require_mapping(value: object, name: str) -> dict[str, object]:
    """Narrow an external TOML table to a string-keyed mapping."""
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise TypeError(f"{name} must be a TOML table with string keys")
    return cast(dict[str, object], value)


def _require_string(value: object, name: str) -> str:
    """Return a string TOML value or describe the expected type."""
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string")
    return value


def _require_integer(value: object, name: str) -> int:
    """Return an integer TOML value without accepting booleans or strings."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _require_float(value: object, name: str) -> float:
    """Normalize an integer or float TOML value to a float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    return float(value)


def validate_experiment_config(config: ExperimentConfig) -> None:
    """Check required experiment settings and their supported ranges.

    Args:
        config: Parsed experiment settings.

    Raises:
        ValueError: If a required section, key, or value is invalid.
    """
    required = {"experiment", "model", "dataset", "training"}
    missing = required - config.keys()
    if missing:
        raise ValueError(
            f"Experiment config is missing sections: {', '.join(sorted(missing))}"
        )
    if config.get("schema_version") != 1:
        raise ValueError("Experiment config schema_version must be 1")

    experiment = config["experiment"]
    model = config["model"]
    dataset = config["dataset"]
    training = config["training"]
    if not experiment.get("name"):
        raise ValueError("experiment.name must be a non-empty string")
    if experiment["seed"] < 0:
        raise ValueError("experiment.seed must be non-negative")
    model_spec = model_spec_from_config(model)
    target_spec = target_spec_from_config(training)
    if model_spec.out_channels != target_spec.out_channels:
        raise ValueError(
            f"model.out_channels ({model_spec.out_channels}) must match "
            f"training.target_mode={target_spec.mode.value!r} "
            f"({target_spec.out_channels} channel(s))"
        )
    if dataset["image_scale"] <= 0:
        raise ValueError("dataset.image_scale must be positive")
    if "block_size_m" in dataset and dataset["block_size_m"] <= 0:
        raise ValueError("dataset.block_size_m must be positive")
    if "aois" in dataset:
        aois = dataset["aois"]
        if not aois:
            raise ValueError("dataset.aois must contain at least one SpaceNet 2 AOI")
        for aoi in aois:
            try:
                parse_spacenet_aoi(aoi)
            except SpaceNetPreparationError as error:
                raise ValueError(str(error)) from error
    if "raw_source" in dataset:
        try:
            RawDataSource(dataset["raw_source"])
        except ValueError as error:
            valid = ", ".join(member.value for member in RawDataSource)
            raise ValueError(f"dataset.raw_source must be one of: {valid}") from error
    if dataset["batch_size"] < 1:
        raise ValueError("dataset.batch_size must be positive")
    if dataset["num_workers"] < 0:
        raise ValueError("dataset.num_workers must be non-negative")
    if dataset.get("persistent_workers", DEFAULT_PERSISTENT_WORKERS) and (
        dataset["num_workers"] == 0
    ):
        raise ValueError("dataset.persistent_workers requires dataset.num_workers > 0")
    if "prefetch_factor" in dataset:
        if dataset["prefetch_factor"] < 1:
            raise ValueError("dataset.prefetch_factor must be positive")
        if dataset["num_workers"] == 0:
            raise ValueError("dataset.prefetch_factor requires dataset.num_workers > 0")
    if training["epochs"] < 1:
        raise ValueError("training.epochs must be positive")
    if training.get("optimizer") != "adamw":
        raise ValueError("training.optimizer must be 'adamw'")
    loss_spec_from_config(training)
    augmentation_config_from_dataset(dataset)
    if training["learning_rate"] <= 0:
        raise ValueError("training.learning_rate must be positive")
    if training.get("weight_decay", 0.0) < 0:
        raise ValueError("training.weight_decay must be non-negative")
    if training["checkpoint_interval"] < 1:
        raise ValueError("training.checkpoint_interval must be positive")
    threshold = training["threshold"]
    if not 0 <= threshold <= 1:
        raise ValueError("training.threshold must be between zero and one")
    if "precision" in training:
        try:
            PrecisionMode(training["precision"])
        except ValueError as error:
            valid = ", ".join(member.value for member in PrecisionMode)
            raise ValueError(f"training.precision must be one of: {valid}") from error
    if "compile_mode" in training and (
        training["compile_mode"] not in VALID_COMPILE_MODES
    ):
        valid_modes = ", ".join(sorted(VALID_COMPILE_MODES))
        raise ValueError(f"training.compile_mode must be one of: {valid_modes}")
    if "lr_scheduler" in training:
        try:
            LRSchedulerMode(training["lr_scheduler"])
        except ValueError as error:
            valid = ", ".join(member.value for member in LRSchedulerMode)
            raise ValueError(
                f"training.lr_scheduler must be one of: {valid}"
            ) from error
    warmup_epochs = training.get("warmup_epochs", DEFAULT_WARMUP_EPOCHS)
    if warmup_epochs < 0:
        raise ValueError("training.warmup_epochs must be non-negative")
    if warmup_epochs >= training["epochs"]:
        raise ValueError("training.warmup_epochs must be less than training.epochs")


def target_spec_from_config(training: TrainingSettings) -> TargetSpec:
    """Parse and validate the configured target formulation from ``[training]``.

    Args:
        training: Training section of an experiment configuration.

    Returns:
        Validated ``TargetSpec`` governing target channels and boundary rasterization.

    Raises:
        ValueError: If ``target_mode`` or boundary-specific hyperparameters are
            invalid or supplied with ``target_mode='binary'``.
    """
    raw_mode = training.get("target_mode", TargetMode.BINARY.value)
    try:
        mode = TargetMode(str(raw_mode))
    except ValueError as error:
        valid = ", ".join(member.value for member in TargetMode)
        raise ValueError(f"training.target_mode must be one of: {valid}") from error

    boundary_only_fields = (
        "boundary_weight",
        "boundary_positive_weight",
        "boundary_width_px",
        "contact_gap_px",
    )
    if mode is TargetMode.BINARY:
        for field in boundary_only_fields:
            if field in training:
                raise ValueError(
                    f"training.{field} is only valid when "
                    "training.target_mode='foreground_boundary'"
                )
        return TargetSpec(mode=TargetMode.BINARY)

    boundary_weight = float(training.get("boundary_weight", DEFAULT_BOUNDARY_WEIGHT))
    boundary_positive_weight = float(
        training.get("boundary_positive_weight", DEFAULT_BOUNDARY_POSITIVE_WEIGHT)
    )
    boundary_width_px = int(
        training.get("boundary_width_px", DEFAULT_BOUNDARY_WIDTH_PX)
    )
    contact_gap_px = int(training.get("contact_gap_px", DEFAULT_CONTACT_GAP_PX))

    if boundary_weight <= 0.0:
        raise ValueError("training.boundary_weight must be positive")
    if boundary_positive_weight <= 0.0:
        raise ValueError("training.boundary_positive_weight must be positive")
    if boundary_width_px < 1:
        raise ValueError("training.boundary_width_px must be at least 1")
    if contact_gap_px < 0:
        raise ValueError("training.contact_gap_px must be non-negative")

    return TargetSpec(
        mode=TargetMode.FOREGROUND_BOUNDARY,
        boundary_weight=boundary_weight,
        boundary_positive_weight=boundary_positive_weight,
        boundary_width_px=boundary_width_px,
        contact_gap_px=contact_gap_px,
    )


def loss_spec_from_config(training: TrainingSettings) -> LossSpec:
    """Parse and validate the configured segmentation training loss.

    Args:
        training: Training section of an experiment configuration.

    Returns:
        Concrete loss specification for training, validation, and evaluation.

    Raises:
        ValueError: If the loss name or its parameters are invalid.
    """
    raw_loss = training.get("loss")
    try:
        loss_mode = LossMode(str(raw_loss))
    except ValueError as error:
        valid = ", ".join(member.value for member in LossMode)
        raise ValueError(f"training.loss must be one of: {valid}") from error

    match loss_mode:
        case LossMode.WEIGHTED_BCE_WITH_LOGITS:
            if "positive_weight" not in training:
                raise ValueError(
                    "training.positive_weight is required when "
                    "training.loss='weighted_bce_with_logits'"
                )
            if "dice_weight" in training:
                raise ValueError(
                    "training.dice_weight is only valid when training.loss='bce_dice'"
                )
            positive_weight = float(training["positive_weight"])
            if positive_weight <= 0:
                raise ValueError("training.positive_weight must be positive")
            return WeightedBCELossSpec(positive_weight=positive_weight)
        case LossMode.BCE_DICE:
            positive_weight = float(
                training.get("positive_weight", DEFAULT_BCE_DICE_POSITIVE_WEIGHT)
            )
            if positive_weight <= 0:
                raise ValueError("training.positive_weight must be positive")
            dice_weight = float(training.get("dice_weight", DEFAULT_DICE_WEIGHT))
            if not 0.0 < dice_weight <= 1.0:
                raise ValueError(
                    "training.dice_weight must be greater than zero and at most one"
                )
            return BCEDiceLossSpec(
                positive_weight=positive_weight,
                dice_weight=dice_weight,
            )


def augmentation_config_from_dataset(dataset: DatasetSettings) -> AugmentationConfig:
    """Parse and validate train-split augmentation settings from dataset config.

    Args:
        dataset: Dataset section of an experiment configuration.

    Returns:
        Validated augmentation configuration for ``SpaceNetDataset``.

    Raises:
        ValueError: If probabilities, jitter bounds, or scale bounds are invalid.
    """
    geometric = bool(dataset.get("augment", False))
    photometric = bool(dataset.get("photometric_augment", DEFAULT_PHOTOMETRIC_AUGMENT))
    photometric_prob = float(dataset.get("photometric_prob", DEFAULT_PHOTOMETRIC_PROB))
    brightness_jitter = float(
        dataset.get("brightness_jitter", DEFAULT_BRIGHTNESS_JITTER)
    )
    contrast_jitter = float(dataset.get("contrast_jitter", DEFAULT_CONTRAST_JITTER))
    gamma_jitter = float(dataset.get("gamma_jitter", DEFAULT_GAMMA_JITTER))
    scale = bool(dataset.get("scale_augment", DEFAULT_SCALE_AUGMENT))
    scale_prob = float(dataset.get("scale_prob", DEFAULT_SCALE_PROB))
    scale_min = float(dataset.get("scale_min", DEFAULT_SCALE_MIN))
    scale_max = float(dataset.get("scale_max", DEFAULT_SCALE_MAX))

    if not 0.0 <= photometric_prob <= 1.0:
        raise ValueError("dataset.photometric_prob must be between zero and one")
    if brightness_jitter < 0.0 or brightness_jitter >= 1.0:
        raise ValueError(
            "dataset.brightness_jitter must be non-negative and less than one"
        )
    if contrast_jitter < 0.0 or contrast_jitter >= 1.0:
        raise ValueError(
            "dataset.contrast_jitter must be non-negative and less than one"
        )
    if gamma_jitter < 0.0 or gamma_jitter >= 1.0:
        raise ValueError("dataset.gamma_jitter must be non-negative and less than one")
    if not 0.0 <= scale_prob <= 1.0:
        raise ValueError("dataset.scale_prob must be between zero and one")
    if scale_min <= 0.0:
        raise ValueError("dataset.scale_min must be positive")
    if scale_max < scale_min:
        raise ValueError("dataset.scale_max must be at least dataset.scale_min")

    return AugmentationConfig(
        geometric=geometric,
        photometric=photometric,
        photometric_prob=photometric_prob,
        brightness_jitter=brightness_jitter,
        contrast_jitter=contrast_jitter,
        gamma_jitter=gamma_jitter,
        scale=scale,
        scale_prob=scale_prob,
        scale_min=scale_min,
        scale_max=scale_max,
    )


def validate_spatial_split_matches_manifest(
    config: ExperimentConfig, manifest_path: Path
) -> None:
    """Ensure configured spatial-split settings match the selected snapshot.

    Args:
        config: Validated experiment configuration.
        manifest_path: Prepared snapshot manifest used for the run.

    Raises:
        ValueError: If the config and manifest use different block sizes, or if
            the manifest does not record its block size.
        OSError: If the manifest cannot be read.
    """
    expected_block = config["dataset"].get("block_size_m")
    if expected_block is None:
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        actual_block = manifest["preparation"]["spatial_split"]["block_size_m"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            "Snapshot manifest is missing spatial_split.block_size_m"
        ) from error
    if float(actual_block) != float(expected_block):
        raise ValueError(
            "Experiment config block_size_m="
            f"{float(expected_block):g} differs from snapshot manifest "
            f"block_size_m={float(actual_block):g}"
        )
