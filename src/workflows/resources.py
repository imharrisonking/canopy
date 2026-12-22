"""Dagster resource composing the configured Canopy execution backend."""

from pathlib import Path

from dagster import ConfigurableResource

from canopy.evaluation.policy import DEFAULT_GALLERY_COUNT, DEFAULT_GALLERY_SEED
from workflows.backends.local import LocalBackend
from workflows.backends.protocol import (
    BackendType,
    DeviceType,
    EvaluationResult,
    EvaluationSplit,
    ExecutionBackend,
    StagedDataset,
    TrainingResult,
)
from workflows.config import (
    DEFAULT_ALLOW_HEAVY_LOCAL,
    DEFAULT_BACKEND,
    DEFAULT_DEVICE,
    DEFAULT_RUNS_DIR,
    DEFAULT_VOLUME_NAME,
)


class ComputeResource(ConfigurableResource):
    """Configurable Dagster resource that delegates to an ``ExecutionBackend``.

    When ``backend`` or ``device`` is omitted (``None``), the resource falls back
    to the experiment TOML's ``[compute]`` section and then to the workflow
    defaults. Setting them in Dagster Launchpad overrides the TOML.

    Attributes:
        backend: Optional override for the execution backend (``local`` or ``modal``).
        device: Optional override for the local PyTorch device.
        runs_dir: Local parent directory for saved or downloaded run outputs.
        volume_name: Persistent Modal Volume name when using ``BackendType.MODAL``.
        allow_heavy_local: Bypass host resource guards for local CPU runs.
    """

    backend: BackendType | None = None
    device: DeviceType | None = None
    runs_dir: str = str(DEFAULT_RUNS_DIR)
    volume_name: str = DEFAULT_VOLUME_NAME
    allow_heavy_local: bool = DEFAULT_ALLOW_HEAVY_LOCAL

    def create_backend(
        self,
        *,
        backend: BackendType | None = None,
        device: DeviceType | None = None,
    ) -> ExecutionBackend:
        """Instantiate the resolved execution backend."""
        selected_backend = self.backend or backend or DEFAULT_BACKEND
        selected_device = self.device or device or DEFAULT_DEVICE
        if selected_backend is BackendType.LOCAL:
            return LocalBackend(
                device=selected_device,
                runs_dir=Path(self.runs_dir),
                allow_heavy_local=self.allow_heavy_local,
            )
        from workflows.backends.modal import ModalBackend

        return ModalBackend(
            runs_dir=Path(self.runs_dir),
            volume_name=self.volume_name,
        )

    def stage_dataset(
        self,
        local_manifest_path: Path,
        dataset_name: str,
        *,
        backend: BackendType | None = None,
        device: DeviceType | None = None,
    ) -> StagedDataset:
        """Stage a locally prepared snapshot for the resolved backend."""
        return self.create_backend(backend=backend, device=device).stage_dataset(
            local_manifest_path, dataset_name
        )

    def train(
        self,
        staged_dataset: StagedDataset,
        config_path: Path,
        *,
        run_id: str | None = None,
        backend: BackendType | None = None,
        device: DeviceType | None = None,
    ) -> TrainingResult:
        """Run training through the resolved backend."""
        return self.create_backend(backend=backend, device=device).train(
            staged_dataset, config_path, run_id=run_id
        )

    def evaluate(
        self,
        staged_dataset: StagedDataset,
        training_result: TrainingResult,
        *,
        split: EvaluationSplit,
        gallery_count: int = DEFAULT_GALLERY_COUNT,
        gallery_seed: int = DEFAULT_GALLERY_SEED,
        backend: BackendType | None = None,
        device: DeviceType | None = None,
    ) -> EvaluationResult:
        """Evaluate a trained checkpoint through the resolved backend."""
        return self.create_backend(backend=backend, device=device).evaluate(
            staged_dataset,
            training_result,
            split=split,
            gallery_count=gallery_count,
            gallery_seed=gallery_seed,
        )
