"""Offline unit and CPU integration tests for Canopy's Dagster workflows."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest
from dagster import DagsterInstance, FilesystemIOManager

from canopy.data.spacenet_tiles import RawDataSource, SpaceNetAOI
from workflows.backends.modal import ModalBackend
from workflows.backends.protocol import (
    BackendType,
    DeviceType,
    EvaluationSplit,
    StagedDataset,
)
from workflows.config import (
    EXPERIMENT_PARTITIONS,
    load_workflow_experiment_settings,
    resolve_experiment_config_path,
)
from workflows.definitions import defs
from workflows.resources import ComputeResource

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_core_package_has_no_orchestrator_or_modal_imports() -> None:
    """Ensure ``src/canopy`` never imports Dagster, Modal, or workflow code."""
    forbidden = {"dagster", "modal", "workflows"}
    core_root = PROJECT_ROOT / "src" / "canopy"
    for path in sorted(core_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level = alias.name.split(".", 1)[0]
                    assert top_level not in forbidden, (
                        f"{path} imports forbidden package {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_level = node.module.split(".", 1)[0]
                assert top_level not in forbidden, (
                    f"{path} imports from forbidden package {node.module!r}"
                )


def test_modal_module_does_not_import_dagster() -> None:
    """Ensure the Modal GPU container can import ``workflows.backends.modal`` without Dagster."""
    modal_import_chain = (
        PROJECT_ROOT / "src" / "workflows" / "__init__.py",
        PROJECT_ROOT / "src" / "workflows" / "backends" / "__init__.py",
        PROJECT_ROOT / "src" / "workflows" / "backends" / "protocol.py",
        PROJECT_ROOT / "src" / "workflows" / "backends" / "modal.py",
    )
    for path in modal_import_chain:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] != "dagster", (
                        f"{path} must not import dagster"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[0] != "dagster", (
                    f"{path} must not import from dagster"
                )


def test_workflow_jobs_isolate_held_out_test_evaluation() -> None:
    """Verify raw download and test evaluation are isolated as manual-only jobs."""
    download_job = defs.resolve_job_def("download_raw_data_job")
    train_job = defs.resolve_job_def("train_and_validate_job")
    test_job = defs.resolve_job_def("evaluate_test_job")

    assert set(download_job.graph.node_names()) == {"raw_spacenet2_data"}
    assert set(train_job.graph.node_names()) == {
        "spacenet2_snapshot",
        "staged_dataset",
        "trained_model",
        "validation_evaluation",
    }
    assert "raw_spacenet2_data" not in train_job.graph.node_names()
    assert "test_evaluation" not in train_job.graph.node_names()
    assert set(test_job.graph.node_names()) == {"test_evaluation"}
    assert list(defs.schedules or ()) == []
    assert list(defs.sensors or ()) == []
    partition_keys = set(EXPERIMENT_PARTITIONS.get_partition_keys())
    assert {
        "spacenet2-unet-baseline",
        "spacenet2-unet-pilot-128",
        "spacenet2-unet-pilot-256",
        "spacenet2-unet-smoke",
    }.issubset(partition_keys)

    smoke_settings = load_workflow_experiment_settings(
        resolve_experiment_config_path("spacenet2-unet-smoke")
    )
    assert smoke_settings.dataset_name == "paris-tiny-smoke"
    assert smoke_settings.aois == (SpaceNetAOI.PARIS,)
    assert smoke_settings.raw_source is RawDataSource.SMOKE_FIXTURE
    assert smoke_settings.backend is BackendType.LOCAL
    assert smoke_settings.device is DeviceType.CPU

    baseline_settings = load_workflow_experiment_settings(
        resolve_experiment_config_path("spacenet2-unet-baseline")
    )
    assert baseline_settings.dataset_name == "paris-full-1km"
    assert baseline_settings.aois == (SpaceNetAOI.PARIS,)
    assert baseline_settings.raw_source is RawDataSource.SPACENET_S3
    assert baseline_settings.max_tiles is None
    assert baseline_settings.backend is BackendType.MODAL

    pilot_settings = load_workflow_experiment_settings(
        resolve_experiment_config_path("spacenet2-unet-pilot-128")
    )
    assert pilot_settings.dataset_name == "paris-pilot-128"
    assert pilot_settings.aois == (SpaceNetAOI.PARIS,)
    assert pilot_settings.max_tiles == 128
    assert pilot_settings.backend is BackendType.MODAL


@pytest.mark.integration
def test_train_and_validate_then_manual_test_job_offline_cpu(tmp_path: Path) -> None:
    """Run manual raw extraction, train/validate, and manual test job offline on CPU."""
    raw_dir = tmp_path / "raw"
    prepared_dir = tmp_path / "prepared"
    runs_dir = tmp_path / "runs"
    io_dir = tmp_path / "dagster-io"

    download_job = defs.resolve_job_def("download_raw_data_job")
    train_job = defs.resolve_job_def("train_and_validate_job")
    test_job = defs.resolve_job_def("evaluate_test_job")

    compute_resource = ComputeResource(runs_dir=str(runs_dir))
    io_manager = FilesystemIOManager(base_dir=str(io_dir))

    with DagsterInstance.ephemeral() as instance:
        download_result = download_job.execute_in_process(
            instance=instance,
            partition_key="spacenet2-unet-smoke",
            resources={"compute": compute_resource, "io_manager": io_manager},
            run_config={
                "ops": {
                    "raw_spacenet2_data": {
                        "config": {
                            "raw_dir": str(raw_dir),
                        }
                    }
                }
            },
        )
        assert download_result.success
        assert (raw_dir / "paris-tiny" / "PS-RGB").is_dir()

        train_result = train_job.execute_in_process(
            instance=instance,
            partition_key="spacenet2-unet-smoke",
            resources={"compute": compute_resource, "io_manager": io_manager},
            run_config={
                "ops": {
                    "spacenet2_snapshot": {
                        "config": {
                            "raw_dir": str(raw_dir),
                            "prepared_dir": str(prepared_dir),
                        }
                    },
                    "validation_evaluation": {
                        "config": {
                            "gallery_count": 4,
                            "gallery_seed": 42,
                        }
                    },
                }
            },
        )
        assert train_result.success

        run_dirs = list(runs_dir.iterdir())
        assert len(run_dirs) == 1
        run_dir = run_dirs[0]
        assert (run_dir / "best_model.pt").is_file()
        assert (run_dir / "evaluation" / "validation" / "metrics.json").is_file()
        assert (
            run_dir / "evaluation" / "validation" / "prediction-gallery-preview-01.jpg"
        ).is_file()
        assert not (run_dir / "evaluation" / "test").exists()

        test_result = test_job.execute_in_process(
            instance=instance,
            partition_key="spacenet2-unet-smoke",
            resources={"compute": compute_resource, "io_manager": io_manager},
            run_config={
                "ops": {
                    "test_evaluation": {
                        "config": {
                            "gallery_count": 4,
                            "gallery_seed": 42,
                        }
                    }
                }
            },
        )
        assert test_result.success

        test_report_path = run_dir / "evaluation" / "test" / "metrics.json"
        assert test_report_path.is_file()
        test_report = json.loads(test_report_path.read_text(encoding="utf-8"))
        assert test_report["split"] == "test"
        assert (
            run_dir / "evaluation" / "test" / "prediction-gallery-preview-01.jpg"
        ).is_file()


def test_modal_backend_skips_redundant_upload_when_snapshot_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not re-upload dataset files if the Modal Volume already has the snapshot."""
    snapshot_dir = tmp_path / "paris-full-1km"
    snapshot_dir.mkdir()
    manifest_path = snapshot_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"snapshot_id": "abc123def456"}), encoding="utf-8"
    )

    backend = ModalBackend(runs_dir=tmp_path / "runs", volume_name="canopy-spacenet")
    uploads: list[tuple[Path, str]] = []
    monkeypatch.setattr(
        backend,
        "_read_remote_snapshot_id",
        lambda remote_path: "abc123def456",
    )
    monkeypatch.setattr(
        backend,
        "_upload_snapshot",
        lambda local_dir, remote_dir: uploads.append((local_dir, remote_dir)),
    )

    staged = backend.stage_dataset(manifest_path, "paris-full-1km")
    assert staged.uploaded is False
    assert staged.execution_manifest == "datasets/paris-full-1km/manifest.json"
    assert uploads == []


def test_modal_backend_uploads_and_downloads_train_and_eval_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Upload mismatched snapshots and download remote train/eval outputs locally."""
    snapshot_dir = tmp_path / "paris-full-1km"
    snapshot_dir.mkdir()
    manifest_path = snapshot_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"snapshot_id": "snap-new-001"}), encoding="utf-8"
    )
    config_path = PROJECT_ROOT / "configs" / "experiments" / "spacenet2-unet-smoke.toml"

    backend = ModalBackend(runs_dir=tmp_path / "runs", volume_name="canopy-spacenet")
    uploads: list[tuple[Path, str]] = []
    downloads: list[tuple[str, Path]] = []

    monkeypatch.setattr(backend, "_read_remote_snapshot_id", lambda _: None)
    monkeypatch.setattr(
        backend,
        "_upload_snapshot",
        lambda local_dir, remote_dir: uploads.append((local_dir, remote_dir)),
    )
    monkeypatch.setattr(backend, "_git_revision", lambda: "deadbeef1234")
    monkeypatch.setattr(
        backend,
        "_invoke_train_remote",
        lambda manifest, cfg, run_id, rev: (
            f"runs/{run_id}/20261212T000000Z-spacenet2-unet-smoke"
        ),
    )
    monkeypatch.setattr(
        backend,
        "_invoke_evaluate_remote",
        lambda manifest, run_path, split, count, seed: (
            f"{run_path}/evaluation/{split}/metrics.json"
        ),
    )

    def fake_download(remote_path: str, local_dest: Path) -> None:
        downloads.append((remote_path, local_dest))
        local_dest.mkdir(parents=True, exist_ok=True)
        if remote_path.endswith("evaluation/validation"):
            (local_dest / "metrics.json").write_text(
                json.dumps(
                    {
                        "dataset_snapshot_id": "snap-new-001",
                        "split": "validation",
                        "metrics": {
                            "iou": 0.51,
                            "dice": 0.67,
                            "precision": 0.58,
                            "recall": 0.81,
                            "loss": 0.42,
                        },
                    }
                ),
                encoding="utf-8",
            )
            (local_dest / "prediction-gallery-preview-01.jpg").write_bytes(b"jpg")
        else:
            (local_dest / "run.json").write_text(
                json.dumps(
                    {
                        "run_id": "20261212T000000Z-spacenet2-unet-smoke",
                        "experiment": "spacenet2-unet-smoke",
                        "dataset_snapshot_id": "snap-new-001",
                        "git_revision": "deadbeef1234",
                    }
                ),
                encoding="utf-8",
            )
            (local_dest / "best_model.json").write_text(
                json.dumps({"epoch": 1, "validation": {"iou": 0.51}}),
                encoding="utf-8",
            )

    monkeypatch.setattr(backend, "_download_from_volume", fake_download)

    staged = backend.stage_dataset(manifest_path, "paris-full-1km")
    assert isinstance(staged, StagedDataset)
    assert staged.uploaded is True
    assert uploads == [(snapshot_dir.resolve(), "datasets/paris-full-1km")]

    trained = backend.train(staged, config_path, run_id="modal-test-1")
    assert trained.run_id == "20261212T000000Z-spacenet2-unet-smoke"
    assert trained.best_epoch == 1
    assert trained.best_validation_iou == pytest.approx(0.51)
    assert (
        trained.local_run_dir
        == (tmp_path / "runs" / "20261212T000000Z-spacenet2-unet-smoke").resolve()
    )

    evaluated = backend.evaluate(staged, trained, split=EvaluationSplit.VALIDATION)
    assert evaluated.split is EvaluationSplit.VALIDATION
    assert evaluated.iou == pytest.approx(0.51)
    assert len(evaluated.gallery_pages) == 1
    assert len(downloads) == 2


def test_modal_backend_remote_download_and_prepare_syncs_only_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Download raw AOIs and prepare snapshots on Modal, syncing only manifest + previews."""
    backend = ModalBackend(runs_dir=tmp_path / "runs", volume_name="canopy-spacenet")
    raw_calls: list[tuple[list[str], int]] = []
    prepare_calls: list[tuple[str, list[str]]] = []

    def fake_download_raw(
        aois: list[str], *, max_concurrency: int
    ) -> dict[str, object]:
        raw_calls.append((aois, max_concurrency))
        return {
            "aois": aois,
            "raw_dir": "raw",
            "downloaded_files": 20,
            "skipped_files": 2,
            "downloaded_bytes": 1024,
        }

    def fake_prepare_remote(
        dataset_name: str,
        aois: list[str],
        **kwargs: object,
    ) -> dict[str, object]:
        del kwargs
        prepare_calls.append((dataset_name, aois))
        return {
            "dataset_name": dataset_name,
            "snapshot_id": "remote-snap-999",
            "execution_manifest": f"datasets/{dataset_name}/manifest.json",
            "reused": False,
        }

    def fake_download_summary(dataset_name: str, local_dir: Path) -> Path:
        local_dir.mkdir(parents=True, exist_ok=True)
        (local_dir / "previews").mkdir(exist_ok=True)
        (local_dir / "previews" / "split-map.png").write_bytes(b"png")
        manifest_path = local_dir / "manifest.json"
        manifest_path.write_text(
            json.dumps(
                {
                    "snapshot_id": "remote-snap-999",
                    "aoi": "AOI_3_Paris,AOI_2_Vegas",
                    "aois": ["AOI_3_Paris", "AOI_2_Vegas"],
                    "preparation": {"spatial_split": {"block_size_m": 1000.0}},
                    "samples": [
                        {"split": "train"},
                        {"split": "validation"},
                        {"split": "test"},
                    ],
                }
            ),
            encoding="utf-8",
        )
        return manifest_path

    monkeypatch.setattr(backend, "_invoke_download_raw_remote", fake_download_raw)
    monkeypatch.setattr(backend, "_invoke_prepare_remote", fake_prepare_remote)
    monkeypatch.setattr(backend, "_read_remote_snapshot_id", lambda _: None)
    monkeypatch.setattr(backend, "_download_snapshot_summary", fake_download_summary)

    raw_result = backend.download_raw_data(
        aois=(SpaceNetAOI.PARIS, SpaceNetAOI.VEGAS),
        raw_source=RawDataSource.SPACENET_S3,
        raw_dir=tmp_path / "unused-local-raw",
        max_concurrency=16,
    )
    assert raw_calls == [(["AOI_3_Paris", "AOI_2_Vegas"], 16)]
    assert raw_result.backend is BackendType.MODAL
    assert raw_result.downloaded_files == 20

    snapshot = backend.prepare_dataset(
        dataset_name="paris-vegas-1km",
        aois=(SpaceNetAOI.PARIS, SpaceNetAOI.VEGAS),
        raw_source=RawDataSource.SPACENET_S3,
        raw_dir=tmp_path / "unused-local-raw",
        prepared_dir=tmp_path / "prepared",
        block_size_m=1000.0,
        validation_fraction=0.15,
        test_fraction=0.15,
        seed=42,
        max_tiles=None,
        reuse_existing=True,
    )
    assert prepare_calls == [("paris-vegas-1km", ["AOI_3_Paris", "AOI_2_Vegas"])]
    assert snapshot.backend is BackendType.MODAL
    assert snapshot.reused is False
    assert snapshot.aois == ("AOI_3_Paris", "AOI_2_Vegas")
    assert snapshot.execution_manifest == "datasets/paris-vegas-1km/manifest.json"
    assert (
        tmp_path
        / "prepared"
        / "modal"
        / "paris-vegas-1km"
        / "previews"
        / "split-map.png"
    ).is_file()
    assert not (tmp_path / "prepared" / "paris-vegas-1km").exists()

    # Subsequent reuse skips prepare_remote when the remote manifest already exists.
    prepare_calls.clear()
    monkeypatch.setattr(
        backend, "_read_remote_snapshot_id", lambda _: "remote-snap-999"
    )
    reused = backend.prepare_dataset(
        dataset_name="paris-vegas-1km",
        aois=(SpaceNetAOI.PARIS, SpaceNetAOI.VEGAS),
        raw_source=RawDataSource.SPACENET_S3,
        raw_dir=tmp_path / "unused-local-raw",
        prepared_dir=tmp_path / "prepared",
        block_size_m=1000.0,
        validation_fraction=0.15,
        test_fraction=0.15,
        seed=42,
        max_tiles=None,
        reuse_existing=True,
    )
    assert prepare_calls == []
    assert reused.reused is True
