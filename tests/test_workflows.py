"""Offline unit and CPU integration tests for Canopy's lightweight workflows."""

from __future__ import annotations

import ast
import builtins
import json
from pathlib import Path

import pytest

from canopy.data.spacenet_tiles import RawDataSource, SpaceNetAOI
from workflows.backends.modal import ModalBackend
from workflows.backends.protocol import (
    BackendType,
    DetachedPipelineResult,
    DeviceType,
    EvaluationResult,
    EvaluationSplit,
    StagedDataset,
    TrainingResult,
)
from workflows.cli import main as workflow_cli_main
from workflows.config import (
    discover_experiment_names,
    load_workflow_experiment_settings,
    resolve_experiment_config_path,
)
from workflows.runner import create_backend, evaluate_test_workflow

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


def test_workflows_package_has_no_dagster_imports() -> None:
    """Ensure ``src/workflows`` has zero Dagster imports after retirement."""
    workflows_root = PROJECT_ROOT / "src" / "workflows"
    for path in sorted(workflows_root.rglob("*.py")):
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


def test_experiment_discovery_and_settings(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify experiment TOML discovery, settings parsing, and ``list`` output."""
    experiment_names = set(discover_experiment_names())
    assert {
        "spacenet2-unet-baseline",
        "spacenet2-unet-pilot-128",
        "spacenet2-unet-pilot-256",
        "spacenet2-unet-smoke",
    }.issubset(experiment_names)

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

    assert workflow_cli_main(["list"]) == 0
    stdout = capsys.readouterr().out
    assert "spacenet2-unet-smoke" in stdout
    assert "spacenet2-unet-baseline" in stdout


@pytest.mark.integration
def test_workflow_cli_download_run_and_manual_test_offline_cpu(
    tmp_path: Path,
) -> None:
    """Exercise download -> run -> evaluate-test offline on CPU with test isolation."""
    raw_dir = tmp_path / "raw"
    prepared_dir = tmp_path / "prepared"
    runs_dir = tmp_path / "runs"

    assert (
        workflow_cli_main(
            [
                "download",
                "spacenet2-unet-smoke",
                "--raw-dir",
                str(raw_dir),
            ]
        )
        == 0
    )
    assert (raw_dir / "paris-tiny" / "PS-RGB").is_dir()

    assert (
        workflow_cli_main(
            [
                "run",
                "spacenet2-unet-smoke",
                "--raw-dir",
                str(raw_dir),
                "--prepared-dir",
                str(prepared_dir),
                "--runs-dir",
                str(runs_dir),
                "--gallery-count",
                "4",
                "--gallery-seed",
                "42",
            ]
        )
        == 0
    )

    run_dirs = list(runs_dir.iterdir())
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "best_model.pt").is_file()
    assert (run_dir / "evaluation" / "validation" / "metrics.json").is_file()
    assert (
        run_dir / "evaluation" / "validation" / "prediction-gallery-preview-01.jpg"
    ).is_file()
    assert not (run_dir / "evaluation" / "test").exists()

    with pytest.raises(SystemExit) as exc_info:
        workflow_cli_main(["evaluate-test", "spacenet2-unet-smoke"])
    assert exc_info.value.code == 2

    assert (
        workflow_cli_main(
            [
                "evaluate-test",
                "spacenet2-unet-smoke",
                "--run",
                str(run_dir),
                "--prepared-dir",
                str(prepared_dir),
                "--gallery-count",
                "4",
                "--gallery-seed",
                "42",
            ]
        )
        == 0
    )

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
        lambda manifest, run_path, split, count, seed, *, threshold=None, tune_threshold=False: (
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


def test_modal_backend_detached_pipeline_submission_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify detached Modal pipeline submission offline and reject local --detach."""
    spawn_calls: list[dict[str, object]] = []

    def fake_spawn(self: ModalBackend, **kwargs: object) -> None:
        del self
        spawn_calls.append(dict(kwargs))

    monkeypatch.setattr(ModalBackend, "_git_revision", lambda self: "cafebabe1234")
    monkeypatch.setattr(ModalBackend, "_invoke_detached_pipeline_remote", fake_spawn)

    backend = ModalBackend(runs_dir=tmp_path / "runs", volume_name="canopy-spacenet")
    config_path = (
        PROJECT_ROOT / "configs" / "experiments" / "spacenet2-unet-baseline.toml"
    )
    submitted = backend.run_detached_pipeline(
        dataset_name="paris-full-1km",
        aois=(SpaceNetAOI.PARIS,),
        config_path=config_path,
        raw_source=RawDataSource.SPACENET_S3,
        block_size_m=1000.0,
        validation_fraction=0.15,
        test_fraction=0.15,
        seed=42,
        max_tiles=None,
        reuse_existing=True,
        run_id="detached-run-01",
    )
    assert isinstance(submitted, DetachedPipelineResult)
    assert submitted.run_id == "detached-run-01"
    assert submitted.backend is BackendType.MODAL
    assert len(spawn_calls) == 1
    assert spawn_calls[0]["config_name"] == "spacenet2-unet-baseline.toml"
    assert spawn_calls[0]["run_id"] == "detached-run-01"

    assert (
        workflow_cli_main(
            [
                "run",
                "spacenet2-unet-baseline",
                "--detach",
                "--run-id",
                "detached-cli-02",
                "--runs-dir",
                str(tmp_path / "runs"),
            ]
        )
        == 0
    )
    stdout = capsys.readouterr().out
    assert "detached-cli-02" in stdout
    assert "modal app logs canopy-spacenet-training" in stdout
    assert "canopy-workflow sync runs/detached-cli-02" in stdout

    # --detach must fail cleanly when targeting local execution.
    assert workflow_cli_main(["run", "spacenet2-unet-smoke", "--detach"]) == 2
    assert "--detach is only supported with --backend modal" in capsys.readouterr().err


def test_modal_backend_sync_run_direct_and_nested(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Sync both a direct Modal run folder and a parent invocation folder."""

    def fake_download(self: ModalBackend, remote_path: str, local_dest: Path) -> None:
        del self
        if remote_path == "runs/inv-1/20261223T000000Z-spacenet2-unet-baseline":
            target = local_dest
        else:
            target = local_dest / "20261223T000000Z-spacenet2-unet-baseline"
        target.mkdir(parents=True, exist_ok=True)
        (target / "run.json").write_text(
            json.dumps(
                {
                    "run_id": "20261223T000000Z-spacenet2-unet-baseline",
                    "experiment": "spacenet2-unet-baseline",
                    "dataset_snapshot_id": "snap-777",
                    "git_revision": "cafebabe1234",
                }
            ),
            encoding="utf-8",
        )
        (target / "best_model.json").write_text(
            json.dumps({"epoch": 12, "validation": {"iou": 0.5099}}),
            encoding="utf-8",
        )

    monkeypatch.setattr(ModalBackend, "_download_from_volume", fake_download)

    backend = ModalBackend(runs_dir=tmp_path / "runs", volume_name="canopy-spacenet")
    direct = backend.sync_run("runs/inv-1/20261223T000000Z-spacenet2-unet-baseline")
    assert isinstance(direct, TrainingResult)
    assert direct.best_epoch == 12
    assert direct.best_validation_iou == pytest.approx(0.5099)

    nested = backend.sync_run("runs/inv-1")
    assert nested.execution_run_path == (
        "runs/inv-1/20261223T000000Z-spacenet2-unet-baseline"
    )

    assert (
        workflow_cli_main(
            [
                "sync",
                "runs/inv-1",
                "--runs-dir",
                str(tmp_path / "runs"),
            ]
        )
        == 0
    )
    assert "Synced Modal run 20261223T000000Z-spacenet2-unet-baseline" in (
        capsys.readouterr().out
    )


def test_modal_evaluate_test_workflow_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify manual held-out test evaluation routes remote paths and threshold to ModalBackend."""
    captured: list[tuple[str, str, EvaluationSplit, float | None]] = []

    def fake_evaluate(
        self: ModalBackend,
        staged_dataset: StagedDataset,
        training_result: TrainingResult,
        *,
        split: EvaluationSplit,
        threshold: float | None = None,
        tune_threshold: bool = False,
        gallery_count: int = 8,
        gallery_seed: int = 42,
    ) -> EvaluationResult:
        del self, tune_threshold, gallery_count, gallery_seed
        captured.append(
            (
                staged_dataset.execution_manifest,
                training_result.execution_run_path,
                split,
                threshold,
            )
        )
        return EvaluationResult(
            split=split,
            snapshot_id="snap-777",
            iou=0.4744,
            dice=0.6435,
            precision=0.61,
            recall=0.68,
            loss=0.39,
            local_report_path=tmp_path / "metrics.json",
            execution_report_path=(
                f"{training_result.execution_run_path}/evaluation/test/metrics.json"
            ),
            gallery_pages=(),
            backend=BackendType.MODAL,
        )

    monkeypatch.setattr(ModalBackend, "evaluate", fake_evaluate)

    result = evaluate_test_workflow(
        "spacenet2-unet-baseline",
        run_ref="runs/inv-1/20261223T000000Z-spacenet2-unet-baseline",
        runs_dir=tmp_path / "runs",
        threshold=0.75,
    )
    assert result.split is EvaluationSplit.TEST
    assert result.iou == pytest.approx(0.4744)
    assert captured == [
        (
            "datasets/paris-full-1km/manifest.json",
            "runs/inv-1/20261223T000000Z-spacenet2-unet-baseline",
            EvaluationSplit.TEST,
            0.75,
        )
    ]


def test_create_backend_modal_missing_extra_gives_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail with a clear install command when modal is unavailable."""
    real_import = builtins.__import__

    def fake_import(
        name: str,
        globals: dict[str, object] | None = None,
        locals: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> object:
        if name == "workflows.backends.modal":
            raise ModuleNotFoundError("No module named 'modal'", name="modal")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="uv sync --locked --extra workflows"):
        create_backend(backend=BackendType.MODAL)


def test_evaluate_test_workflow_rejects_snapshot_id_mismatch(
    tmp_path: Path,
) -> None:
    """Reject local held-out test evaluation when manifest and run snapshot IDs differ."""
    prepared_dir = tmp_path / "prepared"
    snapshot_dir = prepared_dir / "paris-tiny-smoke"
    snapshot_dir.mkdir(parents=True)
    (snapshot_dir / "manifest.json").write_text(
        json.dumps({"snapshot_id": "manifest-snap-111"}), encoding="utf-8"
    )

    run_dir = tmp_path / "runs" / "20261223T000000Z-spacenet2-unet-smoke"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "run_id": "20261223T000000Z-spacenet2-unet-smoke",
                "experiment": "spacenet2-unet-smoke",
                "dataset_snapshot_id": "different-snap-999",
                "git_revision": "deadbeef1234",
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "best_model.json").write_text(
        json.dumps({"epoch": 1, "validation": {"iou": 0.5}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Snapshot mismatch"):
        evaluate_test_workflow(
            "spacenet2-unet-smoke",
            run_ref=str(run_dir),
            prepared_dir=prepared_dir,
        )


def test_modal_evaluate_remote_rejects_snapshot_id_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject remote Modal evaluation when Volume manifest and run.json snapshot IDs differ."""
    import workflows.backends.modal as modal_module

    volume_root = tmp_path / "mnt" / "canopy"
    manifest_dir = volume_root / "datasets" / "paris-full-1km"
    manifest_dir.mkdir(parents=True)
    (manifest_dir / "manifest.json").write_text(
        json.dumps({"snapshot_id": "full-snap-111"}), encoding="utf-8"
    )
    run_dir = volume_root / "runs" / "inv-1" / "pilot-run"
    run_dir.mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps({"dataset_snapshot_id": "pilot-snap-222"}), encoding="utf-8"
    )

    monkeypatch.setattr(modal_module, "VOLUME_ROOT", volume_root)
    with pytest.raises(ValueError, match="Modal evaluation snapshot mismatch"):
        modal_module.evaluate_remote.local(
            "datasets/paris-full-1km/manifest.json",
            "runs/inv-1/pilot-run",
            EvaluationSplit.TEST.value,
        )


def test_modal_evaluate_remote_cross_snapshot_preserves_original_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Write cross-snapshot Modal evaluations into a snapshot-scoped subdirectory."""
    import torch

    import canopy.evaluation.runner as eval_runner
    import canopy.training.engine as train_engine
    import canopy.visualisation.training as vis_training
    import workflows.backends.modal as modal_module

    volume_root = tmp_path / "mnt" / "canopy"
    manifest_dir = volume_root / "datasets" / "all4-1km"
    manifest_dir.mkdir(parents=True)
    target_snapshot = "3dca3c79267c3a810f535305ad0a9adc"
    (manifest_dir / "manifest.json").write_text(
        json.dumps({"snapshot_id": target_snapshot}), encoding="utf-8"
    )
    run_dir = volume_root / "runs" / "inv-1" / "paris-run"
    original_eval = run_dir / "evaluation" / "test"
    original_eval.mkdir(parents=True)
    (original_eval / "metrics.json").write_text(
        json.dumps({"preserved": True}), encoding="utf-8"
    )
    (run_dir / "run.json").write_text(
        json.dumps({"dataset_snapshot_id": "a8145f16dfbe754a"}), encoding="utf-8"
    )
    (run_dir / "best_model.pt").write_bytes(b"stub")

    monkeypatch.setattr(modal_module, "VOLUME_ROOT", volume_root)
    monkeypatch.setattr(modal_module.VOLUME, "commit", lambda: None)
    monkeypatch.setattr(train_engine, "resolve_device", lambda _: torch.device("cpu"))
    monkeypatch.setattr(
        eval_runner,
        "evaluate_checkpoint",
        lambda *args, **kwargs: ({"dataset_snapshot_id": target_snapshot}, []),
    )
    monkeypatch.setattr(
        vis_training, "render_prediction_gallery", lambda *args, **kwargs: []
    )

    rel_report = modal_module.evaluate_remote.local(
        "datasets/all4-1km/manifest.json",
        "runs/inv-1/paris-run",
        EvaluationSplit.TEST.value,
        allow_cross_snapshot=True,
    )
    assert rel_report == (
        f"runs/inv-1/paris-run/evaluation/cross-snapshot-{target_snapshot[:12]}/test/metrics.json"
    )
    assert json.loads((original_eval / "metrics.json").read_text(encoding="utf-8")) == {
        "preserved": True
    }
    assert (volume_root / rel_report).is_file()


def test_modal_backend_rejects_mismatched_volume_name_for_remote_workers(
    tmp_path: Path,
) -> None:
    """Reject remote Modal invocations when volume_name does not match mounted Volume."""
    backend = ModalBackend(runs_dir=tmp_path / "runs", volume_name="other-volume")
    config_path = (
        PROJECT_ROOT / "configs" / "experiments" / "spacenet2-unet-baseline.toml"
    )
    with pytest.raises(ValueError, match="Remote Modal workers are bound to volume"):
        backend.run_detached_pipeline(
            dataset_name="paris-full-1km",
            aois=(SpaceNetAOI.PARIS,),
            config_path=config_path,
            raw_source=RawDataSource.SPACENET_S3,
            block_size_m=1000.0,
            validation_fraction=0.15,
            test_fraction=0.15,
            seed=42,
            max_tiles=None,
            reuse_existing=True,
        )
