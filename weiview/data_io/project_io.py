"""Qt-free project bundle writing."""

from contextlib import contextmanager
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import tempfile
from dataclasses import dataclass
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from weiview.data_io import data


@dataclass(frozen=True)
class ArchivedVolumeArrays:
    path: Path
    prefix: str


def _write_objects(path, arrays):
    retained = {key: value for key, value in arrays.items() if isinstance(value, ArchivedVolumeArrays)}
    with path.open('wb') as stream:
        np.savez_compressed(stream, **{key: value for key, value in arrays.items() if key not in retained})
    if not retained:
        return
    # Keep unopened volumes in the new bundle with bounded memory, even on Save As.
    with ZipFile(path, 'a', compression=ZIP_DEFLATED) as output:
        for prefix, reference in retained.items():
            with ZipFile(reference.path) as previous:
                members = [name for name in previous.namelist() if name.startswith(reference.prefix)]
                if reference.prefix + 'pixels.npy' not in members:
                    raise ValueError('项目缺少后台体积的像素快照。')
                for name in members:
                    target = prefix + name[len(reference.prefix):]
                    with previous.open(name) as source, output.open(target, 'w', force_zip64=True) as destination:
                        shutil.copyfileobj(source, destination, length=1024 * 1024)


def read_document_kind(path):
    """Identify a saved Weiview project or FLIM settings by its JSON fields."""
    try:
        payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError('JSON 文件无法读取，请检查文件是否完整。') from error
    if isinstance(payload, dict):
        if payload.get('format') in ('weiview-scalar-paths-1', 'weiview-scalar-paths-2'):
            return 'flim'
        if isinstance(payload.get('dataset'), str) and isinstance(payload.get('state'), dict):
            return 'project'
    raise ValueError('请选择维观项目或 FLIM 显示设置文件。普通图像的 JSON 元数据会在打开图像时自动读取。')


def check_output_sidecar(path, field, value):
    """Allow an existing parameter file to be replaced only for the same output kind."""
    if not (path.exists() or path.is_symlink()):
        return
    try:
        existing = json.loads(path.read_text(encoding='utf-8'))
    except ValueError:
        existing = None
    if not isinstance(existing, dict) or existing.get(field) != value:
        raise FileExistsError(f'参数路径已有其他文件，请选择另一输出名称：{path}')


@contextmanager
def staged_file_bundle(destinations, *, prefix):
    """Stage files beside their destinations and restore the old files on failure."""
    stage_root = destinations[0].parent / "temp"
    stage_root.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=prefix, dir=stage_root))
    pending = stage / "new"
    backups = {}
    installed = set()
    cleanup = True
    try:
        # Keep staged files separate from previous-* backups: custom basenames
        # can otherwise coincide with another member's backup filename.
        pending.mkdir()
        yield pending
        for destination in destinations:
            if destination.is_dir():
                raise IsADirectoryError(f'保存目标是文件夹：{destination}')
        cleanup = False  # An unhandled interruption must not discard backups.
        for destination in destinations:
            if destination.exists() or destination.is_symlink():
                backup = stage / ("previous-" + destination.name)
                os.replace(destination, backup)
                backups[destination] = backup
            os.replace(pending / destination.name, destination)
            installed.add(destination)
    except Exception as error:
        rollback_errors = []
        for destination in reversed(destinations):
            try:
                if destination in backups:
                    os.replace(backups[destination], destination)
                elif destination in installed:
                    destination.unlink()
            except Exception as rollback_error:
                rollback_errors.append(f"{destination.name}: {rollback_error}")
        cleanup = not rollback_errors
        if rollback_errors:
            raise OSError(
                f'保存失败（{error}），部分文件未能恢复。'
                f'可恢复的文件保留在 {stage.resolve()}。' + '。'.join(rollback_errors)
            ) from error
        raise
    else:
        cleanup = True
    finally:
        if cleanup:
            shutil.rmtree(stage, ignore_errors=True)


def write_project_bundle(path, dataset, state, arrays, *, objects_name=None):
    """Stage the project and publish objects, pixels and JSON in that order."""
    target = Path(path)
    if objects_name is None:
        objects = target.with_suffix(".objects.npz")
    else:
        name = os.fspath(objects_name)
        if (not isinstance(name, str) or name in ("", ".", "..")
                or "/" in name or "\\" in name or PureWindowsPath(name).drive):
            raise ValueError("objects_name must be one relative basename")
        objects = target.parent / name
    snapshot = target.with_suffix(target.suffix + ".npz")
    destinations = (objects, snapshot, target)
    normalized = {os.path.normcase(os.path.abspath(p)) for p in destinations}
    if len(normalized) != len(destinations):
        raise ValueError("Project, snapshot and objects destinations must be distinct")
    saved_state = dict(state, objects_file=objects.name)
    with staged_file_bundle(destinations, prefix='project-save-') as pending:
        _write_objects(pending / objects.name, arrays)
        # Keep the basename so the JSON uses the final relative snapshot path.
        data.save_project(pending / target.name, dataset, saved_state)
    return path
