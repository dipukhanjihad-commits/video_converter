"""Single-instance lock tests.

The lock is what stops two copies of the app from encoding the same folder at
once (which would overwrite each other's output). It is tested directly here --
driving it through ``main()`` would block on a modal Qt dialog in CI.
"""

from __future__ import annotations

import os

import pytest

from core import paths as paths_mod
from core.paths import (
    _pid_alive,
    release_instance_lock,
    single_instance_lock,
)


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    """Keep the real %APPDATA% lock file out of the test."""
    monkeypatch.setattr(paths_mod, "app_data_dir", lambda: tmp_path)
    yield


def _lock_file(tmp_path):
    return tmp_path / f"{paths_mod.APP_DIRNAME}.lock"


def test_first_instance_acquires(tmp_path):
    assert single_instance_lock() is True
    assert _lock_file(tmp_path).read_text(encoding="utf-8") == str(os.getpid())


def test_second_instance_is_refused_while_alive(tmp_path):
    assert single_instance_lock() is True
    # Same process is "alive", so a second acquire must fail.
    assert single_instance_lock() is False


def test_stale_lock_from_dead_pid_is_reclaimed(tmp_path):
    _lock_file(tmp_path).write_text("999999", encoding="utf-8")
    assert _pid_alive(999999) is False
    assert single_instance_lock() is True
    assert _lock_file(tmp_path).read_text(encoding="utf-8") == str(os.getpid())


def test_release_only_removes_our_own_lock(tmp_path):
    assert single_instance_lock() is True
    release_instance_lock()
    assert not _lock_file(tmp_path).exists()


def test_release_leaves_foreign_lock_alone(tmp_path):
    _lock_file(tmp_path).write_text("123456", encoding="utf-8")
    release_instance_lock()
    assert _lock_file(tmp_path).exists()


def test_garbage_lock_file_does_not_block_startup(tmp_path):
    _lock_file(tmp_path).write_text("not a pid", encoding="utf-8")
    assert single_instance_lock() is True


def test_current_pid_is_alive():
    assert _pid_alive(os.getpid()) is True


def test_absurd_pid_is_not_alive():
    assert _pid_alive(0) is False
    assert _pid_alive(-5) is False
    assert _pid_alive(10**12) is False
