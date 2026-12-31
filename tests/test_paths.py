"""Filesystem helper tests: naming, scanning, atomicity and disk-space checks."""

from __future__ import annotations

import os

import pytest

from core.paths import (
    atomic_copy_and_replace,
    atomic_move,
    ensure_space,
    file_signature,
    free_space,
    iter_temp_files,
    list_video_files,
    open_in_file_manager,
    planned_output_path,
    remove_quietly,
    unique_path,
)


class TestUniquePath:
    def test_unused_path_is_returned_as_is(self, tmp_path):
        target = tmp_path / "out.mp4"
        assert unique_path(target) == target

    def test_existing_path_gets_a_number(self, tmp_path):
        target = tmp_path / "out.mp4"
        target.write_bytes(b"x")
        assert unique_path(target).name == "out (2).mp4"
        unique_path(target).write_bytes(b"y")
        assert unique_path(target).name == "out (3).mp4"

    def test_label_is_inserted_before_the_extension(self, tmp_path):
        assert unique_path(tmp_path / "out.mp4", "backup").name == "out backup.mp4"


class TestScanning:
    def test_list_video_files_filters_extensions(self, tmp_path):
        (tmp_path / "a.mp4").write_bytes(b"1")
        (tmp_path / "b.MKV").write_bytes(b"2")
        (tmp_path / "notes.txt").write_text("x")
        found = list_video_files(tmp_path)
        assert [os.path.basename(p) for p in found] == ["a.mp4", "b.MKV"]

    def test_recursive_skips_backup_folder(self, tmp_path):
        sub = tmp_path / "sub"
        sub.mkdir()
        (sub / "c.mov").write_bytes(b"1")
        backups = tmp_path / "_compressor_backups"
        backups.mkdir()
        (backups / "old.mp4").write_bytes(b"1")
        assert len(list_video_files(tmp_path, recursive=False)) == 0
        recursive = list_video_files(tmp_path, recursive=True)
        assert len(recursive) == 1
        assert recursive[0].endswith("c.mov")

    def test_missing_folder_raises(self, tmp_path):
        with pytest.raises(NotADirectoryError):
            list_video_files(tmp_path / "nope")


class TestAtomicity:
    def test_atomic_move_same_volume(self, tmp_path):
        src = tmp_path / "a.bin"
        src.write_bytes(b"hello")
        dst = tmp_path / "b.bin"
        atomic_move(src, dst)
        assert dst.read_bytes() == b"hello"
        assert not src.exists()

    def test_atomic_replace_restores_original_on_failure(self, tmp_path, monkeypatch):
        original = tmp_path / "keep.mp4"
        original.write_bytes(b"ORIGINAL")
        new = tmp_path / "new.mp4"
        new.write_bytes(b"NEW")

        import core.paths as paths_mod

        real_move = paths_mod.atomic_move
        calls = {"n": 0}

        def flaky(src, dst):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("disk died")
            return real_move(src, dst)

        monkeypatch.setattr(paths_mod, "atomic_move", flaky)
        with pytest.raises(OSError):
            atomic_copy_and_replace(new, original)
        assert original.read_bytes() == b"ORIGINAL"

    def test_atomic_replace_succeeds(self, tmp_path):
        original = tmp_path / "keep.mp4"
        original.write_bytes(b"OLD")
        new = tmp_path / "new.mp4"
        new.write_bytes(b"NEW")
        atomic_copy_and_replace(new, original)
        assert original.read_bytes() == b"NEW"
        assert not (tmp_path / "keep.mp4.orig.bak").exists()


class TestSignatures:
    def test_same_content_same_signature(self, tmp_path):
        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        a.write_bytes(b"z" * 1000)
        b.write_bytes(b"z" * 1000)
        assert file_signature(a) == file_signature(b)

    def test_size_change_changes_signature(self, tmp_path):
        a = tmp_path / "a.bin"
        a.write_bytes(b"z" * 1000)
        first = file_signature(a)
        a.write_bytes(b"z" * 1001)
        assert file_signature(a) != first


class TestSpace:
    def test_free_space_positive(self, tmp_path):
        assert free_space(tmp_path) > 0

    def test_ensure_space_passes_for_tiny_need(self, tmp_path):
        ok, msg = ensure_space(tmp_path, 1)
        assert ok and msg == ""

    def test_ensure_space_fails_for_absurd_need(self, tmp_path):
        ok, msg = ensure_space(tmp_path, 10**18)
        assert not ok and "free space" in msg

    def test_ensure_space_on_missing_parent_uses_ancestor(self, tmp_path):
        ok, _ = ensure_space(tmp_path / "not" / "yet", 1)
        assert ok


class TestTempCleanup:
    def test_only_partial_files_are_reported(self, tmp_path):
        (tmp_path / "movie.compressing.mp4").write_bytes(b"x")
        (tmp_path / "movie.mp4.part").write_bytes(b"x")
        (tmp_path / "movie.mp4").write_bytes(b"x")
        names = {p.name for p in iter_temp_files(tmp_path)}
        assert names == {"movie.compressing.mp4", "movie.mp4.part"}

    def test_remove_quietly_ignores_missing(self, tmp_path):
        remove_quietly(tmp_path / "missing")  # must not raise
        remove_quietly("")


class TestOutputNaming:
    def test_planned_output_next_to_source(self):
        from core.models import AppSettings

        s = AppSettings()
        out = planned_output_path("C:/v/clip.mkv", s, "Convert")
        assert out.name == "clip_converted.mkv"
        assert out.parent.name == "v"

    def test_planned_output_respects_output_dir(self, tmp_path):
        from core.models import AppSettings

        s = AppSettings(output_dir=str(tmp_path))
        assert planned_output_path("C:/v/clip.mp4", s, "Convert").parent == tmp_path

    def test_replace_targets_the_source(self):
        from core.models import AppSettings

        out = planned_output_path("C:/v/clip.mp4", AppSettings(), "Replace")
        assert out.name == "clip.mp4"


def test_open_in_file_manager_missing_returns_false(tmp_path):
    assert open_in_file_manager(tmp_path / "nope") is False
