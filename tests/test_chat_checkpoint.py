"""Chat-training checkpoints: crash-safe saves, resume picks the right snapshot, fresh runs set old ones aside."""

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.services import chat_finetune as ft


class FakeModel:
    def __init__(self, tag: str):
        self.tag = tag

    def save_pretrained(self, path: str) -> None:
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "adapter_config.json").write_text("{}")
        (Path(path) / "adapter_model.safetensors").write_text(self.tag)


def step_of(d: Path) -> int:
    return int((d / "step.txt").read_text())


class TestCheckpoint(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.ckpt, self.tmp, self.prev = (self.dir / n for n in ("checkpoint", "checkpoint.tmp", "checkpoint.prev"))

    def test_saves_swap_in_and_resume_finds_the_latest(self):
        ft.save_checkpoint(FakeModel("a"), self.ckpt, 100)  # first save: no old checkpoint to remove
        ft.save_checkpoint(FakeModel("a"), self.ckpt, 200)
        self.assertFalse(self.tmp.exists())
        self.assertEqual(step_of(ft.checkpoint_to_resume(self.ckpt)), 200)

    def test_locked_old_checkpoint_neither_stops_training_nor_loses_the_new_save(self):
        ft.save_checkpoint(FakeModel("a"), self.ckpt, 100)
        real = shutil.rmtree

        def locked(path, *a, **k):
            if Path(path) == self.ckpt:
                raise PermissionError("locked by OneDrive")
            return real(path, *a, **k)

        with mock.patch.object(ft.shutil, "rmtree", locked):
            ft.save_checkpoint(FakeModel("a"), self.ckpt, 200)  # must not raise
        found = ft.checkpoint_to_resume(self.ckpt)
        self.assertEqual(step_of(found), 200)
        self.assertEqual(found, self.ckpt)  # promoted out of .tmp

    def test_half_deleted_checkpoint_is_skipped_for_the_complete_tmp(self):
        ft.save_checkpoint(FakeModel("a"), self.ckpt, 100)
        FakeModel("a").save_pretrained(str(self.tmp))
        (self.tmp / "step.txt").write_text("200")
        (self.ckpt / "adapter_model.safetensors").unlink()  # cut short mid-delete
        self.assertEqual(step_of(ft.checkpoint_to_resume(self.ckpt)), 200)

    def test_save_cut_short_before_step_txt_is_never_resumed(self):
        ft.save_checkpoint(FakeModel("a"), self.ckpt, 100)
        FakeModel("a").save_pretrained(str(self.tmp))  # shutdown before step.txt was written
        self.assertEqual(step_of(ft.checkpoint_to_resume(self.ckpt)), 100)

    def test_fresh_run_sets_old_snapshots_aside_and_never_resumes_them(self):
        ft.save_checkpoint(FakeModel("old"), self.ckpt, 500)
        FakeModel("older").save_pretrained(str(self.tmp))
        (self.tmp / "step.txt").write_text("300")
        ft.set_aside_checkpoints(self.ckpt)
        self.assertFalse(self.ckpt.exists())
        self.assertFalse(self.tmp.exists())
        self.assertEqual(step_of(self.prev), 500)  # a mistaken fresh run can be undone
        with self.assertRaises(SystemExit):
            ft.checkpoint_to_resume(self.ckpt)


if __name__ == "__main__":
    unittest.main()
