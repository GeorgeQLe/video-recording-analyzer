import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import transcribe as app


class PipelineTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("bash"), "needs Bash")
    def test_launcher_resolves_relative_and_absolute_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td).resolve()
            project = root / "project with spaces"
            (project / "venv/bin").mkdir(parents=True)
            launcher = project / "transcribe"
            shutil.copyfile(Path(app.__file__).with_name("transcribe"), launcher)
            (project / "env.sh").write_text("export LAUNCHER_FIXTURE=loaded\n")
            python = project / "venv/bin/python"
            python.write_text(
                "#!/bin/sh\nprintf '%s\\n' \"$LAUNCHER_FIXTURE\" \"$@\"\n"
            )
            python.chmod(0o755)
            (root / "links").mkdir()
            (root / "links/actual").symlink_to(launcher)
            (root / "bin").mkdir()
            (root / "bin/analyze").symlink_to("../links/actual")
            result = subprocess.run(
                ["bash", "bin/analyze", "list", "--root", "my videos"],
                cwd=root, capture_output=True, text=True, check=True,
            )
            self.assertEqual(
                result.stdout.splitlines(),
                ["loaded", str(project / "transcribe.py"), "list", "--root", "my videos"],
            )

    def test_no_findmnt(self):
        with patch.object(app, "run", side_effect=FileNotFoundError):
            self.assertFalse(app.is_slow_mount(Path("example.mp4")))

    def test_ocr_error_is_not_blank_text(self):
        error = subprocess.CompletedProcess([], 1, "", "missing data")
        with (
            patch.object(app, "preprocess_frame"),
            patch.object(app, "run", return_value=error),
            self.assertRaisesRegex(RuntimeError, "missing data"),
        ):
            app.ocr_frame(Path("frame.png"), Path("."))

    def test_batch_continues_and_reports_failure(self):
        args = SimpleNamespace(
            root=".", project=None, file=None, model="tiny", device="cpu"
        )
        with (
            patch.object(app, "collect_videos", return_value=[Path("a"), Path("b")]),
            patch.object(
                app, "process_video", side_effect=[RuntimeError("failed"), None]
            ) as process,
        ):
            with self.assertRaises(SystemExit) as result:
                app.cmd_run(args)
            self.assertEqual(result.exception.code, 1)
            self.assertEqual(process.call_count, 2)

    @unittest.skipUnless(
        shutil.which(app.FFMPEG) and shutil.which(app.FFPROBE), "needs FFmpeg"
    )
    def test_silent_clip_keeps_screen_events_without_loading_whisper(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root / "silent.mp4"
            subprocess.run(
                [
                    app.FFMPEG,
                    "-loglevel",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=white:size=320x180:duration=1",
                    "-c:v",
                    "mpeg4",
                    str(src),
                ],
                check=True,
            )
            args = SimpleNamespace(
                stage=True, scene=0.4, ocr_interval=1, ocr_psm=3, keep_frames=False
            )
            with (
                patch.object(app, "OUTPUT_ROOT", root),
                patch.object(app, "load_model") as load,
                patch.object(app, "ocr_frame", return_value=["Sample screen"]),
            ):
                app.process_video(src, root, args, {})
            load.assert_not_called()
            out = root / "_root/silent"
            self.assertFalse((out / "transcript.srt").read_text().strip())
            self.assertIn("Sample screen", (out / "script.md").read_text())
