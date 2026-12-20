#
# Copyright 2026 Arkavo
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

"""Exercise both pinning stages with local Git tags and no package downloads."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


def manifest(version):
    return f'.package(url: "https://github.com/arkavo-org/VRMMetalKit", exact: "{version}"),\n'


def project(vmk, muse):
    return f'''/* XCRemoteSwiftPackageReference "VRMMetalKit" */ = {{
    requirement = {{ kind = exactVersion; version = "{vmk}"; }};
}};
/* XCRemoteSwiftPackageReference "MuseCore" */ = {{
    requirement = {{ kind = exactVersion; version = {muse}; }};
}};
'''


def tagged_repo(path, version):
    def git(*args):
        subprocess.run(["git", "-C", path, *args], check=True)

    git("init", "--quiet")
    git("add", ".")
    git("-c", "user.name=Test", "-c", "user.email=test@example.org",
        "commit", "--quiet", "--no-gpg-sign", "-m", "Release")
    git("tag", version)
    git("remote", "add", "origin", str(path))


class ConsumerPinsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "Projects with spaces"
        self.script = self.root / "VRMMetalKit/scripts/sync_consumer_pins.sh"
        self.script.parent.mkdir(parents=True)
        shutil.copy(Path(__file__).with_name(self.script.name), self.script)
        shutil.copy(Path(__file__).with_name("muse_diagnostics.py"), self.script.parent)
        tagged_repo(self.root / "VRMMetalKit", "2.0.0-beta.12")

        self.packages = [self.root / name / "Package.swift" for name in
                         ("MuseCore", "GameOfMods/SynthNPCKit", "VRMAuthorKit")]
        for path in self.packages:
            path.parent.mkdir(parents=True)
            path.write_text(manifest("2.0.0-beta.11"))
        self.project = self.root / "GameOfMods/GameOfMods.xcodeproj/project.pbxproj"
        self.project.parent.mkdir(parents=True)
        self.project.write_text(project("2.0.0-beta.7", "0.47.0"))

        for tool in ("swift", "xcodebuild"):
            stub = self.root / tool
            stub.write_text("#!/bin/sh\nexit 0\n")
            stub.chmod(0o755)

    def sync(self, *args):
        env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"])
        return subprocess.run(["bash", self.script, "2.0.0-beta.12", *args],
                              env=env, capture_output=True, text=True)

    def test_prerelease_rollout(self):
        dry = self.sync("--dry-run")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        for path in self.packages:
            self.assertIn(str(path), dry.stdout)
            self.assertEqual(path.read_text(), manifest("2.0.0-beta.11"))

        stage_one = self.sync()
        self.assertEqual(stage_one.returncode, 0, stage_one.stderr)
        for path in self.packages:
            self.assertEqual(path.read_text(), manifest("2.0.0-beta.12"))
        self.assertEqual(self.project.read_text(), project("2.0.0-beta.7", "0.47.0"))

        tagged_repo(self.root / "MuseCore", "0.49.0")
        stage_two = self.sync("--musecore", "0.49.0")
        self.assertEqual(stage_two.returncode, 0, stage_two.stderr)
        self.assertEqual(self.project.read_text(), project("2.0.0-beta.12", "0.49.0"))

    def test_muse_requires_matching_release_and_migrates_only_diagnostics(self):
        self.assertNotEqual(self.sync("--muse").returncode, 0)
        self.packages[0].write_text(manifest("2.0.0-beta.12"))
        tagged_repo(self.root / "MuseCore", "0.49.0")
        app = self.root / "Muse/AvatarMuse.xcodeproj/project.pbxproj"
        app.parent.mkdir(parents=True)
        app.write_text(project("2.0.0-beta.7", "0.48.0"))
        source = self.root / "Muse/Muse"
        source.mkdir()
        renderer = source / "Renderer.swift"
        manager = source / "PhysicsQualityManager.swift"
        renderer.write_text(r'print("Hz, \(quality.constraintIterations) iterations")')
        manager.write_text("let iterations = currentQuality.constraintIterations")
        args = ("--musecore", "0.49.0", "--muse")
        self.assertNotEqual(self.sync(*args).returncode, 0)
        self.assertEqual(self.packages[1].read_text(), manifest("2.0.0-beta.11"))
        manager.write_text(r'Settings: Hz, \(currentQuality.constraintIterations) iterations')
        dry = self.sync(*args, "--dry-run")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("constraintIterations", renderer.read_text())
        self.assertEqual(app.read_text(), project("2.0.0-beta.7", "0.48.0"))
        for _ in range(2):
            result = self.sync(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(app.read_text(), project("2.0.0-beta.12", "0.49.0"))
            self.assertEqual(renderer.read_text(), 'print("Hz")')
            self.assertEqual(manager.read_text(), "Settings: Hz")

    def test_mismatched_musecore_release_aborts_before_any_edit(self):
        tagged_repo(self.root / "MuseCore", "0.49.0")
        result = self.sync("--musecore", "0.49.0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("2.0.0-beta.11", result.stderr)
        for path in self.packages:
            self.assertEqual(path.read_text(), manifest("2.0.0-beta.11"))
        self.assertEqual(self.project.read_text(), project("2.0.0-beta.7", "0.47.0"))


if __name__ == "__main__":
    unittest.main()
