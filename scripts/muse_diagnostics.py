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

"""Remove only Muse's obsolete SpringBone iteration strings during a 2.0 upgrade."""

import argparse
from pathlib import Path
import re


def migrate(directory, apply):
    updates = {}
    for name in ("Renderer.swift", "PhysicsQualityManager.swift"):
        source = directory / name
        if not source.is_file():
            raise SystemExit(f"Missing Muse source {source}")
        text = source.read_text()
        result = re.sub(r', \\\((?:currentQuality|quality)\.constraintIterations\) iterations', '', text)
        if ".constraintIterations" in result:
            raise SystemExit(f"Review remaining constraintIterations usage in {source} before upgrading.")
        if result != text:
            updates[source] = result
            print(f"  {source} will drop obsolete iteration diagnostics")
    if apply:
        for source, result in updates.items():
            source.write_text(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    migrate(args.directory, args.apply)
