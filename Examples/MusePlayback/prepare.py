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


"""Stage a disposable AvatarMuse build with the local renderer and its pinned MuseCore."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def local_package(project, name, path):
    label = f'XCRemoteSwiftPackageReference "{name}"'
    pattern = re.escape(label) + r' \*/ = \{\s*isa = XCRemoteSwiftPackageReference;.*?\n\t\t\};'
    replacement = f'{label} */ = {{\n\t\t\tisa = XCLocalSwiftPackageReference;\n\t\t\trelativePath = "{path}";\n\t\t}};'
    project, count = re.subn(pattern, lambda _: replacement, project, flags=re.S)
    if count != 1:
        raise ValueError(f"Expected one remote {name} reference in AvatarMuse")
    return project.replace(label, f'XCLocalSwiftPackageReference "{name}"')


def stage(muse, packages, output):
    here = Path(__file__).resolve().parent
    sdk = here.parents[1]
    app = output / "AvatarMuse.xcodeproj"
    for name in ("AvatarMuse.xcodeproj", "Config", "Muse", "MuseAssetPack", "Packages"):
        shutil.copytree(muse / name, output / name, ignore=shutil.ignore_patterns(".build", "xcuserdata", ".git"))
    for name in ("meadow.jpeg", "Resources"):
        (output / name).symlink_to((muse / name).resolve())

    resolved = app / "project.xcworkspace/xcshareddata/swiftpm/Package.resolved"
    pins = json.loads(resolved.read_text())["pins"]
    revision = next(p["state"]["revision"] for p in pins if p["identity"] == "musecore")
    core = packages / "checkouts/MuseCore"
    if subprocess.check_output(["git", "-C", core, "rev-parse", "HEAD"], text=True).strip() != revision:
        raise ValueError("Resolve the Muse project first. Its cached MuseCore revision differs from Package.resolved.")
    shutil.copytree(core, output / "MuseCore", ignore=shutil.ignore_patterns(".git", ".build"))
    manifest = output / "MuseCore/Package.swift"
    text, count = re.subn(r'\.package\(url: "https://github.com/arkavo-org/VRMMetalKit(?:\.git)?", exact: "[^"]+"\)',
                          '.package(path: "../VRMMetalKit")', manifest.read_text())
    if count != 1:
        raise ValueError("Expected one exact VRMMetalKit dependency in MuseCore")
    manifest.chmod(0o644)
    manifest.write_text(text)
    (output / "VRMMetalKit").symlink_to(sdk)
    pbx = app / "project.pbxproj"
    project = pbx.read_text()
    for name in ("MuseCore", "VRMMetalKit"):
        project = local_package(project, name, name)
    # Isolate the sandbox and exclude the asset-pack extension and its app group.
    project = project.replace("com.arkavo.AvatarMuse", "com.arkavo.VMKMusePlayback")
    project = re.sub(r"(?m)^\s*(?:CODE_SIGN_ENTITLEMENTS|INFOPLIST_KEY_UIMainStoryboardFile) = .*?;$", "", project)
    project = re.sub(r"(?m)^\s*[A-F0-9]+ /\* Embed ExtensionKit Extensions \*/,\s*$", "", project)
    dependency = re.search(r'([A-F0-9]+) /\* PBXTargetDependency \*/ = \{[^}]*target = [A-F0-9]+ /\* MuseAssetPack \*/;', project)
    if dependency:
        project = project.replace(dependency[1] + " /* PBXTargetDependency */,", "")
    if "PRODUCT_BUNDLE_IDENTIFIER = com.arkavo.VMKMusePlayback;" not in project:
        raise ValueError("Cannot verify the isolated playback bundle identifier")
    pbx.write_text(project)
    subprocess.run([sys.executable, sdk / "scripts/muse_diagnostics.py", output / "Muse", "--apply"],
                   stdout=sys.stderr, check=True)
    source = output / "Muse/PhysicsQualityManager.swift"
    with source.open("a") as f:
        f.write("""
extension PhysicsQualityManager {
    func simulate(_ state: ProcessInfo.ThermalState, lowPower: Bool) {
        thermalState = state
        isLowPowerModeEnabled = lowPower
        updateEffectiveQuality()
    }
}
""")
    shutil.copyfile(here / "PlaybackScene.swift", output / "Muse/SceneDelegate.swift")
    delegate = output / "Muse/AppDelegate.swift"
    delegate.write_text(delegate.read_text().replace('configuration.storyboard = UIStoryboard(name: "Main", bundle: nil)',
                                                     'configuration.storyboard = nil'))
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("muse", type=Path)
    parser.add_argument("packages", type=Path, help="SourcePackages directory of a resolved Muse build")
    args = parser.parse_args()
    stage(args.muse, args.packages, Path(tempfile.mkdtemp(prefix="vmk-muse-")))
