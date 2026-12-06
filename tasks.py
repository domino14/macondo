# A binary builder for Macondo

import os

from invoke import task

# The explainer's prompts are compiled into the shell.
EXTRAS = "./data ./scripts/lua"


def _go_build(c, out, pkg, gitflags, goos, goarch):
    # Pure Go: the searches and the value nets run in the engine.
    env = {"GOOS": goos, "GOARCH": goarch, "CGO_ENABLED": "0"}
    c.run(f"go build -o {out} {gitflags} {pkg}", env=env)


def _frontend(c):
    # The app's frontend, which the app embeds: built once for each target.
    c.run("cd gui/frontend && npm ci && npm run build")


def _gui_build(c, out, goos, goarch, tag):
    # The app (gui/, its own module): with cgo where the web view needs it
    # (macOS, Linux's GTK and WebKitGTK), as a windowed program on Windows.
    ldflags = f"-X main.GitVersion={tag}"
    if goos == "windows":
        ldflags += " -H windowsgui"
    env = {"GOOS": goos, "GOARCH": goarch, "CGO_ENABLED": "0" if goos == "windows" else "1"}
    c.run(f'cd gui && go build -trimpath -tags production -ldflags "{ldflags}" -o {os.path.abspath(out)} .', env=env)


def _mac_bundle(c, binary, tag):
    # Macondo.app: the app with its Info.plist and icon, signed ad hoc (an
    # Apple silicon Mac runs nothing unsigned; a notarized signature needs
    # an Apple developer account).
    c.run("rm -rf Macondo.app && mkdir -p Macondo.app/Contents/MacOS Macondo.app/Contents/Resources")
    os.replace(binary, "Macondo.app/Contents/MacOS/macondo-gui")
    with open("gui/build/darwin/Info.plist") as f:
        plist = f.read().replace("@VERSION@", tag.lstrip("v"))
    with open("Macondo.app/Contents/Info.plist", "w") as f:
        f.write(plist)
    c.run("cp gui/build/darwin/icon.icns Macondo.app/Contents/Resources/icon.icns")
    c.run("codesign --force --deep --sign - Macondo.app")


def _zig_build(c, out, target, cpu=None, version=None):
    # The engine (macondo-zig), cross-compiled. x86-64 builds assume
    # x86-64-v2 (SSE4.2, POPCNT: any CPU since about 2009); Linux builds
    # link glibc (2.28 and later) so the engine can load ONNX Runtime.
    flags = f"-Doptimize=ReleaseFast -Dtarget={target}"
    if cpu:
        flags += f" -Dcpu={cpu}"
    if version:
        # The engine names itself by the release's tag.
        flags += f" -Dversion={version}"
    prefix = os.path.abspath(f"zig-release-{target}")
    c.run(f"cd zigcore && zig build {flags} --prefix {prefix}")
    exe = ".exe" if "windows" in target else ""
    os.replace(os.path.join(prefix, "bin", f"macondo-zig{exe}"), out)
    c.run(f"rm -rf {prefix}")


def _start_here(target):
    # The instructions for people who don't use a terminal, as
    # START-HERE.txt (CRLF line endings on Windows).
    with open(f"release/START-HERE-{target}.txt") as f:
        text = f.read()
    newline = "\r\n" if target == "windows" else "\n"
    with open("START-HERE.txt", "w", newline=newline) as f:
        f.write(text)


@task(help={"target": "mac, linux or windows: the platform of the machine running the build"})
def build(c, target):
    # A tag on release builds; a commit hash on test runs.
    tag = c.run("git describe --tags --always", hide=True).stdout.strip()
    print("Tag was", tag)

    gitflags = f'-ldflags "-X main.GitVersion={tag}"'
    if target not in ("mac", "linux", "windows"):
        raise ValueError(f"unknown target {target!r}: mac, linux or windows")
    _start_here(target)

    _frontend(c)
    if target == "mac":
        # Universal executables: both architectures, joined by lipo.
        _go_build(c, "macondo-amd64", "./cmd/shell", gitflags, "darwin", "amd64")
        _go_build(c, "macondo-arm64", "./cmd/shell", gitflags, "darwin", "arm64")
        c.run("lipo -create -output macondo macondo-amd64 macondo-arm64")
        _zig_build(c, "macondo-zig-amd64", "x86_64-macos", "x86_64_v2", version=tag)
        _zig_build(c, "macondo-zig-arm64", "aarch64-macos", version=tag)
        c.run("lipo -create -output macondo-zig macondo-zig-amd64 macondo-zig-arm64")
        _gui_build(c, "macondo-gui-amd64", "darwin", "amd64", tag)
        _gui_build(c, "macondo-gui-arm64", "darwin", "arm64", tag)
        c.run("lipo -create -output macondo-gui macondo-gui-amd64 macondo-gui-arm64")
        _mac_bundle(c, "macondo-gui", tag)
        c.run(f"zip -r -y macondo-{tag}-osx-universal.zip ./START-HERE.txt ./Macondo.app ./macondo ./macondo-zig {EXTRAS}")
        c.run("rm -rf Macondo.app macondo macondo-amd64 macondo-arm64 macondo-zig macondo-zig-amd64 macondo-zig-arm64 macondo-gui-amd64 macondo-gui-arm64")
    elif target == "linux":
        _go_build(c, "macondo", "./cmd/shell", gitflags, "linux", "amd64")
        _zig_build(c, "macondo-zig", "x86_64-linux-gnu.2.28", "x86_64_v2", version=tag)
        _gui_build(c, "macondo-gui", "linux", "amd64", tag)
        c.run(f"zip -r macondo-{tag}-linux-x86_64.zip ./START-HERE.txt ./macondo-gui ./macondo ./macondo-zig {EXTRAS}")
        c.run("rm -f macondo macondo-zig macondo-gui")
    else:
        _go_build(c, "macondo.exe", "./cmd/shell", gitflags, "windows", "amd64")
        _zig_build(c, "macondo-zig.exe", "x86_64-windows", "x86_64_v2", version=tag)
        _gui_build(c, "macondo-gui.exe", "windows", "amd64", tag)
        # No zip on Windows runners; 7-Zip is preinstalled.
        c.run(f"7z a -tzip macondo-{tag}-win64.zip START-HERE.txt macondo-gui.exe macondo.exe macondo-zig.exe data scripts\\lua")
        for f in ("macondo.exe", "macondo-zig.exe", "macondo-gui.exe"):
            os.remove(f)
    os.remove("START-HERE.txt")
