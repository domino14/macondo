# A binary builder for Macondo

import datetime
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


# The newest x86-64 level a Linux binary may require: the engine is built
# for x86-64-v2, and nothing else in the release may ask for more.
_ISA_TOO_NEW = ("x86-64-v3", "x86-64-v4")


def _check_isa(c, files):
    # glibc refuses to start a program marked as needing an x86-64 level the
    # CPU lacks ("CPU ISA level is lower than required"). A toolchain can
    # mark it so on its own (Ubuntu 26.04's marked the app x86-64-v3), so
    # the release checks what each binary asks for.
    for f in files:
        notes = c.run(f"readelf -n {f}", hide=True).stdout
        for line in notes.splitlines():
            if "ISA needed" in line and any(v in line for v in _ISA_TOO_NEW):
                raise RuntimeError(f"{f} requires a newer CPU than x86-64-v2: {line.strip()}")
        print(f"{f}: x86-64 level ok")


def _mac_bundle(c, tag):
    # Macondo.app holds all of Macondo: the app (its program, macondo-gui),
    # the shell and the engine beside it in Contents/MacOS, the shipped
    # data and scripts in Contents/Resources. Whole, it runs from wherever
    # macOS puts it: the disk image, or the temporary copy macOS runs a
    # downloaded app from until it is moved. Signed ad hoc, inside out (an
    # Apple silicon Mac runs nothing unsigned; a notarized signature needs
    # an Apple developer account).
    contents = "Macondo.app/Contents"
    c.run(f"rm -rf Macondo.app && mkdir -p {contents}/MacOS {contents}/Resources/scripts")
    for b in ("macondo-gui", "macondo", "macondo-zig"):
        os.replace(b, f"{contents}/MacOS/{b}")
    with open("gui/build/darwin/Info.plist") as f:
        plist = f.read().replace("@VERSION@", tag.lstrip("v")).replace("@YEAR@", str(datetime.date.today().year))
    with open(f"{contents}/Info.plist", "w") as f:
        f.write(plist)
    c.run(f"cp gui/build/darwin/icon.icns {contents}/Resources/icon.icns")
    c.run(f"cp -R data {contents}/Resources/data && cp -R scripts/lua {contents}/Resources/scripts/lua")
    c.run(f"codesign --force --sign - {contents}/MacOS/macondo {contents}/MacOS/macondo-zig")
    c.run("codesign --force --sign - Macondo.app")
    c.run("codesign --verify --deep --strict Macondo.app")


# The zip's macondo: the shell, for the terminal (and for an older
# release's update, which runs the new release's macondo to install it).
MAC_SHELL = """#!/bin/sh
# Macondo's shell, which is in the app: Macondo.app/Contents/MacOS/macondo.
exec "$(dirname "$0")/Macondo.app/Contents/MacOS/macondo" "$@"
"""


def _mac_dmg(c, name):
    # The disk image: the app, a link to Applications to drag it to, and
    # START-HERE.txt. hdiutil is sometimes busy on CI runners: tried again.
    c.run("rm -rf dmg && mkdir dmg && ditto Macondo.app dmg/Macondo.app && ln -s /Applications dmg/Applications && cp START-HERE.txt dmg/")
    c.run(f"for i in 1 2 3; do hdiutil create -volname Macondo -srcfolder dmg -ov -format UDZO {name} && break; sleep 10; done")
    c.run(f"test -f {name} && rm -rf dmg")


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
        _mac_bundle(c, tag)
        with open("macondo", "w") as f:
            f.write(MAC_SHELL)
        os.chmod("macondo", 0o755)
        # The zip (what updates download) and the disk image (what people
        # download): the same app.
        c.run(f"zip -r -y macondo-{tag}-osx-universal.zip ./START-HERE.txt ./Macondo.app ./macondo")
        _mac_dmg(c, f"macondo-{tag}-osx-universal.dmg")
        c.run("rm -rf Macondo.app macondo macondo-amd64 macondo-arm64 macondo-zig-amd64 macondo-zig-arm64 macondo-gui-amd64 macondo-gui-arm64")
    elif target == "linux":
        _go_build(c, "macondo", "./cmd/shell", gitflags, "linux", "amd64")
        _zig_build(c, "macondo-zig", "x86_64-linux-gnu.2.28", "x86_64_v2", version=tag)
        _gui_build(c, "macondo-gui", "linux", "amd64", tag)
        _check_isa(c, ["macondo", "macondo-zig", "macondo-gui"])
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
