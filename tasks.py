# A binary builder for Macondo

import os

from invoke import task

# The explainer's prompts are compiled into the shell.
EXTRAS = "./data ./scripts/lua"


def _go_build(c, out, pkg, gitflags, goos, goarch):
    # Pure Go: the searches and the value nets run in the engine.
    env = {"GOOS": goos, "GOARCH": goarch, "CGO_ENABLED": "0"}
    c.run(f"go build -o {out} {gitflags} {pkg}", env=env)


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

    if target == "mac":
        # Universal executables: both architectures, joined by lipo.
        _go_build(c, "macondo-amd64", "./cmd/shell", gitflags, "darwin", "amd64")
        _go_build(c, "macondo-arm64", "./cmd/shell", gitflags, "darwin", "arm64")
        c.run("lipo -create -output macondo macondo-amd64 macondo-arm64")
        _zig_build(c, "macondo-zig-amd64", "x86_64-macos", "x86_64_v2", version=tag)
        _zig_build(c, "macondo-zig-arm64", "aarch64-macos", version=tag)
        c.run("lipo -create -output macondo-zig macondo-zig-amd64 macondo-zig-arm64")
        c.run(f"zip -r macondo-{tag}-osx-universal.zip ./START-HERE.txt ./macondo ./macondo-zig {EXTRAS}")
        c.run("rm -f macondo macondo-amd64 macondo-arm64 macondo-zig macondo-zig-amd64 macondo-zig-arm64")
    elif target == "linux":
        _go_build(c, "macondo", "./cmd/shell", gitflags, "linux", "amd64")
        _zig_build(c, "macondo-zig", "x86_64-linux-gnu.2.28", "x86_64_v2", version=tag)
        c.run(f"zip -r macondo-{tag}-linux-x86_64.zip ./START-HERE.txt ./macondo ./macondo-zig {EXTRAS}")
        c.run("rm -f macondo macondo-zig")
    else:
        _go_build(c, "macondo.exe", "./cmd/shell", gitflags, "windows", "amd64")
        _zig_build(c, "macondo-zig.exe", "x86_64-windows", "x86_64_v2", version=tag)
        # No zip on Windows runners; 7-Zip is preinstalled.
        c.run(f"7z a -tzip macondo-{tag}-win64.zip START-HERE.txt macondo.exe macondo-zig.exe data scripts\\lua")
        for f in ("macondo.exe", "macondo-zig.exe"):
            os.remove(f)
    os.remove("START-HERE.txt")
