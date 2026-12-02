# A binary builder for Macondo

import os

from invoke import task

EXTRAS = "./data ./scripts/lua ./explainer"


def _go_build(c, out, pkg, gitflags, goos, goarch):
    # Pure Go: the searches and the value nets run in the engine.
    env = {"GOOS": goos, "GOARCH": goarch, "CGO_ENABLED": "0"}
    c.run(f"go build -o {out} {gitflags} {pkg}", env=env)


def _zig_build(c, out, target, cpu=None):
    # The engine (macondo-zig), cross-compiled. x86-64 builds assume
    # x86-64-v2 (SSE4.2, POPCNT: any CPU since about 2009); Linux builds
    # link glibc (2.28 and later) so the engine can load ONNX Runtime.
    flags = f"-Doptimize=ReleaseFast -Dtarget={target}"
    if cpu:
        flags += f" -Dcpu={cpu}"
    prefix = os.path.abspath(f"zig-release-{target}")
    c.run(f"cd zigcore && zig build {flags} --prefix {prefix}")
    exe = ".exe" if "windows" in target else ""
    os.replace(os.path.join(prefix, "bin", f"macondo-zig{exe}"), out)
    c.run(f"rm -rf {prefix}")


@task(help={"target": "mac, linux or windows: the platform of the machine running the build"})
def build(c, target):
    # A tag on release builds; a commit hash on test runs.
    tag = c.run("git describe --tags --always", hide=True).stdout.strip()
    print("Tag was", tag)

    gitflags = f'-ldflags "-X main.GitVersion={tag}"'

    if target == "mac":
        # Universal executables: both architectures, joined by lipo.
        _go_build(c, "macondo-amd64", "./cmd/shell", gitflags, "darwin", "amd64")
        _go_build(c, "macondo-arm64", "./cmd/shell", gitflags, "darwin", "arm64")
        c.run("lipo -create -output macondo macondo-amd64 macondo-arm64")
        _zig_build(c, "macondo-zig-amd64", "x86_64-macos", "x86_64_v2")
        _zig_build(c, "macondo-zig-arm64", "aarch64-macos")
        c.run("lipo -create -output macondo-zig macondo-zig-amd64 macondo-zig-arm64")
        c.run(f"zip -r macondo-{tag}-osx-universal.zip ./macondo ./macondo-zig {EXTRAS}")
        c.run("rm -f macondo macondo-amd64 macondo-arm64 macondo-zig macondo-zig-amd64 macondo-zig-arm64")
    elif target == "linux":
        _go_build(c, "macondo", "./cmd/shell", gitflags, "linux", "amd64")
        _zig_build(c, "macondo-zig", "x86_64-linux-gnu.2.28", "x86_64_v2")
        c.run(f"zip -r macondo-{tag}-linux-x86_64.zip ./macondo ./macondo-zig {EXTRAS}")
        c.run("rm -f macondo macondo-zig")
    elif target == "windows":
        _go_build(c, "macondo.exe", "./cmd/shell", gitflags, "windows", "amd64")
        _go_build(c, "updater.exe", "./cmd/updater", gitflags, "windows", "amd64")
        _zig_build(c, "macondo-zig.exe", "x86_64-windows", "x86_64_v2")
        # No zip on Windows runners; 7-Zip is preinstalled.
        c.run(f"7z a -tzip macondo-{tag}-win64.zip macondo.exe macondo-zig.exe updater.exe data scripts\\lua explainer")
        for f in ("macondo.exe", "macondo-zig.exe", "updater.exe"):
            os.remove(f)
    else:
        raise ValueError(f"unknown target {target!r}: mac, linux or windows")
