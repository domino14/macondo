everything: all

all: macondo_shell macondo_bot mlproducer macondo_zig

.PHONY: macondo_zig macondo_gui macondo_gui_desktop

build-MacondoLambdaFunction:
	GOOS=linux GOARCH=amd64 CGO_ENABLED=0 go build -o bootstrap ./cmd/lambda
	cp ./bootstrap $(ARTIFACTS_DIR)/.
	# The Zig engine, for MACONDO_ZIG_ENGINE (lambda-template.yml): static,
	# for any x86-64 CPU with AVX2 (every Lambda host).
	cd zigcore && zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux -Dcpu=x86_64_v3 -p ../zig-lambda
	cp ./zig-lambda/bin/macondo-zig $(ARTIFACTS_DIR)/.

# The Zig engine, beside the binaries that use it (Macondo looks for
# bin/macondo-zig unless MACONDO_ZIG_ENGINE names another).
macondo_zig:
	cd zigcore && zig build -Doptimize=ReleaseFast -p ../zig-out-bin
	mkdir -p bin && cp ./zig-out-bin/bin/macondo-zig bin/macondo-zig

# The desktop app (gui/, its own Go module): needs Node, and on Linux
# GTK 4 and WebKitGTK 6.0 (see gui/README.md). Not part of `all`.
macondo_gui:
	cd gui/frontend && npm ci && npm run build
	cd gui && go build -trimpath -tags production -ldflags "-X main.GitVersion=$(shell git describe --tags --always)" -o ../bin/macondo-gui .

# Linux: puts the app, with its name and icon, in the desktop's menus, for
# the bin/macondo-gui built here.
XDG_DATA_HOME ?= $(HOME)/.local/share
macondo_gui_desktop:
	mkdir -p $(XDG_DATA_HOME)/applications $(XDG_DATA_HOME)/icons/hicolor/scalable/apps
	sed 's|@EXEC@|$(CURDIR)/bin/macondo-gui|' gui/build/linux/io.github.domino14.macondo.desktop > $(XDG_DATA_HOME)/applications/io.github.domino14.macondo.desktop
	cp gui/build/appicon.svg $(XDG_DATA_HOME)/icons/hicolor/scalable/apps/io.github.domino14.macondo.svg
	-update-desktop-database -q $(XDG_DATA_HOME)/applications 2>/dev/null

proto:
	protoc --go_out=gen --go_opt=paths=source_relative ./api/proto/macondo/macondo.proto

macondo_shell:
	go build -trimpath -ldflags "-X main.GitVersion=$(shell git describe --tags --always)" -o bin/shell ./cmd/shell

macondo_bot:
	go build -trimpath -o bin/bot ./cmd/bot

mlproducer:
	go build -trimpath -o bin/mlproducer cmd/mlproducer/*.go

clean:
	rm -f bin/*
