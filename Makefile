everything: all

all: backend macondo_gui

# Everything but the desktop app, which needs Node and, on Linux, GTK and
# WebKitGTK (the bot's CI builds this).
backend: macondo_shell macondo_bot mlproducer macondo_zig

.PHONY: backend macondo_zig macondo_gui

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
	cd zigcore && zig build -Doptimize=ReleaseFast -Dversion=$(shell git describe --tags --always) -p ../zig-out-bin
	mkdir -p bin && cp ./zig-out-bin/bin/macondo-zig bin/macondo-zig

# The desktop app (gui/, its own Go module): needs Node, and on Linux
# GTK 4 and WebKitGTK 6.0 (see gui/README.md).
macondo_gui:
	cd gui/frontend && npm ci && npm run build
	cd gui && go build -trimpath -tags production -ldflags "-X main.GitVersion=$(shell git describe --tags --always)" -o ../bin/macondo-gui .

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
