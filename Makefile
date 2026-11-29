everything: all wasm

all: macondo_shell macondo_bot bot_shell mlproducer analyzer_worker

.PHONY: wasm macondo_zig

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

proto:
	protoc --go_out=gen --go_opt=paths=source_relative ./api/proto/macondo/macondo.proto

macondo_shell:
	go build -trimpath -ldflags "-X main.GitVersion=$(shell git describe --tags --always)" -o bin/shell cmd/shell/main.go

macondo_bot:
	go build -trimpath -o bin/bot cmd/bot/main.go

bot_shell:
	go build -trimpath -o bin/bot_shell cmd/bot_shell/main.go

mlproducer:
	go build -trimpath -o bin/mlproducer cmd/mlproducer/*.go

analyzer_worker:
	go build -trimpath -ldflags "-X main.GitVersion=$(shell git describe --tags --always)" -o bin/analyzer-worker cmd/analyzer-worker/main.go

inferdiag:
	go build -trimpath -o bin/inferdiag cmd/inferdiag/main.go

taufit:
	go build -trimpath -o bin/taufit cmd/taufit/main.go

# wasm:
# 	GOOS=js GOARCH=wasm go build -trimpath -o ../liwords/liwords-ui/public/wasm/macondo.wasm wasm/*.go

clean:
	rm -f bin/*
