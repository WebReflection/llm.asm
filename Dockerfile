# syntax=docker/dockerfile:1
#
# AArch64 asm-llm images (linux/arm64 only; the engine is A64 assembly).
# Commands and options: docker/README.md. Short form:
#
#   docker build --platform linux/arm64 --target eval \
#       --build-context hf-weights=models/qwen3-0.6b-bf16 -t asm-llm:eval .
#   docker build --platform linux/arm64 --target server \
#       --build-context hf-weights=models/qwen3-0.6b-bf16 -t asm-llm:server .
#
# hf-weights: a directory with the Qwen3-0.6B Hugging Face files (config.json,
# tokenizer.json, model.safetensors) or with exactly one pre-exported .asmbin.
# Nothing is downloaded unless --build-arg HF_DOWNLOAD=1.

ARG GO_VERSION=1.24.7
ARG DEBIAN_IMAGE=debian:bookworm-slim

# Replaced by --build-context hf-weights=DIR. Empty by default.
FROM scratch AS hf-weights

# ---- tools: binutils + make for the engine, python3 + numpy for the export ----
FROM ${DEBIAN_IMAGE} AS tools
RUN apt-get update \
 && apt-get install -y --no-install-recommends binutils make python3 python3-numpy ca-certificates \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src

# ---- (a) weights: Hugging Face files -> .asmbin ----
FROM tools AS weights
ARG SCALE_DTYPE=fp16
ARG HF_DOWNLOAD=0
ARG HF_REPO=Qwen/Qwen3-0.6B
ARG HF_REVISION=main
COPY scripts/export_weights.py /src/scripts/export_weights.py
COPY docker/export_weights.sh /src/docker/export_weights.sh
COPY --from=hf-weights / /weights/
RUN SCALE_DTYPE="$SCALE_DTYPE" HF_DOWNLOAD="$HF_DOWNLOAD" HF_REPO="$HF_REPO" HF_REVISION="$HF_REVISION" \
    WEIGHTS_IN=/weights OUT=/out/model.asmbin EXPORT_PY=/src/scripts/export_weights.py \
    sh /src/docker/export_weights.sh

# ---- (b) engine: native A64 build with the top-level Makefile ----
FROM tools AS engine
ARG A64_EXACT=0
ARG Q8_VARIANT=rt
COPY Makefile /src/Makefile
COPY aarch64/ /src/aarch64/
# On an aarch64 host `make inference` builds the A64 engine to build/asm-llm.
RUN test "$(uname -m)" = aarch64 \
 && make inference A64_EXACT="$A64_EXACT" Q8_VARIANT="$Q8_VARIANT" \
 && mkdir -p /out && cp build/asm-llm /out/asm-llm

# ---- (c) front end: static Go binary, cross-compiled on the build platform ----
FROM --platform=$BUILDPLATFORM golang:${GO_VERSION}-bookworm AS frontend
ARG TARGETOS
ARG TARGETARCH
ENV GOTOOLCHAIN=local CGO_ENABLED=0
WORKDIR /src/server
COPY server/ /src/server/
RUN GOOS="$TARGETOS" GOARCH="$TARGETARCH" go build -trimpath -ldflags="-s -w" -o /out/server .

# ---- test: worker and front-end tests natively on linux/arm64 (make image-test) ----
FROM golang:${GO_VERSION}-bookworm AS gotoolchain
FROM tools AS test
COPY --from=gotoolchain /usr/local/go /usr/local/go
ENV PATH=/usr/local/go/bin:$PATH GOTOOLCHAIN=local CGO_ENABLED=0
COPY Makefile /src/Makefile
COPY aarch64/ /src/aarch64/
COPY server/ /src/server/
RUN make inference-a64 test-worker-a64 test-server

# ---- (d) eval: engine + model; REPL by default, `-p "question"` answers once ----
FROM scratch AS eval
COPY --from=engine /out/asm-llm /asm-llm
COPY --from=weights /out/model.asmbin /model/model.asmbin
USER 65532:65532
ENTRYPOINT ["/asm-llm", "-m", "/model/model.asmbin"]
CMD ["--chat"]

# ---- (e) server: engine + model + HTTP front end (PID 1), non-root ----
FROM scratch AS server
COPY --from=engine /out/asm-llm /asm-llm
COPY --from=weights /out/model.asmbin /model/model.asmbin
COPY --from=frontend /out/server /server
ENV LISTEN=:8080 ENGINE_PATH=/asm-llm MODEL_PATH=/model/model.asmbin
USER 65532:65532
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=3 CMD ["/server", "-healthcheck"]
ENTRYPOINT ["/server"]
