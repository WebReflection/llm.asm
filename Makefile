NASM    := nasm
LD      := ld
OBJCOPY := objcopy

LDFLAGS := --gc-sections -s -z noexecstack -z noseparate-code
BUILD   := build

# Portable defaults (override on CLI, e.g. make inference FAST_Q8=0)
FAST_Q8 ?= 1
MODEL   ?= models/qwen3-0.6b-q8_0.asmbin
DATA    ?= data/tinyshakespeare.txt
SMP     ?= 16
RAM     ?= 2G
CMDLINE ?=

# Stamp file tracks FAST_Q8 compile-time toggle so toggling rebuilds cleanly
FAST_Q8_STAMP := $(BUILD)/.fast_q8_$(FAST_Q8)

# --- Shared x86-64 NASM modules ---
SHARED_DIR := shared
AFLAGS     := -f elf64 -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/

# --- Phase 1: Qwen3-0.6B Linux Inference Engine (12 KB static ELF) ---
P1_DIR  := 01-qwen3-inference
TARGET  := $(BUILD)/asm-llm
TEST    := $(BUILD)/test_math

P1_SHARED_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/threads.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/transformer.o

P1_OBJS := $(P1_SHARED_OBJS) $(BUILD)/main.o

TEST_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(BUILD)/matmul.o \
	$(BUILD)/test_math.o

# --- Phase 2: Bare-Metal Bootable LLM OS (22 KB Multiboot 1 kernel) ---
P2_DIR     := 02-baremetal-os
OS_BUILD   := $(BUILD)/os
OS_ELF64   := $(OS_BUILD)/asm-llm-os.elf64
OS_ELF     := $(BUILD)/asm-llm-os.elf
OS_ISO     := $(BUILD)/asm-llm-os.iso
OS_AFLAGS  := -f elf64 -DBARE_METAL -DFAST_Q8=$(FAST_Q8) -I$(SHARED_DIR)/ -I$(P2_DIR)/
OS_LDFLAGS := -m elf_x86_64 -T $(P2_DIR)/linker.ld --gc-sections -s -z max-page-size=0x1000 -z noexecstack

OS_OBJS := \
	$(OS_BUILD)/boot.o \
	$(OS_BUILD)/drivers.o \
	$(OS_BUILD)/runtime.o \
	$(OS_BUILD)/smp.o \
	$(OS_BUILD)/kernel.o \
	$(OS_BUILD)/math.o \
	$(OS_BUILD)/matmul.o \
	$(OS_BUILD)/tokenizer.o \
	$(OS_BUILD)/transformer.o

# --- Phase 3: Pure x86-64 Mini-GPT Training & Inference Engine (32 KB ELF) ---
P3_DIR       := 03-minigpt-train
TRAIN_BUILD  := $(BUILD)/train
TRAIN_TARGET := $(BUILD)/asm-gpt-train
TRAIN_AFLAGS := -f elf64 -I$(SHARED_DIR)/ -I$(P3_DIR)/

TRAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/math.o \
	$(TRAIN_BUILD)/sgemm.o \
	$(TRAIN_BUILD)/kernels.o \
	$(TRAIN_BUILD)/model.o \
	$(TRAIN_BUILD)/tui.o \
	$(TRAIN_BUILD)/main.o

.PHONY: all inference test-math check os os-check os-iso os-run train train-check check-all clean

all: inference $(TEST) os train

# --- Phase 1 Targets ---
inference: $(TARGET)

test-math: $(TEST)

$(BUILD):
	mkdir -p $(BUILD)

$(FAST_Q8_STAMP): | $(BUILD)
	rm -f $(BUILD)/.fast_q8_* && touch $@

$(BUILD)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/main.o: $(P1_DIR)/main.asm $(SHARED_DIR)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(TARGET): $(P1_OBJS)
	$(LD) $(LDFLAGS) $(P1_OBJS) -o $@

$(TEST): $(TEST_OBJS)
	$(LD) $(LDFLAGS) $(TEST_OBJS) -o $@

check: $(TARGET)
	ls -la $(TARGET)
	file $(TARGET)
	readelf -d $(TARGET) || true
	wc -l $(SHARED_DIR)/*.asm $(SHARED_DIR)/*.inc $(P1_DIR)/*.asm

# --- Phase 2 Targets ---
$(OS_BUILD):
	mkdir -p $(OS_BUILD)

$(OS_BUILD)/%.o: $(P2_DIR)/%.asm $(P2_DIR)/os_constants.inc $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/math.o: $(SHARED_DIR)/math.asm | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/matmul.o: $(SHARED_DIR)/matmul.asm $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/tokenizer.o: $(SHARED_DIR)/tokenizer.asm $(SHARED_DIR)/constants.inc | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_BUILD)/transformer.o: $(SHARED_DIR)/transformer.asm $(SHARED_DIR)/constants.inc $(FAST_Q8_STAMP) | $(OS_BUILD)
	$(NASM) $(OS_AFLAGS) $< -o $@

$(OS_ELF64): $(OS_OBJS) $(P2_DIR)/linker.ld
	$(LD) $(OS_LDFLAGS) $(OS_OBJS) -o $@

$(OS_ELF): $(OS_ELF64)
	$(OBJCOPY) -O elf32-i386 $< $@

os: $(OS_ELF)

os-check: $(OS_ELF)
	ls -la $(OS_ELF)
	file $(OS_ELF)
	readelf -S $(OS_ELF)
	readelf -l $(OS_ELF)
	readelf -d $(OS_ELF) || true
	wc -l $(P2_DIR)/*.asm $(P2_DIR)/*.inc $(P2_DIR)/linker.ld

os-iso: $(OS_ELF)
	bash scripts/mkiso.sh "$(OS_ELF)" "$(MODEL)" "$(OS_ISO)" '$(CMDLINE)'

os-run: $(OS_ELF)
	qemu-system-x86_64 -enable-kvm -cpu host -m $(RAM) -smp $(SMP) \
		-kernel $(OS_ELF) -initrd "$(MODEL)" \
		-append '$(CMDLINE)' -nographic

# --- Phase 3 Targets ---
$(TRAIN_BUILD):
	mkdir -p $(TRAIN_BUILD)

$(TRAIN_BUILD)/%.o: $(P3_DIR)/%.asm $(P3_DIR)/train_constants.inc $(SHARED_DIR)/constants.inc | $(TRAIN_BUILD)
	$(NASM) $(TRAIN_AFLAGS) $< -o $@

$(TRAIN_TARGET): $(TRAIN_OBJS)
	$(LD) $(LDFLAGS) $(TRAIN_OBJS) -o $@

train: $(TRAIN_TARGET)

train-check: $(TRAIN_TARGET)
	ls -la $(TRAIN_TARGET)
	file $(TRAIN_TARGET)
	readelf -d $(TRAIN_TARGET) || true
	readelf -S $(TRAIN_TARGET)
	wc -l $(P3_DIR)/*.asm $(P3_DIR)/*.inc

check-all: check os-check train-check

# --- AArch64 port (phase 1-2: scaffold + SIMD kernels, see aarch64/DESIGN.md) ---
# Cross build on x86 (default) or native build on aarch64 with A64_PREFIX= A64_RUN=
A64_PREFIX  ?= aarch64-linux-gnu-
HOST_ARCH   := $(shell uname -m)
ifeq ($(HOST_ARCH),aarch64)
A64_RUN     ?=
else
A64_RUN     ?= qemu-aarch64 -cpu max
endif
X86_RUN     ?=
A64_AS      := $(A64_PREFIX)as
A64_LD      := $(A64_PREFIX)ld
A64_OBJCOPY := $(A64_PREFIX)objcopy
A64_MARCH   ?= -march=armv8.2-a+dotprod+lse
A64_CLANG   ?= clang
PYTHON      ?= python3
A64_DIR     := aarch64
A64_BUILD   := $(BUILD)/a64
A64_ASFLAGS := $(A64_MARCH) -I$(A64_DIR)
A64_LDFLAGS := -static -z noexecstack
GOLDEN      ?= $(BUILD)/golden
KERNEL      ?=
KT_X86      := $(BUILD)/kt/x86
# objcopy makes matmul's file-local shared state visible to the test drivers only
KT_GLOBALS  := --globalize-symbol=q8_xq --globalize-symbol=q8_xs --globalize-symbol=g_fp16_scales

A64_OBJS     := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_BUILD)/matmul.o
A64_KT       := $(A64_BUILD)/kt_a64
A64_TESTMATH := $(A64_BUILD)/test_math

.PHONY: a64-objs check-a64-clang golden-x86 golden-pack test-kernels-a64 test-kernels-a64-list test-math-a64

$(A64_BUILD):
	mkdir -p $(A64_BUILD)

$(A64_BUILD)/%.o: $(A64_DIR)/%.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_BUILD)/kt_a64.o: $(A64_DIR)/tests/kt_a64.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_BUILD)/matmul_t.o: $(A64_BUILD)/matmul.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

a64-objs: $(A64_OBJS)

$(A64_KT): $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_BUILD)/matmul_t.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_TESTMATH): $(A64_BUILD)/test_math.o $(A64_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

# Every A64 source must also assemble with clang's integrated assembler.
check-a64-clang: | $(A64_BUILD)
	mkdir -p $(A64_BUILD)/clang
	@set -e; for f in $(A64_DIR)/*.s $(A64_DIR)/tests/*.s; do \
		echo "clang -c $$f"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) -c $$f \
			-o $(A64_BUILD)/clang/$$(basename $$f .s).o; \
	done
	@echo "check-a64-clang: all A64 sources assemble with clang"

# x86 reference side (needs nasm + an x86-64 CPU with AVX2/FMA/F16C, or X86_RUN)
$(KT_X86):
	mkdir -p $(KT_X86)

$(KT_X86)/%.o: $(SHARED_DIR)/%.asm $(SHARED_DIR)/constants.inc | $(KT_X86)
	$(NASM) -f elf64 -DFAST_Q8=1 -I$(SHARED_DIR)/ $< -o $@

$(KT_X86)/matmul_t.o: $(KT_X86)/matmul.o
	$(OBJCOPY) $(KT_GLOBALS) $< $@

$(KT_X86)/kt_x86.o: $(A64_DIR)/tests/kt_x86.asm $(SHARED_DIR)/constants.inc | $(KT_X86)
	$(NASM) -f elf64 -I$(SHARED_DIR)/ $< -o $@

$(KT_X86)/test_math.o: $(P1_DIR)/test_math.asm $(SHARED_DIR)/constants.inc | $(KT_X86)
	$(NASM) -f elf64 -DFAST_Q8=1 -I$(SHARED_DIR)/ $< -o $@

$(KT_X86)/kt_x86: $(KT_X86)/kt_x86.o $(KT_X86)/syscalls.o $(KT_X86)/math.o $(KT_X86)/matmul_t.o
	$(LD) -z noexecstack $^ -o $@

$(KT_X86)/test_math: $(KT_X86)/test_math.o $(KT_X86)/syscalls.o $(KT_X86)/math.o $(KT_X86)/matmul.o
	$(LD) -z noexecstack $^ -o $@

$(GOLDEN)/MANIFEST.json: $(KT_X86)/kt_x86 $(KT_X86)/test_math $(A64_DIR)/tests/gen_golden.py
	rm -rf $(GOLDEN)
	$(PYTHON) -W ignore $(A64_DIR)/tests/gen_golden.py --x86 $(KT_X86)/kt_x86 \
		--test-math $(KT_X86)/test_math --x86-run "$(X86_RUN)" --out $(GOLDEN)

# Step 1 (x86 host): run the x86 kernels and write portable golden vectors.
golden-x86: $(GOLDEN)/MANIFEST.json

golden-pack: $(GOLDEN)/MANIFEST.json
	tar czf $(BUILD)/golden.tar.gz -C $(dir $(GOLDEN)) $(notdir $(GOLDEN))
	@ls -la $(BUILD)/golden.tar.gz

# Step 2 (any host): compare A64 kernels byte-for-byte against the golden set.
# On an x86 host the golden set is (re)generated automatically; elsewhere it
# must already exist in $(GOLDEN). KERNEL=name[,name] selects groups.
ifeq ($(HOST_ARCH),x86_64)
GOLDEN_DEP := $(GOLDEN)/MANIFEST.json
endif

test-kernels-a64: $(A64_KT) $(A64_TESTMATH) $(GOLDEN_DEP)
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $(A64_KT) --test-math $(A64_TESTMATH) \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN) --kernel "$(KERNEL)"

test-kernels-a64-list:
	$(PYTHON) $(A64_DIR)/tests/cmp_golden.py --a64 $(A64_KT) --golden $(GOLDEN) --list

# Accuracy check of the A64 kernels against the NumPy references in
# scripts/test_math.py (byte equality with x86 test_math is in test-kernels-a64).
test-math-a64: $(A64_TESTMATH)
	printf '#!/bin/sh\nexec $(A64_RUN) "%s" "$$@"\n' "$(abspath $(A64_TESTMATH))" > $(A64_BUILD)/test_math.run
	chmod +x $(A64_BUILD)/test_math.run
	$(PYTHON) scripts/test_math.py $(A64_BUILD)/test_math.run

# --- AArch64 port, phase 3: full single-threaded inference binary ---
A64_TARGET     := $(A64_BUILD)/asm-llm
A64_P1_OBJS    := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_BUILD)/matmul.o \
                  $(A64_BUILD)/threads.o $(A64_BUILD)/tokenizer.o $(A64_BUILD)/transformer.o \
                  $(A64_BUILD)/main.o
A64_P1_LDFLAGS := -static $(LDFLAGS)

.PHONY: inference-a64 check-a64

inference-a64: $(A64_TARGET)

$(A64_TARGET): $(A64_P1_OBJS)
	$(A64_LD) $(A64_P1_LDFLAGS) $(A64_P1_OBJS) -o $@

check-a64: $(A64_TARGET)
	ls -la $(A64_TARGET)
	file $(A64_TARGET)
	readelf -d $(A64_TARGET) || true
	wc -l $(A64_DIR)/*.s $(A64_DIR)/*.inc

# --- AArch64 phase 3: end-to-end x86 vs A64 comparison (aarch64/tests/e2e.py) ---
# Step 1 (x86 host): synthetic models + x86 recordings -> $(GOLDEN_E2E)
# Step 2 (any host, python3 stdlib): A64 binary over the same matrix, byte compare.
# E2E=<regex> selects a subset of cases, E2E_JOBS=N parallel runs.
GOLDEN_E2E  ?= $(BUILD)/golden-e2e
E2E         ?=
E2E_JOBS    ?=
ifeq ($(strip $(A64_RUN)),)
E2E_TIMEOUT ?= 40
else
E2E_TIMEOUT ?= 600
endif
E2E_PY      := $(A64_DIR)/tests/e2e.py
SYNTH_PY    := $(A64_DIR)/tests/gen_synth_model.py

.PHONY: golden-e2e-x86 golden-e2e-pack test-e2e-a64 test-e2e-a64-list

$(GOLDEN_E2E)/MANIFEST.json: $(TARGET) $(SYNTH_PY) $(E2E_PY)
	@test "$(FAST_Q8)" = 1 || { echo "golden-e2e-x86 needs FAST_Q8=1"; exit 1; }
	rm -rf $(GOLDEN_E2E)
	$(PYTHON) $(SYNTH_PY) --out $(GOLDEN_E2E)/models
	$(PYTHON) $(E2E_PY) record --bin $(TARGET) --run "$(X86_RUN)" --golden $(GOLDEN_E2E) \
		$(if $(E2E_JOBS),-j $(E2E_JOBS))

golden-e2e-x86: $(GOLDEN_E2E)/MANIFEST.json

golden-e2e-pack: $(GOLDEN_E2E)/MANIFEST.json
	tar czf $(BUILD)/golden-e2e.tar.gz -C $(dir $(GOLDEN_E2E)) $(notdir $(GOLDEN_E2E))
	@ls -la $(BUILD)/golden-e2e.tar.gz

ifeq ($(HOST_ARCH),x86_64)
GOLDEN_E2E_DEP := $(GOLDEN_E2E)/MANIFEST.json
endif

test-e2e-a64: $(A64_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(A64_TARGET) --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-e2e-a64-list:
	$(PYTHON) $(E2E_PY) list --golden $(GOLDEN_E2E)

clean:
	rm -rf $(BUILD)
