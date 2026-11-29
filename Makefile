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

# >>> a64-tune: exact / fast Q8 kernel modes (see aarch64/DESIGN.md "Exact and fast kernels")
# A64_EXACT=1: kernel bit-exact with x86 for any input; A64_EXACT=0 (default): fast
# kernel, Q8_VARIANT=n (default 15). The mode-dependent object (matmul.o) is built
# per mode: $(A64_BUILD)/exact/, $(A64_BUILD)/fast/, $(A64_BUILD)/var/ (one per
# variant). The golden tests (test-kernels-a64, test-e2e-a64) always use exact.
A64_EXACT   ?= 0
Q8_VARIANT  ?= 15
Q8_VARIANTS := 1 2 15 16 19
A64_MODE    := $(if $(filter 1,$(A64_EXACT)),exact,fast)
A64_XDIR    := $(A64_BUILD)/exact
A64_FDIR    := $(A64_BUILD)/fast
A64_VDIR    := $(A64_BUILD)/var
A64_MM_DEPS := $(A64_DIR)/matmul.s $(A64_DIR)/constants.inc
A64_EXACT_TARGET := $(A64_XDIR)/asm-llm
A64_FAST_TARGET  := $(A64_FDIR)/asm-llm

$(A64_XDIR) $(A64_FDIR) $(A64_VDIR):
	mkdir -p $@

$(A64_XDIR)/matmul.o: $(A64_MM_DEPS) | $(A64_XDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=1 $< -o $@

$(A64_FDIR)/.variant_$(Q8_VARIANT): | $(A64_FDIR)
	rm -f $(A64_FDIR)/.variant_* && touch $@

$(A64_FDIR)/matmul.o: $(A64_MM_DEPS) $(A64_FDIR)/.variant_$(Q8_VARIANT) | $(A64_FDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 --defsym Q8_VARIANT=$(Q8_VARIANT) $< -o $@

$(A64_VDIR)/matmul-v%.o: $(A64_MM_DEPS) | $(A64_VDIR)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_EXACT=0 --defsym Q8_VARIANT=$* $< -o $@

$(A64_VDIR)/matmul_t-v%.o: $(A64_VDIR)/matmul-v%.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@
# <<< a64-tune

A64_OBJS     := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_XDIR)/matmul.o
A64_KT       := $(A64_BUILD)/kt_a64
A64_TESTMATH := $(A64_BUILD)/test_math

.PHONY: a64-objs check-a64-clang golden-x86 golden-pack test-kernels-a64 test-kernels-a64-list test-math-a64

$(A64_BUILD):
	mkdir -p $(A64_BUILD)

$(A64_BUILD)/%.o: $(A64_DIR)/%.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_BUILD)/kt_a64.o: $(A64_DIR)/tests/kt_a64.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_XDIR)/matmul_t.o: $(A64_XDIR)/matmul.o
	$(A64_OBJCOPY) $(KT_GLOBALS) $< $@

a64-objs: $(A64_OBJS)

$(A64_KT): $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_XDIR)/matmul_t.o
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
A64_P1_OBJS    := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_BUILD)/$(A64_MODE)/matmul.o \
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

test-e2e-a64: $(A64_EXACT_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(A64_EXACT_TARGET) --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-e2e-a64-list:
	$(PYTHON) $(E2E_PY) list --golden $(GOLDEN_E2E)

# --- AArch64 phase 4: real thread pool (aarch64/threads.s) ---
# Thread-pool knobs of the main build (assemble-time, defaults in threads.s):
#   A64_SPIN_LIMIT=N         poll-count cap, workers and join (default 1000000)
#   A64_SPIN_US=N            worker spin budget, microseconds (default 50)
#   A64_JOIN_SPIN_US=N       main-thread join spin budget, microseconds (default 50)
#   A64_STATIC_PARTITION=1   x86 static per-tid partition instead of dynamic claiming
#   A64_MM_CHUNK_MIN=N       min rows per matmul chunk (default 16)
#   A64_CHUNKS_PER_THREAD=N  target matmul chunks per thread (default 4)
#   A64_ATTN_CHUNK=N         heads per attention chunk (default 1)
# A64_TINY_SPIN is the poll cap of the *-tiny builds, which push nearly every
# job through both futex sleep/wake paths. Stamp files make a changed value
# rebuild threads.o.
A64_TP_KNOBS     := A64_SPIN_LIMIT A64_SPIN_US A64_JOIN_SPIN_US A64_STATIC_PARTITION \
                    A64_MM_CHUNK_MIN A64_CHUNKS_PER_THREAD A64_ATTN_CHUNK
A64_TINY_SPIN    ?= 2
A64_TINY         := $(A64_BUILD)/tiny
A64_SPIN_DEFSYM  := $(foreach k,$(A64_TP_KNOBS),$(if $(strip $($(k))),--defsym $(k)=$(strip $($(k)))))

.PHONY: FORCE inference-a64-tiny test-e2e-a64-tiny test-tp-stress-a64 test-tp-stress-a64-all soak-a64

FORCE:

$(A64_BUILD)/spin.stamp: FORCE | $(A64_BUILD)
	@echo '$(strip $(A64_SPIN_DEFSYM))' | cmp -s - $@ || echo '$(strip $(A64_SPIN_DEFSYM))' > $@

$(A64_BUILD)/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_BUILD)/spin.stamp | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $(strip $(A64_SPIN_DEFSYM)) $< -o $@

$(A64_TINY):
	mkdir -p $(A64_TINY)

$(A64_TINY)/spin.stamp: FORCE | $(A64_TINY)
	@echo '$(A64_TINY_SPIN)' | cmp -s - $@ || echo '$(A64_TINY_SPIN)' > $@

$(A64_TINY)/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_TINY)/spin.stamp | $(A64_TINY)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_SPIN_LIMIT=$(A64_TINY_SPIN) $< -o $@

A64_P1_TINY_OBJS := $(filter-out $(A64_BUILD)/threads.o %/matmul.o,$(A64_P1_OBJS)) $(A64_XDIR)/matmul.o $(A64_TINY)/threads.o

$(A64_TINY)/asm-llm: $(A64_P1_TINY_OBJS)
	$(A64_LD) $(A64_P1_LDFLAGS) $(A64_P1_TINY_OBJS) -o $@

inference-a64-tiny: $(A64_TINY)/asm-llm

# Whole e2e matrix with the tiny-spin binary (futex path on almost every job).
test-e2e-a64-tiny: $(A64_TINY)/asm-llm $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) compare --bin $(A64_TINY)/asm-llm --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

# Pool stress driver (aarch64/tests/tp_stress.s). Parameters:
#   TP_THREADS  pool size (default 8)        TP_SECONDS  duration (default 10)
#   TP_ITERS    max jobs, 0 = no limit        TP_MIX      mixed | matmul | attn
#   TP_SIZE     mixed | small | large         TP_PAUSE_US / TP_PAUSE_EVERY  sleep
#               TP_PAUSE_US us after every TP_PAUSE_EVERY jobs (0 = never)
#   TP_REINIT   tp_shutdown + tp_init every N jobs (0 = never)
#   TP_SEED     RNG seed                      TP_SPIN     normal | tiny (binary)
#   TP_ARGS     extra raw arguments
TP_THREADS     ?= 8
TP_SECONDS     ?= 10
TP_ITERS       ?= 0
TP_MIX         ?= mixed
TP_SIZE        ?= mixed
TP_PAUSE_US    ?= 0
TP_PAUSE_EVERY ?= 0
TP_REINIT      ?= 0
TP_SEED        ?= 1
TP_SPIN        ?= normal
TP_ARGS        ?=
TP_STRESS_OBJS := $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_XDIR)/matmul.o \
                  $(A64_BUILD)/transformer.o
TP_STRESS_BIN  := $(if $(filter tiny,$(TP_SPIN)),$(A64_TINY),$(A64_BUILD))/tp_stress

$(A64_BUILD)/tp_stress.o: $(A64_DIR)/tests/tp_stress.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

# The stress binaries link a debug-instrumented pool (A64_TP_DEBUG=1: per-thread
# state words + claim log, dumped on watchdog / mismatch); asm-llm never does.
$(A64_BUILD)/threads_dbg.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_BUILD)/spin.stamp | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $(strip $(A64_SPIN_DEFSYM)) --defsym A64_TP_DEBUG=1 $< -o $@

$(A64_TINY)/threads_dbg.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc $(A64_TINY)/spin.stamp | $(A64_TINY)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_SPIN_LIMIT=$(A64_TINY_SPIN) --defsym A64_TP_DEBUG=1 $< -o $@

$(A64_BUILD)/tp_stress: $(A64_BUILD)/tp_stress.o $(A64_BUILD)/threads_dbg.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_TINY)/tp_stress: $(A64_BUILD)/tp_stress.o $(A64_TINY)/threads_dbg.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

# Mechanism-isolation variants of the stress driver, for bisecting on hardware:
#   make test-tp-stress-var TPV=<name> [TP_THREADS=8 TP_SECONDS=30 ...]
# -> build/a64/tpv/<name>/tp_stress. Every variant is A64_TP_DEBUG=1 except dyn-nodbg.
#   dyn       default pool (dynamic claiming, both sleep paths)
#   static    x86 static partition (A64_STATIC_PARTITION=1)
#   nosleep   dynamic, nobody ever futex-sleeps (pure spin on both sides)
#   wsleep    dynamic, only workers may sleep (main join spins forever)
#   jsleep    dynamic, only the main-thread join may sleep (workers spin forever)
#   <name>-tiny  same with A64_SPIN_LIMIT=2 (sleep paths taken almost always)
#   dyn-nodbg default pool without debug instrumentation
TPV            ?= dyn
TPV_DEFS_dyn       :=
TPV_DEFS_static    := A64_STATIC_PARTITION=1
TPV_DEFS_nosleep   := A64_WORKER_SLEEP=0 A64_JOIN_SLEEP=0
TPV_DEFS_wsleep    := A64_JOIN_SLEEP=0
TPV_DEFS_jsleep    := A64_WORKER_SLEEP=0
TPV_BASE           := dyn static nosleep wsleep jsleep
$(foreach n,$(TPV_BASE),$(eval TPV_DEFS_$(n)-tiny := $(TPV_DEFS_$(n)) A64_SPIN_LIMIT=$(A64_TINY_SPIN)))
TPV_NAMES          := $(TPV_BASE) $(addsuffix -tiny,$(TPV_BASE)) dyn-nodbg

.PHONY: tp-stress-vars test-tp-stress-var tp-stress-plant test-tp-stress-plant

$(A64_BUILD)/tpv/dyn-nodbg/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc
	mkdir -p $(@D)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_BUILD)/tpv/%/threads.o: $(A64_DIR)/threads.s $(A64_DIR)/constants.inc
	mkdir -p $(@D)
	$(A64_AS) $(A64_ASFLAGS) --defsym A64_TP_DEBUG=1 $(foreach d,$(TPV_DEFS_$*),--defsym $(d)) $< -o $@

$(A64_BUILD)/tpv/%/tp_stress: $(A64_BUILD)/tp_stress.o $(A64_BUILD)/tpv/%/threads.o $(TP_STRESS_OBJS)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

tp-stress-vars: $(foreach n,$(TPV_NAMES),$(A64_BUILD)/tpv/$(n)/tp_stress)

test-tp-stress-var: $(A64_BUILD)/tpv/$(TPV)/tp_stress
	$(A64_RUN) $< $(TP_RUN_ARGS)

# Planted concurrency bugs (aarch64/tests/plant_bugs.py patches a copy of
# threads.s per bug; debug-instrumented): build/a64/plant/<bug>/tp_stress.
#   make tp-stress-plant ; make test-tp-stress-plant PLANT=<bug> [TP_*=...]
#   python3 aarch64/tests/plant_bugs.py --list
PLANT          ?= b13_claim_trusts_ctl_M
PLANT_PY       := $(A64_DIR)/tests/plant_bugs.py

tp-stress-plant: $(A64_BUILD)/tp_stress.o $(TP_STRESS_OBJS)
	$(PYTHON) $(PLANT_PY) --build --src $(A64_DIR)/threads.s --out $(A64_BUILD)/plant \
		--as "$(A64_AS) $(A64_ASFLAGS)" --ld "$(A64_LD) $(A64_LDFLAGS)" \
		--objs "$(A64_BUILD)/tp_stress.o $(TP_STRESS_OBJS)"

test-tp-stress-plant: tp-stress-plant
	$(A64_RUN) $(A64_BUILD)/plant/$(PLANT)/tp_stress $(TP_RUN_ARGS)

TP_RUN_ARGS = -t $(TP_THREADS) -s $(TP_SECONDS) -i $(TP_ITERS) -m $(TP_MIX) -z $(TP_SIZE) \
              -p $(TP_PAUSE_US) -P $(TP_PAUSE_EVERY) -r $(TP_REINIT) -S $(TP_SEED) $(TP_ARGS)

test-tp-stress-a64: $(TP_STRESS_BIN)
	$(A64_RUN) $(TP_STRESS_BIN) $(TP_RUN_ARGS)

# Fixed short preset over both builds (hot spin, pauses, re-init, futex path,
# oversubscription). TP_SECONDS is per configuration here (default 4).
TP_ALL_SECONDS ?= 4
test-tp-stress-a64-all: $(A64_BUILD)/tp_stress $(A64_TINY)/tp_stress
	@set -e; S=$(TP_ALL_SECONDS); N=$(TP_THREADS); \
	for cfg in \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S" \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S -z small" \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S -p 3000 -P 7" \
	  "$(A64_BUILD)/tp_stress -t $$N -s $$S -r 25" \
	  "$(A64_BUILD)/tp_stress -t 64 -s $$S -z small" \
	  "$(A64_TINY)/tp_stress -t $$N -s $$S" \
	  "$(A64_TINY)/tp_stress -t $$N -s $$S -p 200 -P 3 -r 40" \
	  "$(A64_TINY)/tp_stress -t 33 -s $$S -z small -r 50" \
	  "$(A64_BUILD)/tp_stress -t 1 -s 1" ; do \
	  echo "+ $$cfg"; $(A64_RUN) $$cfg; done
	@echo "test-tp-stress-a64-all: all configurations passed"

# Full-binary soak: loops the thread-determinism e2e invocations at many -t
# values for SOAK_SECONDS, byte-comparing every run against the x86 golden.
# SOAK_SPIN=tiny uses the tiny-spin binary.
SOAK_SECONDS ?= 30
SOAK_THREADS ?= 1 2 3 4 5 6 7 8 12 16 17 18
SOAK_FILTER  ?=
SOAK_SEED    ?= 1
SOAK_JOBS    ?= 1
SOAK_SPIN    ?= normal
SOAK_BIN     := $(if $(filter tiny,$(SOAK_SPIN)),$(A64_TINY)/asm-llm,$(A64_EXACT_TARGET))

soak-a64: $(SOAK_BIN) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(E2E_PY) soak --bin $(SOAK_BIN) --run "$(A64_RUN)" --golden $(GOLDEN_E2E) \
		--seconds $(SOAK_SECONDS) --threads "$(SOAK_THREADS)" --filter "$(SOAK_FILTER)" \
		--seed $(SOAK_SEED) -j $(SOAK_JOBS) --timeout $(E2E_TIMEOUT)
# >>> a64-tune: exact / fast builds, kernel variants, q8_bench, fast-mode tests
# build/a64/asm-llm is the A64_EXACT-selected binary (relinked when the mode
# changes); build/a64/exact/asm-llm and build/a64/fast/asm-llm always exist side
# by side; build/a64/var/{asm-llm,q8_bench,kt_a64}-vN for every Q8_VARIANTS entry.
A64_COMMON_OBJS  := $(filter-out %/matmul.o,$(A64_P1_OBJS))
# same link order as A64_P1_OBJS, so build/a64/asm-llm equals the per-mode binary
A64_P1_TMPL      := $(foreach o,$(A64_P1_OBJS),$(if $(filter %/matmul.o,$(o)),@MM@,$(o)))
A64_VAR_LLM      := $(foreach v,$(Q8_VARIANTS),$(A64_VDIR)/asm-llm-v$(v))
A64_VAR_BENCH    := $(foreach v,$(Q8_VARIANTS),$(A64_VDIR)/q8_bench-v$(v)) $(A64_VDIR)/q8_bench-exact
A64_VAR_KT       := $(foreach v,$(Q8_VARIANTS),$(A64_VDIR)/kt_a64-v$(v))
FAST_PY          := $(A64_DIR)/tests/fast_kernels.py
FAST_E2E_PY      := $(A64_DIR)/tests/fast_e2e.py
BUGS_PY          := $(A64_DIR)/tests/plant_bugs.py
FAST_VARIANTS    ?= $(Q8_VARIANTS)

.PHONY: inference-a64-exact inference-a64-fast a64-variants q8-bench-a64 check-a64-clang-fast \
        test-fast-a64 test-fast-kernels-a64 test-fast-e2e-a64 test-fast-bugs-a64 test-a64-modes

$(A64_BUILD)/.mode_$(A64_MODE): | $(A64_BUILD)
	rm -f $(A64_BUILD)/.mode_* && touch $@

$(A64_TARGET): $(A64_BUILD)/.mode_$(A64_MODE)

inference-a64-exact: $(A64_EXACT_TARGET)
inference-a64-fast: $(A64_FAST_TARGET)

$(A64_EXACT_TARGET): $(subst @MM@,$(A64_XDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_FAST_TARGET): $(subst @MM@,$(A64_FDIR)/matmul.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_VDIR)/asm-llm-v%: $(subst @MM@,$(A64_VDIR)/matmul-v%.o,$(A64_P1_TMPL))
	$(A64_LD) $(A64_P1_LDFLAGS) $^ -o $@

$(A64_BUILD)/q8_bench.o: $(A64_DIR)/tests/q8_bench.s $(A64_DIR)/constants.inc | $(A64_BUILD)
	$(A64_AS) $(A64_ASFLAGS) $< -o $@

$(A64_VDIR)/q8_bench-v%: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_VDIR)/matmul-v%.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_VDIR)/q8_bench-exact: $(A64_BUILD)/q8_bench.o $(A64_BUILD)/syscalls.o $(A64_XDIR)/matmul.o | $(A64_VDIR)
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

$(A64_VDIR)/kt_a64-v%: $(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o $(A64_VDIR)/matmul_t-v%.o
	$(A64_LD) $(A64_LDFLAGS) $^ -o $@

.PRECIOUS: $(A64_VDIR)/matmul-v%.o $(A64_VDIR)/matmul_t-v%.o

a64-variants: $(A64_VAR_LLM) $(A64_VAR_BENCH) $(A64_VAR_KT)
q8-bench-a64: $(A64_VAR_BENCH)

# matmul.s in every mode / variant must also assemble with clang
check-a64-clang: check-a64-clang-fast
check-a64-clang-fast: | $(A64_BUILD)
	mkdir -p $(A64_BUILD)/clang
	@set -e; for v in $(Q8_VARIANTS); do \
		echo "clang -c $(A64_DIR)/matmul.s (A64_EXACT=0 Q8_VARIANT=$$v)"; \
		$(A64_CLANG) --target=aarch64-linux-gnu -march=armv8.2-a+dotprod -I$(A64_DIR) \
			-Wa,-defsym,A64_EXACT=0 -Wa,-defsym,Q8_VARIANT=$$v -c $(A64_DIR)/matmul.s \
			-o $(A64_BUILD)/clang/matmul-v$$v.o; \
	done
	@echo "check-a64-clang-fast: all fast variants assemble with clang"

# Fast mode: kernel tests (golden inputs vs exact within the derived bound,
# V1 byte-identical, row independence, family equivalence) and end to end.
test-fast-kernels-a64: $(A64_KT) $(foreach v,$(FAST_VARIANTS),$(A64_VDIR)/kt_a64-v$(v)) $(GOLDEN_DEP)
	$(PYTHON) $(FAST_PY) --exact-kt $(A64_KT) --var-dir $(A64_VDIR) --variants "$(FAST_VARIANTS)" \
		--a64-run "$(A64_RUN)" --golden $(GOLDEN)

test-fast-e2e-a64: $(A64_EXACT_TARGET) $(A64_FAST_TARGET) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(FAST_E2E_PY) --fast $(A64_FAST_TARGET) --exact $(A64_EXACT_TARGET) --run "$(A64_RUN)" \
		--golden $(GOLDEN_E2E) --filter "$(E2E)" --timeout $(E2E_TIMEOUT) $(if $(E2E_JOBS),-j $(E2E_JOBS))

test-fast-a64: test-fast-kernels-a64 test-fast-e2e-a64

# Planted bugs: each mutant of matmul.s must make the fast tests fail.
test-fast-bugs-a64: $(A64_KT) $(A64_EXACT_TARGET) $(A64_BUILD)/kt_a64.o $(A64_COMMON_OBJS) $(GOLDEN_DEP) $(GOLDEN_E2E_DEP)
	$(PYTHON) $(BUGS_PY) --src $(A64_DIR)/matmul.s --out $(A64_BUILD)/bugs --as "$(A64_AS) $(A64_ASFLAGS)" \
		--ld "$(A64_LD)" --objcopy "$(A64_OBJCOPY) $(KT_GLOBALS)" --kt-objs "$(A64_BUILD)/kt_a64.o $(A64_BUILD)/syscalls.o $(A64_BUILD)/math.o" \
		--llm-objs "$(A64_COMMON_OBJS)" --llm-ldflags "$(A64_P1_LDFLAGS)" --exact-kt $(A64_KT) \
		--exact $(A64_EXACT_TARGET) --a64-run "$(A64_RUN)" --golden $(GOLDEN) --golden-e2e $(GOLDEN_E2E) \
		--timeout $(E2E_TIMEOUT)

# Everything: exact golden tests (unchanged) + fast-mode tests.
test-a64-modes: test-kernels-a64 test-e2e-a64 test-fast-a64
# <<< a64-tune

clean:
	rm -rf $(BUILD)
