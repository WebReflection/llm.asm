# ============================================================================
# macos-arm64 -- native Apple Silicon build of the Phase 01 engine.
#
#   make            build/macos-arm64/asm-llm
#   make run        smoke-test the binary (prints usage)
#   make clean
#
# The A64 kernels are vendored from jpr5/llm.asm (MIT) and mechanically
# translated from ELF/GNU-as to Mach-O/GNU-as by tools/prepare.py.  Only the
# OS layer (syscalls, thread API, entry point) is macOS-specific.
# ============================================================================

CLANG   ?= clang
BUILD   ?= ../build/macos-arm64
SRC     := $(BUILD)/src
OBJ     := $(BUILD)/obj
BIN     := $(BUILD)/asm-llm

ARCHFLAGS := -arch arm64 -march=armv8.2-a+dotprod
ASFLAGS   := $(ARCHFLAGS) -I$(SRC)
LDFLAGS   := $(ARCHFLAGS) -nostartfiles -Wl,-e,_start

SRCS := gguf loader math matmul pretok tokenizer transformer main \
        syscalls_darwin threads_pthread
OBJS := $(addprefix $(OBJ)/,$(addsuffix .o,$(SRCS)))

.PHONY: all prepare run clean FORCE

all: $(BIN)

prepare:
	python3 tools/prepare.py $(SRC)

$(OBJ):
	mkdir -p $@

# Fast kernel + runtime selection, matching the vendored Linux default build.
$(OBJ)/matmul.o: EXTRA := -Wa,--defsym,A64_EXACT=0 -Wa,--defsym,Q8_RTSEL=1

$(OBJ)/%.o: FORCE | prepare $(OBJ)
	$(CLANG) $(ASFLAGS) $(EXTRA) -c $(SRC)/$*.s -o $@

$(BIN): $(OBJS)
	$(CLANG) $(LDFLAGS) $(OBJS) -o $@ -lSystem

run: $(BIN)
	@$(BIN) -h || true

clean:
	rm -rf $(BUILD)

FORCE:
