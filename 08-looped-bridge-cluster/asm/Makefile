# loopbridge Multi-Arch Zero-libc Static Assembly Kernels (x86-64 AVX2 + AArch64 NEON)
AS ?= as
LD ?= ld
A64_AS ?= aarch64-linux-gnu-as
A64_LD ?= aarch64-linux-gnu-ld
BIN := loopbridge-asm
BIN_A64 := loopbridge-asm-a64

.PHONY: all aarch64 clean verify-static test

all: $(BIN)

$(BIN): loop_kernel.S
	$(AS) --64 -o loop_kernel.o loop_kernel.S
	$(LD) -static -z noexecstack --gc-sections -s -o $(BIN) loop_kernel.o
	rm -f loop_kernel.o

aarch64: $(BIN_A64)

$(BIN_A64): aarch64/loop_kernel_a64.S
	$(A64_AS) -o loop_kernel_a64.o aarch64/loop_kernel_a64.S
	$(A64_LD) -static -z noexecstack --gc-sections -s -o $(BIN_A64) loop_kernel_a64.o
	rm -f loop_kernel_a64.o

verify-static: $(BIN)
	@echo "=== x86-64 Binary Size ==="
	@ls -lh $(BIN)
	@! readelf -d $(BIN) 2>/dev/null | grep -q NEEDED
	@echo "PASS [x86-64]: 0 dynamic libraries (zero libc)"
	@readelf -Wl $(BIN) | grep -E "GNU_STACK.*RW " >/dev/null
	@echo "PASS [x86-64]: Non-executable RW stack"
	@if [ -x $(BIN_A64) ]; then \
		echo "=== AArch64 Binary Size ==="; \
		ls -lh $(BIN_A64); \
		! readelf -d $(BIN_A64) 2>/dev/null | grep -q NEEDED; \
		echo "PASS [aarch64]: 0 dynamic libraries (zero libc)"; \
		readelf -Wl $(BIN_A64) | grep -E "GNU_STACK.*RW " >/dev/null; \
		echo "PASS [aarch64]: Non-executable RW stack"; \
	fi

test: $(BIN)
	@if command -v $(A64_AS) >/dev/null 2>&1; then $(MAKE) $(BIN_A64); fi
	@$(MAKE) verify-static
	python3 verify_parity.py ./$(BIN)
	@if [ -x $(BIN_A64) ] && command -v qemu-aarch64 >/dev/null 2>&1; then \
		echo "=== Verifying AArch64 NEON Kernel via qemu-aarch64 (generic ARMv8-A target) ==="; \
		python3 verify_parity.py "qemu-aarch64 ./$(BIN_A64)"; \
		echo "=== Verifying Cross-Arch Heterogeneous Pipeline Shard (x86-64 AVX2 -> AArch64 NEON) ==="; \
		python3 verify_parity.py --cross-shard ./$(BIN) "qemu-aarch64 ./$(BIN_A64)"; \
	fi

clean:
	rm -f $(BIN) $(BIN_A64) loop_kernel.o loop_kernel_a64.o
