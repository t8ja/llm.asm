# loopbridge (llm.asm 08-looped-bridge-cluster) Bare-Metal x86-64 Ring-0 OS Build & QEMU Harness
AS ?= as
LD ?= ld
QEMU ?= qemu-system-x86_64
KERNEL := loopbridge-os.elf

.PHONY: all clean test-qemu run-interactive

all: $(KERNEL)

$(KERNEL): baremetal_os.S linker.ld
	$(AS) --64 -o baremetal_os.o baremetal_os.S
	$(LD) -m elf_x86_64 -T linker.ld -nostdlib -s -o baremetal_os64.elf baremetal_os.o
	objcopy -O elf32-i386 baremetal_os64.elf $(KERNEL)
	rm -f baremetal_os.o baremetal_os64.elf
	@ls -lh $(KERNEL)

test-qemu: $(KERNEL)
	python3 test_qemu.py ./$(KERNEL)

run-interactive: $(KERNEL)
	$(QEMU) -cpu max -m 128M -kernel $(KERNEL) -display none -serial mon:stdio -nic none -no-reboot

clean:
	rm -f $(KERNEL) baremetal_os.o baremetal_os64.elf
