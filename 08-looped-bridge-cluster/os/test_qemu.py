#!/usr/bin/env python3
"""Boot loopbridge Bare-Metal x86-64 Ring-0 OS inside QEMU (zero Linux) and verify:
1. Automated COM1 Ring-0 AVX2 Looped K=1/2/4 + constant KV + Restart-Test selftest.
2. Real raw-PTY interactive TTY session: visible character echo, Backspace erase (\\b \\b),
   ANSI arrow-key swallowing, Ctrl-C line cancel, and Ctrl-D clean ACPI shutdown.
"""

import os
import pty
import select
import subprocess
import sys
import time


def test_automated_selftest(kernel: str) -> None:
    proc = subprocess.Popen(
        [
            "qemu-system-x86_64",
            "-cpu",
            "max",
            "-m",
            "128M",
            "-kernel",
            kernel,
            "-display",
            "none",
            "-serial",
            "stdio",
            "-monitor",
            "none",
            "-nic",
            "none",
            "-no-reboot",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None

    buf = bytearray()
    sent = False
    while True:
        chunk = proc.stdout.read(1)
        if not chunk:
            break
        buf.extend(chunk)
        if not sent and b"loopbridge-ring0> " in buf:
            proc.stdin.write(b"probe\nselftest\nshutdown\n")
            proc.stdin.flush()
            sent = True

    proc.wait(timeout=20)
    out = buf.decode("utf-8", errors="replace")
    print(out)
    assert "loopbridge Bare-Metal Ring-0 OS" in out, "Ring-0 boot banner missing!"
    assert "AVX2+FMA:   ENABLED" in out, "Ring-0 AVX2+FMA bring-up failed!"
    assert "Unknown command" not in out, "Unexpected UART drop or unknown command!"
    assert "LOOPBRIDGE_RING0_SELFTEST=PASS" in out, "Ring-0 Looped/Restart-Test selftest failed!"
    assert "Powering off cleanly" in out, "ACPI clean shutdown missing!"


def _read_until(fd: int, needle: bytes, timeout: float = 8.0) -> bytes:
    buf = bytearray()
    deadline = time.time() + timeout
    while time.time() < deadline:
        r, _, _ = select.select([fd], [], [], 0.1)
        if r:
            try:
                data = os.read(fd, 4096)
            except OSError:
                break
            if not data:
                break
            buf.extend(data)
            if needle in buf:
                return bytes(buf)
    return bytes(buf)


def test_interactive_pty(kernel: str) -> None:
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [
            "qemu-system-x86_64",
            "-cpu",
            "max",
            "-m",
            "128M",
            "-kernel",
            kernel,
            "-display",
            "none",
            "-serial",
            "mon:stdio",
            "-nic",
            "none",
            "-no-reboot",
        ],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
    )
    os.close(slave)

    try:
        boot = _read_until(master, b"loopbridge-ring0> ", timeout=10.0)
        assert b"loopbridge-ring0> " in boot, f"interactive PTY never reached prompt: {boot!r}"

        # 1. Type 'helx', Backspace (0x7f), arrow-up (\x1b[A), 'p', trailing space, Enter (\r\n)
        os.write(master, b"helx\x7f\x1b[Ap \r\n")
        resp1 = _read_until(master, b"loopbridge-ring0> ", timeout=6.0)
        assert b"helx\x08 \x08p" in resp1, f"Missing live echo/backspace sequence: {resp1!r}"
        assert b"Commands: help | probe |" in resp1, f"help command failed after edit: {resp1!r}"
        assert b"Unknown command" not in resp1, f"Unexpected unknown command: {resp1!r}"

        # 2. Type garbage + Ctrl-C -> should echo ^C and return clean prompt without Unknown command
        os.write(master, b"bogus\x03")
        resp2 = _read_until(master, b"loopbridge-ring0> ", timeout=6.0)
        assert b"^C" in resp2 and b"Unknown command" not in resp2, f"Ctrl-C failed: {resp2!r}"

        # 3. Ctrl-D on empty line -> triggers clean ACPI shutdown
        os.write(master, b"\x04")
        resp3 = _read_until(master, b"Powering off cleanly", timeout=6.0)
        assert b"Powering off cleanly" in resp3, f"Ctrl-D clean shutdown failed: {resp3!r}"
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
        os.close(master)


def main():
    kernel = sys.argv[1] if len(sys.argv) > 1 else "./loopbridge-os.elf"
    test_automated_selftest(kernel)
    test_interactive_pty(kernel)
    print(
        "PASS: Bare-metal Ring-0 OS booted in QEMU, verified AVX2+FMA, Looped K=1/2/4, "
        "constant KV, Restart-Test, interactive PTY echo/backspace/arrow/Ctrl-C/Ctrl-D, and ACPI shutdown."
    )


if __name__ == "__main__":
    main()
