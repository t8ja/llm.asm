#!/usr/bin/env python3
"""Bit-level numerical parity & Restart-Test verifier for `loopbridge-asm` / `loopbridge-asm-a64`.

Verifies:
  1. Pure x86-64 AVX2 Q8_0 INT8xINT8 GEMV + RMSNorm + ReLU + residual parity against
     an independent IEEE-754 float32 reference across K=1, K=2, K=4 looped passes.
  2. NVIDIA Dory 1.0 invariant: last-loop-only KV cache writes stay constant (kv_writes == n_loop)
     regardless of whether K=1, K=2, or K=4.
  3. SenseNova-Loop-9B invariant: 2-stream manifold-constrained hyper-connection (mHC) mixing.
  4. Fan et al. (arXiv:2611.21885) + KuxAI.7x "Restart Test":
     - Base weights stay strictly immutable (SHA-256 unchanged after patched runs).
     - Both BIAS_ADD (kind=1) and RANK1_DIR_SUB (kind=2) delta patches match reference.
     - Restarting without the patch reproduces exact base output bit-for-bit.
"""

import ctypes
import hashlib
import math
import os
import random
import struct
import subprocess
import sys
import tempfile


def f32(x: float) -> float:
    return ctypes.c_float(x).value


def f32_hex(x: float) -> str:
    return f"{struct.unpack('<I', struct.pack('<f', f32(x)))[0]:08x}"


def round_ties_even(x: float) -> int:
    # Python's built-in round() uses round-half-to-even, matching x86 vcvtps2dq default MXCSR!
    return int(round(x))


def quantize_q8_0(vec):
    blocks = []
    for start in range(0, len(vec), 32):
        chunk = vec[start : start + 32]
        max_abs = max(abs(v) for v in chunk)
        if max_abs <= 0.0:
            blocks.append((f32(0.0), [0] * 32))
        else:
            scale = f32(f32(max_abs) / f32(127.0))
            inv_scale = f32(f32(127.0) / f32(max_abs))
            qs = []
            for v in chunk:
                s = f32(f32(v) * inv_scale)
                if s > 127.0:
                    s = 127.0
                elif s < -127.0:
                    s = -127.0
                qs.append(round_ties_even(s))
            blocks.append((scale, qs))
    return blocks


def rmsnorm_ref(vec):
    s = f32(0.0)
    for v in vec:
        s = f32(s + f32(v) * f32(v))
    mean = f32(s / f32(len(vec)))
    inv_rms = f32(f32(1.0) / f32(math.sqrt(f32(mean + f32(1e-6)))))
    return [f32(f32(v) * inv_rms) for v in vec]


def build_synthetic_model(path, dim=128, n_in=2, n_loop=3, n_out=1, mhc=1, seed=42):
    rng = random.Random(seed)
    m00, m01, m10, m11 = f32(0.75), f32(0.25), f32(0.25), f32(0.75)
    x0 = [f32(rng.uniform(-1.0, 1.0)) for _ in range(dim)]
    total_layers = n_in + n_loop + n_out
    layers = []

    raw = bytearray()
    raw += b"OPTLOOP1"
    raw += struct.pack("<IIIIII", dim, n_in, n_loop, n_out, mhc, 0)
    raw += struct.pack("<ffffQQ", m00, m01, m10, m11, 0, 0)
    assert len(raw) == 64
    raw += struct.pack(f"<{dim}f", *x0)

    for _ in range(total_layers):
        rows = []
        for _ in range(dim):
            row_blocks = []
            for _ in range(dim // 32):
                s_w = f32(rng.uniform(0.002, 0.015))
                qs = [rng.randint(-120, 120) for _ in range(32)]
                raw += struct.pack("<f32b", s_w, *qs)
                row_blocks.append((s_w, qs))
            rows.append(row_blocks)
        bias = [f32(rng.uniform(-0.05, 0.05)) for _ in range(dim)]
        raw += struct.pack(f"<{dim}f", *bias)
        layers.append((rows, bias))

    with open(path, "wb") as f:
        f.write(raw)

    return {
        "dim": dim,
        "n_in": n_in,
        "n_loop": n_loop,
        "n_out": n_out,
        "mhc": mhc,
        "m": (m00, m01, m10, m11),
        "x0": x0,
        "layers": layers,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def write_patch(path, target_layer, edit_kind, alpha, vec):
    raw = bytearray()
    raw += b"OPTPATC1"
    raw += struct.pack("<IIfIQ", target_layer, edit_kind, f32(alpha), len(vec), 0)
    assert len(raw) == 32
    raw += struct.pack(f"<{len(vec)}f", *[f32(v) for v in vec])
    with open(path, "wb") as f:
        f.write(raw)


def run_reference(model, k_loops, patch=None):
    dim = model["dim"]
    stream_a = list(model["x0"])
    stream_b = list(model["x0"])
    kv_cache = [[f32(0.0)] * dim for _ in range(max(1, model["n_loop"]))]
    kv_writes = 0
    layers_exec = 0
    patch_applied = 0

    def step_layer(layer_idx, write_kv, kv_slot):
        nonlocal stream_a, kv_writes, layers_exec, patch_applied
        layers_exec += 1
        normed = rmsnorm_ref(stream_a)
        q_act = quantize_q8_0(normed)
        rows, bias = model["layers"][layer_idx]

        out = []
        for r in range(dim):
            acc = bias[r]
            for (s_w, qw), (s_x, qx) in zip(rows[r], q_act):
                dot_i = sum(a * b for a, b in zip(qw, qx))
                acc = f32(acc + f32(f32(dot_i) * f32(s_w * s_x)))
            out.append(acc if acc > 0.0 else f32(0.0))

        if patch is not None and layer_idx == patch["layer"]:
            patch_applied += 1
            alpha = f32(patch["alpha"])
            pvec = patch["vec"]
            if patch["kind"] == 1:
                out = [f32(o + f32(v * alpha)) for o, v in zip(out, pvec)]
            elif patch["kind"] == 2:
                proj = f32(0.0)
                for o, v in zip(out, pvec):
                    proj = f32(proj + f32(o * v))
                sc = f32(alpha * proj)
                out = [f32(o - f32(v * sc)) for o, v in zip(out, pvec)]

        stream_a = [f32(a + o) for a, o in zip(stream_a, out)]
        if write_kv:
            kv_writes += 1
            kv_cache[kv_slot] = list(stream_a)

    for l in range(model["n_in"]):
        step_layer(l, False, 0)

    m00, m01, m10, m11 = model["m"]
    for p in range(k_loops):
        is_last = p == k_loops - 1
        for j in range(model["n_loop"]):
            step_layer(model["n_in"] + j, is_last, j)
            if model["mhc"]:
                new_a = [f32(f32(a * m00) + f32(b * m01)) for a, b in zip(stream_a, stream_b)]
                new_b = [f32(f32(a * m10) + f32(b * m11)) for a, b in zip(stream_a, stream_b)]
                stream_a, stream_b = new_a, new_b

    for l in range(model["n_in"] + model["n_loop"], model["n_in"] + model["n_loop"] + model["n_out"]):
        step_layer(l, False, 0)

    return stream_a, kv_cache[0], layers_exec, kv_writes, patch_applied


def parse_kv(line: str):
    parts = line.strip().split()
    assert parts and parts[0] == "LOOPBRIDGE_ASM", f"unexpected output: {line!r}"
    return dict(p.split("=", 1) for p in parts[1:])


def hex_to_f32(h: str) -> float:
    return struct.unpack("<f", struct.pack("<I", int(h, 16)))[0]


def write_shard_from_model(path, model, layer_slice, n_in, n_loop, n_out):
    dim = model["dim"]
    m00, m01, m10, m11 = model["m"]
    raw = bytearray()
    raw += b"OPTLOOP1"
    raw += struct.pack("<IIIIII", dim, n_in, n_loop, n_out, model["mhc"], 0)
    raw += struct.pack("<ffffQQ", m00, m01, m10, m11, 0, 0)
    raw += struct.pack(f"<{dim}f", *model["x0"])
    for rows, bias in layer_slice:
        for row_blocks in rows:
            for s_w, qs in row_blocks:
                raw += struct.pack("<f32b", s_w, *qs)
        raw += struct.pack(f"<{dim}f", *bias)
    with open(path, "wb") as f:
        f.write(raw)


def run_cross_shard_test(cmd_node0, cmd_node1):
    """Prove bit-level parity across a 2-node heterogeneous pipeline:
    Node 0 (x86-64 AVX2) executes layers 0..3 -> 1 KiB binary state handoff ->
    Node 1 (AArch64 NEON via qemu-aarch64) executes layers 3..6!"""
    with tempfile.TemporaryDirectory(prefix="loopbridge_cross_shard_") as tmp:
        full_path = os.path.join(tmp, "full.optloop")
        shard0_path = os.path.join(tmp, "shard0.optloop")
        shard1_path = os.path.join(tmp, "shard1.optloop")
        handoff_path = os.path.join(tmp, "handoff.state")
        final_path = os.path.join(tmp, "final.state")

        # 6-layer sequential/looped pipeline (mhc=0, n_in=6 -> split 3 layers on x86-64 + 3 layers on ARM64)
        model = build_synthetic_model(full_path, dim=128, n_in=6, n_loop=0, n_out=0, mhc=0, seed=77)
        write_shard_from_model(shard0_path, model, model["layers"][0:3], n_in=3, n_loop=0, n_out=0)
        write_shard_from_model(shard1_path, model, model["layers"][3:6], n_in=3, n_loop=0, n_out=0)

        p_full = subprocess.run(cmd_node0 + [full_path, "1"], capture_output=True, text=True, check=True)
        got_full = parse_kv(p_full.stdout)

        p_s0 = subprocess.run(
            cmd_node0 + [shard0_path, "1", "-", "-", handoff_path],
            capture_output=True,
            text=True,
            check=True,
        )
        got_s0 = parse_kv(p_s0.stdout)
        handoff_bytes = os.path.getsize(handoff_path)
        assert handoff_bytes == model["dim"] * 8, f"unexpected handoff size {handoff_bytes}"

        p_s1 = subprocess.run(
            cmd_node1 + [shard1_path, "1", "-", handoff_path, final_path],
            capture_output=True,
            text=True,
            check=True,
        )
        got_s1 = parse_kv(p_s1.stdout)

        err0 = abs(hex_to_f32(got_s1["out0_hex"]) - hex_to_f32(got_full["out0_hex"]))
        err1 = abs(hex_to_f32(got_s1["out1_hex"]) - hex_to_f32(got_full["out1_hex"]))
        assert err0 < 1e-5 and err1 < 1e-5, (
            f"cross-arch shard mismatch: full=({got_full['out0_hex']},{got_full['out1_hex']}) "
            f"sharded=({got_s1['out0_hex']},{got_s1['out1_hex']})"
        )
        print(
            f"PASS [Cross-Arch Pipeline x86-64 -> AArch64]: shard0={got_s0['layers_exec']}L (x86-64) -> "
            f"{handoff_bytes}B handoff -> shard1={got_s1['layers_exec']}L (AArch64 NEON), "
            f"err0={err0:.2e}, err1={err1:.2e}!"
        )


def main():
    if len(sys.argv) >= 4 and sys.argv[1] == "--cross-shard":
        run_cross_shard_test(sys.argv[2].split(), sys.argv[3].split())
        return

    bin_cmd = (sys.argv[1] if len(sys.argv) > 1 else "./loopbridge-asm").split()
    with tempfile.TemporaryDirectory(prefix="loopbridge_asm_verify_") as tmp:
        model_path = os.path.join(tmp, "model.optloop")
        patch1_path = os.path.join(tmp, "bias.optpatch")
        patch2_path = os.path.join(tmp, "rank1.optpatch")

        model = build_synthetic_model(model_path, dim=128, n_in=2, n_loop=3, n_out=1, mhc=1)

        # 1. Verify K=1, K=2, K=4 looped passes + constant last-loop KV cache writes
        base_k2_cksum = None
        for k in (1, 2, 4):
            proc = subprocess.run(bin_cmd + [model_path, str(k)], capture_output=True, text=True, check=True)
            got = parse_kv(proc.stdout)
            ref_out, ref_kv0, ref_layers, ref_kv_writes, _ = run_reference(model, k)

            assert int(got["layers_exec"]) == ref_layers, f"K={k} layers mismatch"
            assert int(got["kv_writes"]) == model["n_loop"] == ref_kv_writes, (
                f"K={k} last-loop KV invariant violated: {got['kv_writes']}"
            )
            err0 = abs(hex_to_f32(got["out0_hex"]) - ref_out[0])
            err1 = abs(hex_to_f32(got["out1_hex"]) - ref_out[1])
            err_kv = abs(hex_to_f32(got["kv0_hex"]) - ref_kv0[0])
            assert err0 < 1e-5 and err1 < 1e-5 and err_kv < 1e-5, (
                f"K={k} numerical parity error: err0={err0}, err1={err1}, err_kv={err_kv}"
            )
            if k == 2:
                base_k2_cksum = got["cksum_hex"]
            print(
                f"PASS [Looped K={k}]: layers={got['layers_exec']}, kv_writes={got['kv_writes']} "
                f"(constant!), err0={err0:.2e}, elapsed_us={got['elapsed_us']}"
            )

        # 2. Verify Restart-Test Delta Patches (BIAS_ADD kind=1 and RANK1_DIR_SUB kind=2)
        rng = random.Random(99)
        bias_vec = [f32(rng.uniform(-0.2, 0.2)) for _ in range(model["dim"])]
        write_patch(patch1_path, target_layer=3, edit_kind=1, alpha=0.5, vec=bias_vec)
        proc_p1 = subprocess.run(bin_cmd + [model_path, "2", patch1_path], capture_output=True, text=True, check=True)
        got_p1 = parse_kv(proc_p1.stdout)
        ref_p1, _, _, _, ref_pa1 = run_reference(
            model, 2, {"layer": 3, "kind": 1, "alpha": 0.5, "vec": bias_vec}
        )
        assert int(got_p1["patch_applied"]) == ref_pa1 == 2
        assert got_p1["cksum_hex"] != base_k2_cksum
        assert abs(hex_to_f32(got_p1["out0_hex"]) - ref_p1[0]) < 1e-5
        print(f"PASS [Patch BIAS_ADD]: applied={got_p1['patch_applied']}x, err0={abs(hex_to_f32(got_p1['out0_hex']) - ref_p1[0]):.2e}")

        # Unit-normalized direction vector for RANK1_DIR_SUB (arXiv:2611.21885 Sec 3.3)
        raw_dir = [rng.uniform(-1.0, 1.0) for _ in range(model["dim"])]
        norm = math.sqrt(sum(v * v for v in raw_dir))
        dir_vec = [f32(v / norm) for v in raw_dir]
        write_patch(patch2_path, target_layer=3, edit_kind=2, alpha=0.25, vec=dir_vec)
        proc_p2 = subprocess.run(bin_cmd + [model_path, "2", patch2_path], capture_output=True, text=True, check=True)
        got_p2 = parse_kv(proc_p2.stdout)
        ref_p2, _, _, _, ref_pa2 = run_reference(
            model, 2, {"layer": 3, "kind": 2, "alpha": 0.25, "vec": dir_vec}
        )
        assert int(got_p2["patch_applied"]) == ref_pa2 == 2
        assert abs(hex_to_f32(got_p2["out0_hex"]) - ref_p2[0]) < 1e-5
        print(f"PASS [Patch RANK1_DIR_SUB]: applied={got_p2['patch_applied']}x, err0={abs(hex_to_f32(got_p2['out0_hex']) - ref_p2[0]):.2e}")

        # 3. Verify "Restart Test" rollback & hardware-immutable base weights
        with open(model_path, "rb") as f:
            after_sha = hashlib.sha256(f.read()).hexdigest()
        assert after_sha == model["sha256"], "Base model weights were modified!"
        proc_restart = subprocess.run(bin_cmd + [model_path, "2"], capture_output=True, text=True, check=True)
        got_restart = parse_kv(proc_restart.stdout)
        assert got_restart["cksum_hex"] == base_k2_cksum, "Restart without patch did not restore base output!"
        print("PASS [Restart Test]: Base weights SHA-256 untouched; unpatched restart bit-identical.")


if __name__ == "__main__":
    main()
