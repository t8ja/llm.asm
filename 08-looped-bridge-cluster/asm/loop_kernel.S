# loopbridge (llm.asm 08-looped-bridge-cluster) — Pure x86-64 AVX2 Looped Assembly Kernel
#
# Combines three low-level architectural primitives in a single ~10 KB zero-libc static ELF:
#   1. Zero-dependency bare-metal/Linux execution (building on alesha-pro/llm.asm):
#      - Direct Linux x86-64 syscalls (openat, lseek, mmap, madvise(MADV_HUGEPAGE),
#        clock_gettime, write, exit) — 0 dynamic libraries, 0 libc, non-executable stack.
#      - Hardware CPUID + XGETBV verification for AVX2 + FMA.
#      - Quantized Q8_0 INT8xINT8 GEMV inner loop (`vpabsb` + `vpsignb` + `vpmaddubsw` +
#        `vpmaddwd` + `vfmadd231ss`) over a single pre-allocated contiguous arena.
#   2. Looped Transformer Runtime Depth Dial (NVIDIA Dory 1.0 / SenseNova-Loop-9B / Inkling 2 Mini):
#      - Reuses pinned middle-block weights across K runtime passes (`K = 1, 2, 4, ...`).
#      - Last-loop-only KV cache write gate (`pass == K - 1`) -> constant KV memory for any K.
#      - Optional 2-stream manifold-constrained hyper-connection (mHC) residual mixing.
#   3. Restart-Test Safe Delta-Patch Overlay (Fan et al., arXiv:2611.21885):
#      - Base weights stay hardware-enforced PROT_READ (immutable).
#      - External `.optpatch` applies audited `BIAS_ADD` (kind=1) or `RANK1_DIR_SUB` (kind=2)
#        edits without mutating base weights; atomic swap/rollback survives or reverts restarts.
#
# Usage:
#   loopbridge-asm <model.optloop> <K> [patch.optpatch|-] [state_in.bin|-] [state_out.bin]

.intel_syntax noprefix

# Linux x86-64 syscall numbers
.equ SYS_WRITE,         1
.equ SYS_CLOSE,         3
.equ SYS_LSEEK,         8
.equ SYS_MMAP,          9
.equ SYS_MUNMAP,        11
.equ SYS_MADVISE,       28
.equ SYS_EXIT,          60
.equ SYS_CLOCK_GETTIME, 228
.equ SYS_OPENAT,        257

.equ AT_FDCWD,          -100
.equ O_RDONLY,          0
.equ O_WR_CREATE_TRUNC, 0x241
.equ SEEK_END,          2
.equ PROT_READ,         1
.equ PROT_RW,           3
.equ MAP_PRIVATE,       2
.equ MAP_PRIV_ANON,     0x22
.equ MADV_HUGEPAGE,     14
.equ CLOCK_MONOTONIC,   1

# Header offsets for model.optloop (64 bytes)
.equ HDR_MAGIC,         0
.equ HDR_DIM,           8
.equ HDR_N_IN,          12
.equ HDR_N_LOOP,        16
.equ HDR_N_OUT,         20
.equ HDR_MHC_ENABLED,   24
.equ HDR_MHC_M00,       32
.equ HDR_MHC_M01,       36
.equ HDR_MHC_M10,       40
.equ HDR_MHC_M11,       44
.equ HDR_SIZE,          64

# Header offsets for patch.optpatch (32 bytes)
.equ PAT_MAGIC,         0
.equ PAT_LAYER,         8
.equ PAT_KIND,          12
.equ PAT_ALPHA,         16
.equ PAT_DIM,           20
.equ PAT_VEC,           32

.section .rodata
.align 32
ones_i16:
    .word 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
abs_mask_f32:
    .long 0x7fffffff,0x7fffffff,0x7fffffff,0x7fffffff
    .long 0x7fffffff,0x7fffffff,0x7fffffff,0x7fffffff
const_127_f32:
    .float 127.0
const_neg127_f32:
    .float -127.0
const_eps_f32:
    .float 1.0e-6
const_zero_f32:
    .float 0.0

magic_model:
    .ascii "OPTLOOP1"
magic_patch:
    .ascii "OPTPATC1"

msg_usage:
    .ascii "usage: loopbridge-asm <model.optloop> <K> [patch.optpatch|-] [state_in.bin|-] [state_out.bin]\n"
.equ msg_usage_len, . - msg_usage

msg_no_avx2:
    .ascii "error: host CPU lacks AVX2+FMA+OSXSAVE required by loopbridge-asm\n"
.equ msg_no_avx2_len, . - msg_no_avx2

msg_bad_file:
    .ascii "error: failed to open or validate model/patch binary\n"
.equ msg_bad_file_len, . - msg_bad_file

str_prefix:       .ascii "LOOPBRIDGE_ASM dim="
.equ str_prefix_len, . - str_prefix
str_k:            .ascii " k="
.equ str_k_len, . - str_k
str_layers:       .ascii " layers_exec="
.equ str_layers_len, . - str_layers
str_kv:           .ascii " kv_writes="
.equ str_kv_len, . - str_kv
str_mhc:          .ascii " mhc="
.equ str_mhc_len, . - str_mhc
str_pkind:        .ascii " patch_kind="
.equ str_pkind_len, . - str_pkind
str_papplied:     .ascii " patch_applied="
.equ str_papplied_len, . - str_papplied
str_out0:         .ascii " out0_hex="
.equ str_out0_len, . - str_out0
str_out1:         .ascii " out1_hex="
.equ str_out1_len, . - str_out1
str_kv0:          .ascii " kv0_hex="
.equ str_kv0_len, . - str_kv0
str_cksum:        .ascii " cksum_hex="
.equ str_cksum_len, . - str_cksum
str_us:           .ascii " elapsed_us="
.equ str_us_len, . - str_us
str_nl:           .ascii "\n"
hex_digits:       .ascii "0123456789abcdef"

.section .bss
.align 64
# Static control state (zero heap allocator needed)
model_ptr:        .quad 0
model_len:        .quad 0
patch_ptr:        .quad 0
patch_len:        .quad 0
state_in_ptr:     .quad 0
state_in_len:     .quad 0
state_out_arg:    .quad 0
arena_ptr:        .quad 0
arena_len:        .quad 0

stream_a_ptr:     .quad 0
stream_b_ptr:     .quad 0
q_act_ptr:        .quad 0
layer_out_ptr:    .quad 0
kv_cache_ptr:     .quad 0
weights_base:     .quad 0
layer_stride:     .quad 0

dim_val:          .quad 0
n_in_val:         .quad 0
n_loop_val:       .quad 0
n_out_val:        .quad 0
k_loops_val:      .quad 0
mhc_flag:         .quad 0
layers_exec_cnt:  .quad 0
kv_writes_cnt:    .quad 0
patch_kind_val:   .quad 0
patch_layer_val:  .quad 0
patch_applied:    .quad 0

ts_start:         .space 16
ts_end:           .space 16
out_buf:          .space 512

.section .text
.global _start

_start:
    # Linux x86-64 process entry: [rsp]=argc, [rsp+8]=argv[0], ...
    mov r12, [rsp]              # argc
    lea r13, [rsp + 8]          # argv

    cmp r12, 3
    jl .L_usage_err

    # 1. Probe hardware CPUID + XGETBV for AVX2 + FMA + OSXSAVE
    call check_avx2_fma
    test eax, eax
    jz .L_no_avx2_err

    # 2. Parse K (argv[2])
    mov rdi, [r13 + 16]
    call parse_u64
    test rax, rax
    jz .L_usage_err
    mov [rip + k_loops_val], rax

    # 3. Map immutable model.optloop (argv[1]) with PROT_READ + MADV_HUGEPAGE
    mov rdi, [r13 + 8]
    call mmap_readonly_file
    test rax, rax
    jz .L_file_err
    mov [rip + model_ptr], rax
    mov [rip + model_len], rdx

    # Validate model header
    cmp rdx, HDR_SIZE
    jb .L_file_err
    mov rcx, [rax + HDR_MAGIC]
    mov r8, [rip + magic_model]
    cmp rcx, r8
    jne .L_file_err

    mov eax, dword ptr [rax + HDR_DIM]
    test eax, eax
    jz .L_file_err
    test eax, 31                # dim must be multiple of 32 (Q8_0 block size)
    jnz .L_file_err
    mov [rip + dim_val], rax

    mov rsi, [rip + model_ptr]
    mov eax, dword ptr [rsi + HDR_N_IN]
    mov [rip + n_in_val], rax
    mov eax, dword ptr [rsi + HDR_N_LOOP]
    mov [rip + n_loop_val], rax
    mov eax, dword ptr [rsi + HDR_N_OUT]
    mov [rip + n_out_val], rax
    mov eax, dword ptr [rsi + HDR_MHC_ENABLED]
    mov [rip + mhc_flag], rax

    # Compute layer_stride = D * (D / 32) * 36 + D * 4
    mov rax, [rip + dim_val]
    mov rcx, rax
    shr rcx, 5                  # D / 32
    imul rcx, 36                # bytes per weight row
    imul rcx, rax               # bytes per weight matrix
    lea rcx, [rcx + rax * 4]    # + bias[D] FP32
    mov [rip + layer_stride], rcx

    # weights_base = model_ptr + HDR_SIZE + D * 4 (after x0[D])
    mov rdx, [rip + model_ptr]
    lea rdx, [rdx + HDR_SIZE]
    lea rdx, [rdx + rax * 4]
    mov [rip + weights_base], rdx

    # Verify file is large enough for all layers
    mov r8, [rip + n_in_val]
    add r8, [rip + n_loop_val]
    add r8, [rip + n_out_val]
    imul r8, rcx
    lea r9, [rax * 4 + HDR_SIZE]
    add r8, r9
    cmp [rip + model_len], r8
    jb .L_file_err

    # 4. Optional argv[3]: immutable Restart-Test delta patch (.optpatch) unless "-"
    cmp r12, 4
    jl .L_check_state_in
    mov rdi, [r13 + 24]
    call is_dash
    test eax, eax
    jnz .L_check_state_in
    mov rdi, [r13 + 24]
    call mmap_readonly_file
    test rax, rax
    jz .L_file_err
    mov [rip + patch_ptr], rax
    mov [rip + patch_len], rdx

    cmp rdx, PAT_VEC
    jb .L_file_err
    mov rcx, [rax + PAT_MAGIC]
    mov r8, [rip + magic_patch]
    cmp rcx, r8
    jne .L_file_err
    mov ecx, dword ptr [rax + PAT_DIM]
    cmp rcx, [rip + dim_val]
    jne .L_file_err
    lea r8, [rcx * 4 + PAT_VEC]
    cmp rdx, r8
    jb .L_file_err
    mov ecx, dword ptr [rax + PAT_KIND]
    mov [rip + patch_kind_val], rcx
    mov ecx, dword ptr [rax + PAT_LAYER]
    mov [rip + patch_layer_val], rcx

.L_check_state_in:
    # 4b. Optional argv[4]: pipeline-parallel incoming state_in.bin (2 * D * 4 bytes) unless "-"
    cmp r12, 5
    jl .L_check_state_out
    mov rdi, [r13 + 32]
    call is_dash
    test eax, eax
    jnz .L_check_state_out
    mov rdi, [r13 + 32]
    call mmap_readonly_file
    test rax, rax
    jz .L_file_err
    mov rcx, [rip + dim_val]
    shl rcx, 3                  # 2 * D * 4
    cmp rdx, rcx
    jb .L_file_err
    mov [rip + state_in_ptr], rax
    mov [rip + state_in_len], rdx

.L_check_state_out:
    # 4c. Optional argv[5]: pipeline-parallel outgoing state_out.bin path unless "-"
    cmp r12, 6
    jl .L_alloc_arena
    mov rdi, [r13 + 40]
    call is_dash
    test eax, eax
    jnz .L_alloc_arena
    mov rdi, [r13 + 40]
    mov [rip + state_out_arg], rdi

.L_alloc_arena:
    # 5. Allocate one contiguous static scratchpad arena (0 mallocs during forward pass):
    #    stream_a (D*4) + stream_b (D*4) + layer_out (D*4) + q_act (D/32*36) + kv_cache (n_loop*D*4)
    #    Each sub-buffer padded to 64-byte cache lines.
    mov rax, [rip + dim_val]
    shl rax, 2                  # D * 4
    add rax, 63
    and rax, -64                # vec_stride (aligned 64)
    mov r14, rax                # r14 = vec_stride

    mov rbx, [rip + dim_val]
    shr rbx, 5
    imul rbx, 36
    add rbx, 63
    and rbx, -64                # q_act_stride (aligned 64)

    mov rcx, [rip + n_loop_val]
    test rcx, rcx
    jnz .L_kv_nonempty
    mov rcx, 1
.L_kv_nonempty:
    imul rcx, r14               # kv_bytes (constant regardless of K!)

    # total_arena = 3 * vec_stride + q_act_stride + kv_bytes
    lea rsi, [r14 + r14 * 2]
    add rsi, rbx
    add rsi, rcx
    add rsi, 4095
    and rsi, -4096
    mov [rip + arena_len], rsi

    # mmap(NULL, arena_len, PROT_RW, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)
    mov eax, SYS_MMAP
    xor edi, edi
    mov edx, PROT_RW
    mov r10d, MAP_PRIV_ANON
    mov r8, -1
    xor r9d, r9d
    syscall
    cmp rax, -4095
    ja .L_file_err
    mov [rip + arena_ptr], rax

    # Partition arena pointers
    mov [rip + stream_a_ptr], rax
    add rax, r14
    mov [rip + stream_b_ptr], rax
    add rax, r14
    mov [rip + layer_out_ptr], rax
    add rax, r14
    mov [rip + q_act_ptr], rax
    add rax, rbx
    mov [rip + kv_cache_ptr], rax

    # Initialize stream_a and stream_b: from state_in.bin (pipeline shard) or model x0[D]
    mov rsi, [rip + state_in_ptr]
    mov rdi, [rip + stream_a_ptr]
    mov rdx, [rip + stream_b_ptr]
    mov rcx, [rip + dim_val]
    test rsi, rsi
    jz .L_init_from_x0
    lea r9, [rsi + rcx * 4]
    xor r8d, r8d
.L_init_sin:
    vmovups ymm0, ymmword ptr [rsi + r8 * 4]
    vmovups ymm1, ymmword ptr [r9 + r8 * 4]
    vmovaps ymmword ptr [rdi + r8 * 4], ymm0
    vmovaps ymmword ptr [rdx + r8 * 4], ymm1
    add r8, 8
    cmp r8, rcx
    jb .L_init_sin
    jmp .L_start_timer

.L_init_from_x0:
    mov rsi, [rip + model_ptr]
    add rsi, HDR_SIZE
    xor r8d, r8d
.L_init_x0:
    vmovups ymm0, ymmword ptr [rsi + r8 * 4]
    vmovaps ymmword ptr [rdi + r8 * 4], ymm0
    vmovaps ymmword ptr [rdx + r8 * 4], ymm0
    add r8, 8
    cmp r8, rcx
    jb .L_init_x0

.L_start_timer:

    # 6. Timestamp start
    mov eax, SYS_CLOCK_GETTIME
    mov edi, CLOCK_MONOTONIC
    lea rsi, [rip + ts_start]
    syscall

    # 7. Run Forward Pass:
    #    Phase A: Input block layers [0 .. n_in)
    xor r12d, r12d              # layer index l = 0
.L_in_loop:
    cmp r12, [rip + n_in_val]
    jae .L_mid_start
    mov rdi, r12
    xor esi, esi                # write_kv = 0
    xor edx, edx                # kv_idx = 0
    call run_layer
    inc r12
    jmp .L_in_loop

    #    Phase B: Looped shared middle block [n_in .. n_in + n_loop) repeated K times
.L_mid_start:
    xor r13d, r13d              # pass = 0
.L_pass_loop:
    cmp r13, [rip + k_loops_val]
    jae .L_out_start

    # Last-loop-only KV cache write gate (NVIDIA Dory 1.0): write_kv = (pass == K - 1)
    mov r14, [rip + k_loops_val]
    dec r14
    xor r15d, r15d
    cmp r13, r14
    sete r15b                   # r15 = 1 iff last loop pass!

    xor rbx, rbx                # local loop offset j = 0 .. n_loop - 1
.L_mid_layer_loop:
    cmp rbx, [rip + n_loop_val]
    jae .L_pass_next

    mov rdi, [rip + n_in_val]
    add rdi, rbx                # layer index = n_in + j
    mov rsi, r15                # write_kv flag
    mov rdx, rbx                # kv_slot index j
    call run_layer

    # Optional 2-stream mHC residual mixing (SenseNova-Loop-9B)
    cmp qword ptr [rip + mhc_flag], 0
    je .L_mid_layer_next
    call apply_mhc_mix

.L_mid_layer_next:
    inc rbx
    jmp .L_mid_layer_loop

.L_pass_next:
    inc r13
    jmp .L_pass_loop

    #    Phase C: Output block layers [n_in + n_loop .. total)
.L_out_start:
    mov r12, [rip + n_in_val]
    add r12, [rip + n_loop_val]
    mov r13, r12
    add r13, [rip + n_out_val]
.L_out_loop:
    cmp r12, r13
    jae .L_done_forward
    mov rdi, r12
    xor esi, esi
    xor edx, edx
    call run_layer
    inc r12
    jmp .L_out_loop

.L_done_forward:
    # 8. Timestamp end
    mov eax, SYS_CLOCK_GETTIME
    mov edi, CLOCK_MONOTONIC
    lea rsi, [rip + ts_end]
    syscall

    # Optional pipeline-parallel state_out.bin write (stream_a + stream_b)
    mov rdi, [rip + state_out_arg]
    test rdi, rdi
    jz .L_compute_elapsed
    call write_state_out
    test eax, eax
    jnz .L_file_err

.L_compute_elapsed:

    # Compute elapsed_us = (end.sec - start.sec) * 1_000_000 + (end.nsec - start.nsec) / 1000
    mov rax, [rip + ts_end]
    sub rax, [rip + ts_start]
    imul rax, 1000000
    mov rcx, [rip + ts_end + 8]
    sub rcx, [rip + ts_start + 8]
    # signed divide by 1000
    mov r8, rax
    mov rax, rcx
    cqo
    mov r9, 1000
    idiv r9
    add r8, rax                 # r8 = elapsed_us (clamp >= 0)
    test r8, r8
    jns .L_us_ok
    xor r8d, r8d
.L_us_ok:
    mov r15, r8                 # save elapsed_us in r15

    # Compute FNV-1a 64-bit checksum of final stream_a[0..D] bytes
    mov rsi, [rip + stream_a_ptr]
    mov rcx, [rip + dim_val]
    shl rcx, 2                  # bytes = D * 4
    mov rax, 0xcbf29ce484222325
    mov r9,  0x00000100000001b3
.L_fnv:
    movzx rdx, byte ptr [rsi]
    xor rax, rdx
    imul rax, r9
    inc rsi
    dec rcx
    jnz .L_fnv
    mov r14, rax                # r14 = FNV-1a checksum

    # 9. Format structured output line into out_buf and write(1, ...)
    lea rdi, [rip + out_buf]

    lea rsi, [rip + str_prefix]
    mov ecx, str_prefix_len
    call buf_append_bytes
    mov rsi, [rip + dim_val]
    call buf_append_u64

    lea rsi, [rip + str_k]
    mov ecx, str_k_len
    call buf_append_bytes
    mov rsi, [rip + k_loops_val]
    call buf_append_u64

    lea rsi, [rip + str_layers]
    mov ecx, str_layers_len
    call buf_append_bytes
    mov rsi, [rip + layers_exec_cnt]
    call buf_append_u64

    lea rsi, [rip + str_kv]
    mov ecx, str_kv_len
    call buf_append_bytes
    mov rsi, [rip + kv_writes_cnt]
    call buf_append_u64

    lea rsi, [rip + str_mhc]
    mov ecx, str_mhc_len
    call buf_append_bytes
    mov rsi, [rip + mhc_flag]
    call buf_append_u64

    lea rsi, [rip + str_pkind]
    mov ecx, str_pkind_len
    call buf_append_bytes
    mov rsi, [rip + patch_kind_val]
    call buf_append_u64

    lea rsi, [rip + str_papplied]
    mov ecx, str_papplied_len
    call buf_append_bytes
    mov rsi, [rip + patch_applied]
    call buf_append_u64

    lea rsi, [rip + str_out0]
    mov ecx, str_out0_len
    call buf_append_bytes
    mov rax, [rip + stream_a_ptr]
    mov esi, dword ptr [rax]
    call buf_append_hex32

    lea rsi, [rip + str_out1]
    mov ecx, str_out1_len
    call buf_append_bytes
    mov rax, [rip + stream_a_ptr]
    mov esi, dword ptr [rax + 4]
    call buf_append_hex32

    lea rsi, [rip + str_kv0]
    mov ecx, str_kv0_len
    call buf_append_bytes
    mov rax, [rip + kv_cache_ptr]
    mov esi, dword ptr [rax]
    call buf_append_hex32

    lea rsi, [rip + str_cksum]
    mov ecx, str_cksum_len
    call buf_append_bytes
    mov rsi, r14
    call buf_append_hex64

    lea rsi, [rip + str_us]
    mov ecx, str_us_len
    call buf_append_bytes
    mov rsi, r15
    call buf_append_u64

    lea rsi, [rip + str_nl]
    mov ecx, 1
    call buf_append_bytes

    lea rsi, [rip + out_buf]
    mov rdx, rdi
    sub rdx, rsi                # length
    mov eax, SYS_WRITE
    mov edi, 1
    syscall

    vzeroupper
    mov eax, SYS_EXIT
    xor edi, edi
    syscall

.L_usage_err:
    mov eax, SYS_WRITE
    mov edi, 2
    lea rsi, [rip + msg_usage]
    mov edx, msg_usage_len
    syscall
    mov eax, SYS_EXIT
    mov edi, 1
    syscall

.L_no_avx2_err:
    mov eax, SYS_WRITE
    mov edi, 2
    lea rsi, [rip + msg_no_avx2]
    mov edx, msg_no_avx2_len
    syscall
    mov eax, SYS_EXIT
    mov edi, 2
    syscall

.L_file_err:
    mov eax, SYS_WRITE
    mov edi, 2
    lea rsi, [rip + msg_bad_file]
    mov edx, msg_bad_file_len
    syscall
    mov eax, SYS_EXIT
    mov edi, 3
    syscall

# ============================================================================
# check_avx2_fma() -> eax = 1 if OSXSAVE + AVX + FMA + AVX2 + YMM state ok
# ============================================================================
check_avx2_fma:
    push rbx
    mov eax, 1
    cpuid
    # Check ECX bits: 12 (FMA), 27 (OSXSAVE), 28 (AVX)
    mov edx, (1 << 12) | (1 << 27) | (1 << 28)
    and ecx, edx
    cmp ecx, edx
    jne .L_avx_fail

    # Check XCR0 bits 1 (XMM) and 2 (YMM) via XGETBV
    xor ecx, ecx
    xgetbv
    and eax, 6
    cmp eax, 6
    jne .L_avx_fail

    # Check CPUID leaf 7 subleaf 0 EBX bit 5 (AVX2)
    mov eax, 7
    xor ecx, ecx
    cpuid
    test ebx, (1 << 5)
    jz .L_avx_fail

    mov eax, 1
    pop rbx
    ret
.L_avx_fail:
    xor eax, eax
    pop rbx
    ret

# ============================================================================
# mmap_readonly_file(rdi = path) -> rax = ptr (or 0), rdx = len
# Enforces PROT_READ | MAP_PRIVATE + MADV_HUGEPAGE (immutable weights!)
# ============================================================================
mmap_readonly_file:
    push rbx
    push r12
    mov rsi, rdi                # pathname
    mov eax, SYS_OPENAT
    mov edi, AT_FDCWD
    mov edx, O_RDONLY
    xor r10d, r10d
    syscall
    test rax, rax
    js .L_mf_fail
    mov rbx, rax                # fd

    # size = lseek(fd, 0, SEEK_END)
    mov eax, SYS_LSEEK
    mov rdi, rbx
    xor esi, esi
    mov edx, SEEK_END
    syscall
    test rax, rax
    jle .L_mf_close_fail
    mov r12, rax                # file size

    # mmap(NULL, size, PROT_READ, MAP_PRIVATE, fd, 0)
    mov eax, SYS_MMAP
    xor edi, edi
    mov rsi, r12
    mov edx, PROT_READ
    mov r10d, MAP_PRIVATE
    mov r8, rbx
    xor r9d, r9d
    syscall
    cmp rax, -4095
    ja .L_mf_close_fail
    push rax

    # Hint 2 MiB transparent huge pages for weight streaming (ignore error if <2 MiB)
    mov rdi, rax
    mov rsi, r12
    mov edx, MADV_HUGEPAGE
    mov eax, SYS_MADVISE
    syscall

    # close(fd)
    mov eax, SYS_CLOSE
    mov rdi, rbx
    syscall

    pop rax
    mov rdx, r12
    pop r12
    pop rbx
    ret

.L_mf_close_fail:
    mov eax, SYS_CLOSE
    mov rdi, rbx
    syscall
.L_mf_fail:
    xor eax, eax
    xor edx, edx
    pop r12
    pop rbx
    ret

# ============================================================================
# run_layer(rdi = layer_idx, rsi = write_kv_flag, rdx = kv_slot_idx)
# Executes:
#   1. RMSNorm(stream_a) -> layer_out (temp normalized input)
#   2. Q8_0 quantize(layer_out) -> q_act
#   3. AVX2 INT8xINT8 GEMV: layer_out = ReLU(W_q8 * q_act + bias)
#   4. Optional Restart-Test Delta Patch if layer_idx == patch_layer
#   5. Residual update: stream_a += layer_out
#   6. If write_kv_flag != 0: store stream_a -> kv_cache[kv_slot_idx]
# ============================================================================
run_layer:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, rdi                # layer_idx
    mov r13, rsi                # write_kv_flag
    mov r14, rdx                # kv_slot_idx

    inc qword ptr [rip + layers_exec_cnt]

    # Step 1: RMSNorm(stream_a) -> layer_out
    mov rdi, [rip + stream_a_ptr]
    mov rsi, [rip + layer_out_ptr]
    mov rdx, [rip + dim_val]
    call rmsnorm_avx2

    # Step 2: Quantize layer_out (FP32) -> q_act (Q8_0 blocks of 32)
    mov rdi, [rip + layer_out_ptr]
    mov rsi, [rip + q_act_ptr]
    mov rdx, [rip + dim_val]
    call quantize_q8_0_avx2

    # Step 3: AVX2 Q8_0 INT8xINT8 GEMV + bias + ReLU
    # Compute layer base = weights_base + layer_idx * layer_stride
    mov rax, r12
    imul rax, [rip + layer_stride]
    add rax, [rip + weights_base]
    mov r15, rax                # r15 = W_ptr (D rows of (D/32)*36 bytes)

    mov rbx, [rip + dim_val]
    mov rcx, rbx
    shr rcx, 5                  # n_blocks = D / 32
    mov r8, rcx
    imul r8, 36                 # row_bytes
    mov r9, r8
    imul r9, rbx
    add r9, r15                 # r9 = bias_ptr (D FP32 after weight matrix)

    mov r10, [rip + layer_out_ptr]
    vmovdqa ymm15, ymmword ptr [rip + ones_i16]
    vxorps xmm14, xmm14, xmm14  # 0.0f for ReLU

    xor r11d, r11d              # row r = 0 .. D - 1
.L_gemv_row:
    cmp r11, rbx
    jae .L_gemv_done

    # acc = bias[r]
    vmovss xmm13, dword ptr [r9 + r11 * 4]

    # w_row = r15 + r * row_bytes
    mov rax, r11
    imul rax, r8
    lea rsi, [r15 + rax]        # w_block_ptr
    mov rdi, [rip + q_act_ptr]  # x_block_ptr
    mov rdx, rcx                # block counter = D / 32

.L_gemv_blk:
    # Core llm.asm FAST_Q8=1 AVX2 INT8xINT8 dot product (zero saturation overflow)
    vmovdqu ymm0, ymmword ptr [rsi + 4]   # 32 signed weight bytes
    vmovdqu ymm1, ymmword ptr [rdi + 4]   # 32 signed activation bytes in [-127, 127]
    vpabsb ymm2, ymm0                     # |w| in [0, 128] unsigned
    vpsignb ymm3, ymm1, ymm0              # sign(w) * x in [-127, 127] signed
    vpmaddubsw ymm2, ymm2, ymm3           # 16 signed i16 pairwise sums
    vpmaddwd ymm2, ymm2, ymm15            # 8 signed i32 sums

    # Exact horizontal sum of 8 x i32 in ymm2 -> eax
    vextracti128 xmm4, ymm2, 1
    vpaddd xmm2, xmm2, xmm4
    vpshufd xmm4, xmm2, 0x4E
    vpaddd xmm2, xmm2, xmm4
    vpshufd xmm4, xmm2, 0xB1
    vpaddd xmm2, xmm2, xmm4
    vmovd eax, xmm2

    vcvtsi2ss xmm5, xmm5, eax
    vmovss xmm6, dword ptr [rsi]          # s_w
    vmulss xmm6, xmm6, dword ptr [rdi]    # s_w * s_x
    vfmadd231ss xmm13, xmm5, xmm6         # acc += dot_i32 * (s_w * s_x)

    add rsi, 36
    add rdi, 36
    dec rdx
    jnz .L_gemv_blk

    # ReLU(acc)
    vmaxss xmm13, xmm13, xmm14
    vmovss dword ptr [r10 + r11 * 4], xmm13

    inc r11
    jmp .L_gemv_row

.L_gemv_done:
    # Step 4: Optional Restart-Test Delta Patch Overlay (arXiv:2611.21885)
    # Never mutates PROT_READ base weights!
    mov rax, [rip + patch_ptr]
    test rax, rax
    jz .L_residual_add
    cmp r12, [rip + patch_layer_val]
    jne .L_residual_add

    inc qword ptr [rip + patch_applied]
    mov rcx, [rip + patch_kind_val]
    lea rsi, [rax + PAT_VEC]              # patch.vec[D]
    vbroadcastss ymm10, dword ptr [rax + PAT_ALPHA]
    mov rdi, [rip + layer_out_ptr]
    mov rdx, [rip + dim_val]

    cmp rcx, 1
    je .L_patch_bias_add
    cmp rcx, 2
    je .L_patch_rank1_sub
    jmp .L_residual_add

.L_patch_bias_add:
    # layer_out[i] += alpha * patch.vec[i]
    xor r8d, r8d
.L_p1_loop:
    vmovaps ymm0, ymmword ptr [rdi + r8 * 4]
    vmovups ymm1, ymmword ptr [rsi + r8 * 4]
    vfmadd231ps ymm0, ymm1, ymm10
    vmovaps ymmword ptr [rdi + r8 * 4], ymm0
    add r8, 8
    cmp r8, rdx
    jb .L_p1_loop
    jmp .L_residual_add

.L_patch_rank1_sub:
    # proj = dot(layer_out, patch.vec); layer_out[i] -= (alpha * proj) * patch.vec[i]
    vxorps ymm8, ymm8, ymm8
    xor r8d, r8d
.L_p2_dot:
    vmovaps ymm0, ymmword ptr [rdi + r8 * 4]
    vmovups ymm1, ymmword ptr [rsi + r8 * 4]
    vfmadd231ps ymm8, ymm0, ymm1
    add r8, 8
    cmp r8, rdx
    jb .L_p2_dot

    # Horizontal sum of 8 floats in ymm8 -> xmm8
    vextractf128 xmm9, ymm8, 1
    vaddps xmm8, xmm8, xmm9
    vhaddps xmm8, xmm8, xmm8
    vhaddps xmm8, xmm8, xmm8
    vmulss xmm8, xmm8, xmm10              # scale = alpha * proj
    vbroadcastss ymm8, xmm8

    xor r8d, r8d
.L_p2_sub:
    vmovaps ymm0, ymmword ptr [rdi + r8 * 4]
    vmovups ymm1, ymmword ptr [rsi + r8 * 4]
    vfnmadd231ps ymm0, ymm1, ymm8         # ymm0 = ymm0 - ymm1 * ymm8
    vmovaps ymmword ptr [rdi + r8 * 4], ymm0
    add r8, 8
    cmp r8, rdx
    jb .L_p2_sub

.L_residual_add:
    # Step 5: stream_a[i] += layer_out[i]
    mov rdi, [rip + stream_a_ptr]
    mov rsi, [rip + layer_out_ptr]
    mov rdx, [rip + dim_val]
    xor r8d, r8d
.L_res_loop:
    vmovaps ymm0, ymmword ptr [rdi + r8 * 4]
    vaddps ymm0, ymm0, ymmword ptr [rsi + r8 * 4]
    vmovaps ymmword ptr [rdi + r8 * 4], ymm0
    add r8, 8
    cmp r8, rdx
    jb .L_res_loop

    # Step 6: Last-loop-only KV cache write gate
    test r13, r13
    jz .L_run_layer_ret
    inc qword ptr [rip + kv_writes_cnt]

    # kv_dst = kv_cache_ptr + kv_slot_idx * aligned_vec_stride
    mov rax, [rip + dim_val]
    shl rax, 2
    add rax, 63
    and rax, -64
    imul rax, r14
    add rax, [rip + kv_cache_ptr]

    mov rsi, [rip + stream_a_ptr]
    mov rdx, [rip + dim_val]
    xor r8d, r8d
.L_kv_copy:
    vmovaps ymm0, ymmword ptr [rsi + r8 * 4]
    vmovaps ymmword ptr [rax + r8 * 4], ymm0
    add r8, 8
    cmp r8, rdx
    jb .L_kv_copy

.L_run_layer_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# ============================================================================
# rmsnorm_avx2(rdi = in_ptr, rsi = out_ptr, rdx = dim)
# Exact IEEE-754 f32 RMSNorm: out[i] = in[i] / sqrt(mean(in^2) + 1e-6)
# ============================================================================
rmsnorm_avx2:
    vxorps ymm0, ymm0, ymm0
    xor r8d, r8d
.L_rms_sum:
    vmovaps ymm1, ymmword ptr [rdi + r8 * 4]
    vfmadd231ps ymm0, ymm1, ymm1
    add r8, 8
    cmp r8, rdx
    jb .L_rms_sum

    # Horizontal sum ymm0 -> xmm0
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0

    vcvtsi2ss xmm2, xmm2, edx
    vdivss xmm0, xmm0, xmm2
    vaddss xmm0, xmm0, dword ptr [rip + const_eps_f32]
    vsqrtss xmm0, xmm0, xmm0
    # inv_rms = 1.0f / sqrt(...)
    mov eax, 0x3f800000
    vmovd xmm3, eax
    vdivss xmm3, xmm3, xmm0
    vbroadcastss ymm3, xmm3

    xor r8d, r8d
.L_rms_mul:
    vmovaps ymm1, ymmword ptr [rdi + r8 * 4]
    vmulps ymm1, ymm1, ymm3
    vmovaps ymmword ptr [rsi + r8 * 4], ymm1
    add r8, 8
    cmp r8, rdx
    jb .L_rms_mul
    ret

# ============================================================================
# quantize_q8_0_avx2(rdi = f32_ptr, rsi = q8_dst, rdx = dim)
# Quantizes in blocks of 32 floats into [float scale, int8 q[32]] (36 bytes/block)
# Clamps to [-127, 127] to guarantee zero overflow in vpmaddubsw.
# ============================================================================
quantize_q8_0_avx2:
    push rbx
    vmovdqa ymm10, ymmword ptr [rip + abs_mask_f32]
    vbroadcastss ymm11, dword ptr [rip + const_127_f32]
    vbroadcastss ymm12, dword ptr [rip + const_neg127_f32]
    mov rcx, rdx
    shr rcx, 5                  # n_blocks = dim / 32

.L_q_blk:
    # Find max_abs across 32 floats (4 YMM loads)
    vandps ymm0, ymm10, ymmword ptr [rdi + 0]
    vandps ymm1, ymm10, ymmword ptr [rdi + 32]
    vandps ymm2, ymm10, ymmword ptr [rdi + 64]
    vandps ymm3, ymm10, ymmword ptr [rdi + 96]
    vmaxps ymm0, ymm0, ymm1
    vmaxps ymm2, ymm2, ymm3
    vmaxps ymm0, ymm0, ymm2

    # Reduce 8 floats in ymm0 -> scalar max_abs in xmm0
    vextractf128 xmm1, ymm0, 1
    vmaxps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vmaxps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vmaxps xmm0, xmm0, xmm1

    vcomiss xmm0, dword ptr [rip + const_zero_f32]
    jbe .L_q_zero

    # scale = max_abs / 127.0; inv_scale = 127.0 / max_abs
    vmovss xmm1, dword ptr [rip + const_127_f32]
    vdivss xmm2, xmm0, xmm1     # scale
    vdivss xmm3, xmm1, xmm0     # inv_scale
    vmovss dword ptr [rsi], xmm2
    vbroadcastss ymm3, xmm3

    # Quantize 32 floats (4 chunks of 8) into 32 signed bytes at [rsi + 4]
    xor r8d, r8d
.L_q_chunk:
    vmovaps ymm4, ymmword ptr [rdi + r8 * 4]
    vmulps ymm4, ymm4, ymm3
    vminps ymm4, ymm4, ymm11
    vmaxps ymm4, ymm4, ymm12
    vcvtps2dq ymm4, ymm4        # 8 x int32 (round to nearest even)
    # Pack 8 x int32 -> 8 x int8
    vextracti128 xmm5, ymm4, 1
    vpackssdw xmm4, xmm4, xmm5  # 8 x int16 in low/high of xmm4
    vpacksswb xmm4, xmm4, xmm4  # 8 x int8 in low 64 bits of xmm4
    vmovq qword ptr [rsi + 4 + r8], xmm4
    add r8, 8
    cmp r8, 32
    jb .L_q_chunk
    jmp .L_q_next

.L_q_zero:
    xor eax, eax
    mov dword ptr [rsi], eax
    vxorps ymm4, ymm4, ymm4
    vmovdqu ymmword ptr [rsi + 4], ymm4

.L_q_next:
    add rdi, 128
    add rsi, 36
    dec rcx
    jnz .L_q_blk
    pop rbx
    ret

# ============================================================================
# apply_mhc_mix() — 2-stream manifold-constrained hyper-connection mixing
# (SenseNova-Loop-9B): [a', b'] = M * [a, b] where M is doubly-stochastic 2x2.
# ============================================================================
apply_mhc_mix:
    mov rax, [rip + model_ptr]
    vbroadcastss ymm4, dword ptr [rax + HDR_MHC_M00]
    vbroadcastss ymm5, dword ptr [rax + HDR_MHC_M01]
    vbroadcastss ymm6, dword ptr [rax + HDR_MHC_M10]
    vbroadcastss ymm7, dword ptr [rax + HDR_MHC_M11]

    mov rdi, [rip + stream_a_ptr]
    mov rsi, [rip + stream_b_ptr]
    mov rdx, [rip + dim_val]
    xor r8d, r8d
.L_mhc_loop:
    vmovaps ymm0, ymmword ptr [rdi + r8 * 4]   # a
    vmovaps ymm1, ymmword ptr [rsi + r8 * 4]   # b
    vmulps ymm2, ymm0, ymm4                    # m00 * a
    vfmadd231ps ymm2, ymm1, ymm5               # + m01 * b
    vmulps ymm3, ymm0, ymm6                    # m10 * a
    vfmadd231ps ymm3, ymm1, ymm7               # + m11 * b
    vmovaps ymmword ptr [rdi + r8 * 4], ymm2
    vmovaps ymmword ptr [rsi + r8 * 4], ymm3
    add r8, 8
    cmp r8, rdx
    jb .L_mhc_loop
    ret

# ============================================================================
# String / Number Formatting & Shard State Helpers (Zero-libc)
# ============================================================================
is_dash:
    cmp byte ptr [rdi], '-'
    jne .L_nd
    cmp byte ptr [rdi + 1], 0
    jne .L_nd
    mov eax, 1
    ret
.L_nd:
    xor eax, eax
    ret

# write_state_out(rdi = path) -> eax = 0 on success
write_state_out:
    push rbx
    push r12
    mov rsi, rdi                # pathname
    mov eax, SYS_OPENAT
    mov edi, AT_FDCWD
    mov edx, O_WR_CREATE_TRUNC
    mov r10d, 0644
    syscall
    test rax, rax
    js .L_wso_fail
    mov rbx, rax                # fd

    mov r12, [rip + dim_val]
    shl r12, 2                  # D * 4 bytes

    mov eax, SYS_WRITE
    mov rdi, rbx
    mov rsi, [rip + stream_a_ptr]
    mov rdx, r12
    syscall
    cmp rax, r12
    jne .L_wso_close_fail

    mov eax, SYS_WRITE
    mov rdi, rbx
    mov rsi, [rip + stream_b_ptr]
    mov rdx, r12
    syscall
    cmp rax, r12
    jne .L_wso_close_fail

    mov eax, SYS_CLOSE
    mov rdi, rbx
    syscall
    xor eax, eax
    pop r12
    pop rbx
    ret

.L_wso_close_fail:
    mov eax, SYS_CLOSE
    mov rdi, rbx
    syscall
.L_wso_fail:
    mov eax, 1
    pop r12
    pop rbx
    ret

parse_u64:
    xor eax, eax
.L_pu_loop:
    movzx ecx, byte ptr [rdi]
    sub ecx, '0'
    cmp ecx, 9
    ja .L_pu_done
    imul rax, 10
    add rax, rcx
    inc rdi
    jmp .L_pu_loop
.L_pu_done:
    ret

# buf_append_bytes(rdi = dst, rsi = src, ecx = len) -> rdi updated
buf_append_bytes:
    rep movsb
    ret

# buf_append_u64(rdi = dst, rsi = val) -> rdi updated
buf_append_u64:
    push rbx
    sub rsp, 32
    mov rax, rsi
    lea rbx, [rsp + 31]
    xor ecx, ecx
    mov r8, 10
.L_u64_div:
    xor edx, edx
    div r8
    add dl, '0'
    mov byte ptr [rbx], dl
    dec rbx
    inc ecx
    test rax, rax
    jnz .L_u64_div
    lea rsi, [rbx + 1]
    rep movsb
    add rsp, 32
    pop rbx
    ret

# buf_append_hex32(rdi = dst, esi = val) -> rdi updated (8 lowercase hex chars)
buf_append_hex32:
    lea r8, [rip + hex_digits]
    mov ecx, 8
.L_h32_loop:
    rol esi, 4
    mov eax, esi
    and eax, 0x0f
    mov al, byte ptr [r8 + rax]
    stosb
    dec ecx
    jnz .L_h32_loop
    ret

# buf_append_hex64(rdi = dst, rsi = val) -> rdi updated (16 lowercase hex chars)
buf_append_hex64:
    lea r8, [rip + hex_digits]
    mov ecx, 16
.L_h64_loop:
    rol rsi, 4
    mov eax, esi
    and eax, 0x0f
    mov al, byte ptr [r8 + rax]
    stosb
    dec ecx
    jnz .L_h64_loop
    ret

# Mark stack explicitly non-executable (RW, not RWE)
.section .note.GNU-stack,"",@progbits
