// loopbridge Universal AArch64 Zero-libc NEON Looped + Restart-Test + Pipeline-Shard Kernel
//
// Targets ANY 64-bit ARMv8-A Linux / Android device — low-RAM edge phones & SBCs (Cortex-A55/A75/A76,
// rooted Android/LineageOS arm64) as well as Apple Silicon / Raspberry Pi / AWS Graviton Linux.
//
// Architecture invariants:
//   - 100% baseline ARMv8.0-A NEON (`smull`/`smull2`/`sadalp`/`addv`/`fcvtns`/`fmla`) -> zero SIGILL.
//   - Zero dynamic libraries, zero libc, non-executable RW stack, raw Linux AArch64 syscalls.
//   - Binary-compatible wire format (`OPTLOOP1` + `OPTPATC1`) with x86-64 `loopbridge-asm`
//     for bit-verified heterogeneous x86-64 <-> AArch64 pipeline-parallel clustering!
//
// Usage:
//   loopbridge-asm-a64 <model.optloop> <K> [patch.optpatch|-] [state_in.bin|-] [state_out.bin]

.equ SYS_OPENAT,        56
.equ SYS_CLOSE,         57
.equ SYS_LSEEK,         62
.equ SYS_WRITE,         64
.equ SYS_EXIT,          93
.equ SYS_CLOCK_GETTIME, 113
.equ SYS_MUNMAP,        215
.equ SYS_MMAP,          222
.equ SYS_MADVISE,       233

.equ AT_FDCWD,          -100
.equ O_RDONLY,          0
.equ O_WR_CREATE_TRUNC, 0x241   // O_WRONLY (1) | O_CREAT (0x40) | O_TRUNC (0x200)
.equ SEEK_END,          2
.equ PROT_READ,         1
.equ PROT_RW,           3
.equ MAP_PRIVATE,       2
.equ MAP_PRIV_ANON,     0x22
.equ MADV_HUGEPAGE,     14
.equ CLOCK_MONOTONIC,   1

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

.equ PAT_MAGIC,         0
.equ PAT_LAYER,         8
.equ PAT_KIND,          12
.equ PAT_ALPHA,         16
.equ PAT_DIM,           20
.equ PAT_VEC,           32

.section .rodata
.align 4
const_127:      .float 127.0
const_neg127:   .float -127.0
const_eps:      .float 1.0e-6
const_one:      .float 1.0
const_zero:     .float 0.0

magic_model:    .ascii "OPTLOOP1"
magic_patch:    .ascii "OPTPATC1"

msg_usage:      .ascii "usage: loopbridge-asm-a64 <model.optloop> <K> [patch|-] [state_in|-] [state_out]\n"
.equ msg_usage_len, . - msg_usage
msg_bad_file:   .ascii "error: failed to open or validate model/patch/state binary\n"
.equ msg_bad_file_len, . - msg_bad_file

str_prefix:     .ascii "LOOPBRIDGE_ASM dim="
.equ str_prefix_len, . - str_prefix
str_k:          .ascii " k="
.equ str_k_len, . - str_k
str_layers:     .ascii " layers_exec="
.equ str_layers_len, . - str_layers
str_kv:         .ascii " kv_writes="
.equ str_kv_len, . - str_kv
str_mhc:        .ascii " mhc="
.equ str_mhc_len, . - str_mhc
str_pkind:      .ascii " patch_kind="
.equ str_pkind_len, . - str_pkind
str_papplied:   .ascii " patch_applied="
.equ str_papplied_len, . - str_papplied
str_out0:       .ascii " out0_hex="
.equ str_out0_len, . - str_out0
str_out1:       .ascii " out1_hex="
.equ str_out1_len, . - str_out1
str_kv0:        .ascii " kv0_hex="
.equ str_kv0_len, . - str_kv0
str_cksum:      .ascii " cksum_hex="
.equ str_cksum_len, . - str_cksum
str_us:         .ascii " elapsed_us="
.equ str_us_len, . - str_us
str_nl:         .ascii "\n"
hex_digits:     .ascii "0123456789abcdef"

.section .bss
.align 6
model_ptr:      .quad 0
model_len:      .quad 0
patch_ptr:      .quad 0
patch_len:      .quad 0
state_in_ptr:   .quad 0
state_in_len:   .quad 0
state_out_arg:  .quad 0
arena_ptr:      .quad 0
arena_len:      .quad 0

stream_a_ptr:   .quad 0
stream_b_ptr:   .quad 0
q_act_ptr:      .quad 0
layer_out_ptr:  .quad 0
kv_cache_ptr:   .quad 0
weights_base:   .quad 0
layer_stride:   .quad 0
vec_stride:     .quad 0

dim_val:        .quad 0
n_in_val:       .quad 0
n_loop_val:     .quad 0
n_out_val:      .quad 0
k_loops_val:    .quad 0
mhc_flag:       .quad 0
layers_exec:    .quad 0
kv_writes:      .quad 0
patch_kind:     .quad 0
patch_layer:    .quad 0
patch_applied:  .quad 0

ts_start:       .space 16
ts_end:         .space 16
out_buf:        .space 512

.section .text
.global _start

// Helper macro to load address of global label into reg
.macro load_addr reg, sym
    adrp \reg, \sym
    add  \reg, \reg, :lo12:\sym
.endm

_start:
    ldr x19, [sp]               // argc
    add x20, sp, #8             // argv

    cmp x19, #3
    b.lt .L_usage_err

    // 1. Parse K (argv[2])
    ldr x0, [x20, #16]
    bl parse_u64
    cbz x0, .L_usage_err
    load_addr x1, k_loops_val
    str x0, [x1]

    // 2. Map immutable model.optloop (argv[1]) with PROT_READ + MADV_HUGEPAGE
    ldr x0, [x20, #8]
    bl mmap_readonly_file
    cbz x0, .L_file_err
    load_addr x2, model_ptr
    str x0, [x2]
    load_addr x2, model_len
    str x1, [x2]

    // Validate model header
    cmp x1, #HDR_SIZE
    b.lo .L_file_err
    ldr x3, [x0, #HDR_MAGIC]
    load_addr x4, magic_model
    ldr x4, [x4]
    cmp x3, x4
    b.ne .L_file_err

    ldr w3, [x0, #HDR_DIM]
    cbz w3, .L_file_err
    tst w3, #31
    b.ne .L_file_err
    load_addr x4, dim_val
    str x3, [x4]

    ldr w4, [x0, #HDR_N_IN]
    load_addr x5, n_in_val
    str x4, [x5]
    ldr w4, [x0, #HDR_N_LOOP]
    load_addr x5, n_loop_val
    str x4, [x5]
    ldr w4, [x0, #HDR_N_OUT]
    load_addr x5, n_out_val
    str x4, [x5]
    ldr w4, [x0, #HDR_MHC_ENABLED]
    load_addr x5, mhc_flag
    str x4, [x5]

    // layer_stride = D * (D / 32) * 36 + D * 4
    lsr x4, x3, #5              // D / 32
    mov x5, #36
    mul x4, x4, x5              // row_bytes
    mul x4, x4, x3              // matrix_bytes
    add x4, x4, x3, lsl #2      // + bias[D]
    load_addr x5, layer_stride
    str x4, [x5]

    // weights_base = model_ptr + 64 + D * 4
    add x5, x0, #HDR_SIZE
    add x5, x5, x3, lsl #2
    load_addr x6, weights_base
    str x5, [x6]

    // Check file bounds
    load_addr x6, n_in_val
    ldr x7, [x6]
    load_addr x6, n_loop_val
    ldr x8, [x6]
    add x7, x7, x8
    load_addr x6, n_out_val
    ldr x8, [x6]
    add x7, x7, x8
    mul x7, x7, x4
    lsl x8, x3, #2
    add x8, x8, #HDR_SIZE
    add x7, x7, x8
    cmp x1, x7
    b.lo .L_file_err

    // 3. Optional argv[3]: delta patch (.optpatch) unless "-"
    cmp x19, #4
    b.lt .L_check_state_in
    ldr x0, [x20, #24]
    bl is_dash
    cbnz x0, .L_check_state_in
    ldr x0, [x20, #24]
    bl mmap_readonly_file
    cbz x0, .L_file_err
    load_addr x2, patch_ptr
    str x0, [x2]
    load_addr x2, patch_len
    str x1, [x2]

    cmp x1, #PAT_VEC
    b.lo .L_file_err
    ldr x3, [x0, #PAT_MAGIC]
    load_addr x4, magic_patch
    ldr x4, [x4]
    cmp x3, x4
    b.ne .L_file_err
    ldr w3, [x0, #PAT_DIM]
    load_addr x4, dim_val
    ldr x4, [x4]
    cmp x3, x4
    b.ne .L_file_err
    lsl x5, x3, #2
    add x5, x5, #PAT_VEC
    cmp x1, x5
    b.lo .L_file_err
    ldr w3, [x0, #PAT_KIND]
    load_addr x4, patch_kind
    str x3, [x4]
    ldr w3, [x0, #PAT_LAYER]
    load_addr x4, patch_layer
    str x3, [x4]

.L_check_state_in:
    // 4. Optional argv[4]: pipeline-parallel incoming state_in.bin (2 * D * 4 bytes) unless "-"
    cmp x19, #5
    b.lt .L_check_state_out
    ldr x0, [x20, #32]
    bl is_dash
    cbnz x0, .L_check_state_out
    ldr x0, [x20, #32]
    bl mmap_readonly_file
    cbz x0, .L_file_err
    load_addr x2, dim_val
    ldr x2, [x2]
    lsl x2, x2, #3              // 2 * D * 4
    cmp x1, x2
    b.lo .L_file_err
    load_addr x2, state_in_ptr
    str x0, [x2]
    load_addr x2, state_in_len
    str x1, [x2]

.L_check_state_out:
    // 5. Optional argv[5]: pipeline-parallel outgoing state_out.bin path unless "-"
    cmp x19, #6
    b.lt .L_alloc_arena
    ldr x0, [x20, #40]
    bl is_dash
    cbnz x0, .L_alloc_arena
    ldr x0, [x20, #40]
    load_addr x1, state_out_arg
    str x0, [x1]

.L_alloc_arena:
    // Allocate contiguous cache-line aligned scratchpad arena
    load_addr x0, dim_val
    ldr x21, [x0]               // x21 = D
    lsl x22, x21, #2            // D * 4
    add x22, x22, #63
    and x22, x22, #-64          // x22 = vec_stride
    load_addr x0, vec_stride
    str x22, [x0]

    lsr x23, x21, #5
    mov x0, #36
    mul x23, x23, x0
    add x23, x23, #63
    and x23, x23, #-64          // x23 = q_act_stride

    load_addr x0, n_loop_val
    ldr x24, [x0]
    cbnz x24, .L_kv_ok
    mov x24, #1
.L_kv_ok:
    mul x24, x24, x22           // kv_bytes (constant across K!)

    add x1, x22, x22, lsl #1    // 3 * vec_stride
    add x1, x1, x23
    add x1, x1, x24
    add x1, x1, #4095
    and x1, x1, #-4096
    load_addr x0, arena_len
    str x1, [x0]

    // mmap(NULL, arena_len, PROT_RW, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)
    mov x0, #0
    mov x2, #PROT_RW
    mov x3, #MAP_PRIV_ANON
    mov x4, #-1
    mov x5, #0
    mov x8, #SYS_MMAP
    svc #0
    cmn x0, #4095
    b.hi .L_file_err

    load_addr x2, arena_ptr
    str x0, [x2]
    load_addr x2, stream_a_ptr
    str x0, [x2]
    add x0, x0, x22
    load_addr x2, stream_b_ptr
    str x0, [x2]
    add x0, x0, x22
    load_addr x2, layer_out_ptr
    str x0, [x2]
    add x0, x0, x22
    load_addr x2, q_act_ptr
    str x0, [x2]
    add x0, x0, x23
    load_addr x2, kv_cache_ptr
    str x0, [x2]

    // Initialize stream_a & stream_b: either from state_in.bin (pipeline shard) or model x0
    load_addr x0, state_in_ptr
    ldr x3, [x0]
    load_addr x0, stream_a_ptr
    ldr x1, [x0]
    load_addr x0, stream_b_ptr
    ldr x2, [x0]
    cbz x3, .L_init_from_x0

    // Pipeline shard input: first D floats -> stream_a, next D floats -> stream_b
    lsl x6, x21, #2             // D * 4 bytes
    add x4, x3, x6
    mov x5, #0
.L_cp_sin:
    ldr q0, [x3, x5]
    ldr q1, [x4, x5]
    str q0, [x1, x5]
    str q1, [x2, x5]
    add x5, x5, #16
    cmp x5, x6
    b.lo .L_cp_sin
    b .L_start_timer

.L_init_from_x0:
    load_addr x0, model_ptr
    ldr x3, [x0]
    add x3, x3, #HDR_SIZE
    lsl x6, x21, #2
    mov x5, #0
.L_cp_x0:
    ldr q0, [x3, x5]
    str q0, [x1, x5]
    str q0, [x2, x5]
    add x5, x5, #16
    cmp x5, x6
    b.lo .L_cp_x0

.L_start_timer:
    mov x0, #CLOCK_MONOTONIC
    load_addr x1, ts_start
    mov x8, #SYS_CLOCK_GETTIME
    svc #0

    // Phase A: Input layers [0 .. n_in)
    mov x19, #0
    load_addr x0, n_in_val
    ldr x20, [x0]
.L_in_loop:
    cmp x19, x20
    b.hs .L_mid_start
    mov x0, x19
    mov x1, #0
    mov x2, #0
    bl run_layer
    add x19, x19, #1
    b .L_in_loop

    // Phase B: Shared looped block [n_in .. n_in + n_loop) repeated K times
.L_mid_start:
    mov x19, #0                 // pass = 0
    load_addr x0, k_loops_val
    ldr x20, [x0]
    load_addr x0, n_in_val
    ldr x21, [x0]
    load_addr x0, n_loop_val
    ldr x22, [x0]
    load_addr x0, mhc_flag
    ldr x23, [x0]
.L_pass_loop:
    cmp x19, x20
    b.hs .L_out_start

    sub x24, x20, #1
    cmp x19, x24
    cset x24, eq                // x24 = 1 iff last loop pass (Dory last-loop KV gate!)

    mov x25, #0                 // j = 0 .. n_loop - 1
.L_mid_layer:
    cmp x25, x22
    b.hs .L_pass_next
    add x0, x21, x25            // layer_idx
    mov x1, x24                 // write_kv
    mov x2, x25                 // kv_slot
    bl run_layer
    cbz x23, .L_mid_next
    bl apply_mhc_mix
.L_mid_next:
    add x25, x25, #1
    b .L_mid_layer

.L_pass_next:
    add x19, x19, #1
    b .L_pass_loop

    // Phase C: Output layers [n_in + n_loop .. total)
.L_out_start:
    add x19, x21, x22
    load_addr x0, n_out_val
    ldr x20, [x0]
    add x20, x19, x20
.L_out_loop:
    cmp x19, x20
    b.hs .L_done_forward
    mov x0, x19
    mov x1, #0
    mov x2, #0
    bl run_layer
    add x19, x19, #1
    b .L_out_loop

.L_done_forward:
    mov x0, #CLOCK_MONOTONIC
    load_addr x1, ts_end
    mov x8, #SYS_CLOCK_GETTIME
    svc #0

    // Optional pipeline-parallel output state_out.bin write (stream_a + stream_b)
    load_addr x0, state_out_arg
    ldr x1, [x0]
    cbz x1, .L_compute_stats
    bl write_state_out
    cbnz x0, .L_file_err

.L_compute_stats:
    // elapsed_us
    load_addr x0, ts_end
    ldr x1, [x0]
    ldr x2, [x0, #8]
    load_addr x0, ts_start
    ldr x3, [x0]
    ldr x4, [x0, #8]
    sub x1, x1, x3
    movz x5, #0x4240
    movk x5, #0x000f, lsl #16   // 1_000_000
    mul x1, x1, x5
    sub x2, x2, x4
    mov x5, #1000
    sdiv x2, x2, x5
    add x25, x1, x2
    cmp x25, #0
    csel x25, xzr, x25, lt      // x25 = elapsed_us

    // FNV-1a 64-bit checksum of stream_a[0..D]
    load_addr x0, stream_a_ptr
    ldr x1, [x0]
    load_addr x0, dim_val
    ldr x2, [x0]
    lsl x2, x2, #2
    movz x3, #0x2325
    movk x3, #0x8422, lsl #16
    movk x3, #0x9ce4, lsl #32
    movk x3, #0xcbf2, lsl #48   // 0xcbf29ce484222325
    movz x4, #0x01b3
    movk x4, #0x0100, lsl #32   // 0x00000100000001b3
.L_fnv:
    ldrb w5, [x1], #1
    eor x3, x3, x5
    mul x3, x3, x4
    subs x2, x2, #1
    b.ne .L_fnv
    mov x24, x3                 // x24 = cksum

    // Format summary line into out_buf
    load_addr x19, out_buf      // cursor

    load_addr x1, str_prefix
    mov x2, #str_prefix_len
    bl buf_append_bytes
    load_addr x0, dim_val
    ldr x1, [x0]
    bl buf_append_u64

    load_addr x1, str_k
    mov x2, #str_k_len
    bl buf_append_bytes
    load_addr x0, k_loops_val
    ldr x1, [x0]
    bl buf_append_u64

    load_addr x1, str_layers
    mov x2, #str_layers_len
    bl buf_append_bytes
    load_addr x0, layers_exec
    ldr x1, [x0]
    bl buf_append_u64

    load_addr x1, str_kv
    mov x2, #str_kv_len
    bl buf_append_bytes
    load_addr x0, kv_writes
    ldr x1, [x0]
    bl buf_append_u64

    load_addr x1, str_mhc
    mov x2, #str_mhc_len
    bl buf_append_bytes
    load_addr x0, mhc_flag
    ldr x1, [x0]
    bl buf_append_u64

    load_addr x1, str_pkind
    mov x2, #str_pkind_len
    bl buf_append_bytes
    load_addr x0, patch_kind
    ldr x1, [x0]
    bl buf_append_u64

    load_addr x1, str_papplied
    mov x2, #str_papplied_len
    bl buf_append_bytes
    load_addr x0, patch_applied
    ldr x1, [x0]
    bl buf_append_u64

    load_addr x1, str_out0
    mov x2, #str_out0_len
    bl buf_append_bytes
    load_addr x0, stream_a_ptr
    ldr x0, [x0]
    ldr w1, [x0]
    bl buf_append_hex32

    load_addr x1, str_out1
    mov x2, #str_out1_len
    bl buf_append_bytes
    load_addr x0, stream_a_ptr
    ldr x0, [x0]
    ldr w1, [x0, #4]
    bl buf_append_hex32

    load_addr x1, str_kv0
    mov x2, #str_kv0_len
    bl buf_append_bytes
    load_addr x0, kv_cache_ptr
    ldr x0, [x0]
    ldr w1, [x0]
    bl buf_append_hex32

    load_addr x1, str_cksum
    mov x2, #str_cksum_len
    bl buf_append_bytes
    mov x1, x24
    bl buf_append_hex64

    load_addr x1, str_us
    mov x2, #str_us_len
    bl buf_append_bytes
    mov x1, x25
    bl buf_append_u64

    load_addr x1, str_nl
    mov x2, #1
    bl buf_append_bytes

    load_addr x1, out_buf
    sub x2, x19, x1
    mov x0, #1
    mov x8, #SYS_WRITE
    svc #0

    mov x0, #0
    mov x8, #SYS_EXIT
    svc #0

.L_usage_err:
    mov x0, #2
    load_addr x1, msg_usage
    mov x2, #msg_usage_len
    mov x8, #SYS_WRITE
    svc #0
    mov x0, #1
    mov x8, #SYS_EXIT
    svc #0

.L_file_err:
    mov x0, #2
    load_addr x1, msg_bad_file
    mov x2, #msg_bad_file_len
    mov x8, #SYS_WRITE
    svc #0
    mov x0, #3
    mov x8, #SYS_EXIT
    svc #0

// ============================================================================
// run_layer(x0 = layer_idx, x1 = write_kv, x2 = kv_slot)
// ============================================================================
run_layer:
    stp x29, x30, [sp, #-80]!
    stp x19, x20, [sp, #16]
    stp x21, x22, [sp, #32]
    stp x23, x24, [sp, #48]
    stp x25, x26, [sp, #64]

    mov x19, x0                 // layer_idx
    mov x20, x1                 // write_kv
    mov x21, x2                 // kv_slot

    load_addr x3, layers_exec
    ldr x4, [x3]
    add x4, x4, #1
    str x4, [x3]

    // 1. RMSNorm(stream_a) -> layer_out
    load_addr x3, stream_a_ptr
    ldr x0, [x3]
    load_addr x3, layer_out_ptr
    ldr x1, [x3]
    load_addr x3, dim_val
    ldr x2, [x3]
    bl rmsnorm_neon

    // 2. Q8_0 Quantize(layer_out) -> q_act
    load_addr x3, layer_out_ptr
    ldr x0, [x3]
    load_addr x3, q_act_ptr
    ldr x1, [x3]
    load_addr x3, dim_val
    ldr x2, [x3]
    bl quantize_q8_0_neon

    // 3. Baseline ARMv8.0 NEON Q8_0 INT8xINT8 GEMV + bias + ReLU
    load_addr x3, layer_stride
    ldr x4, [x3]
    mul x4, x19, x4
    load_addr x3, weights_base
    ldr x5, [x3]
    add x22, x5, x4             // x22 = W_ptr

    load_addr x3, dim_val
    ldr x23, [x3]               // x23 = D
    lsr x24, x23, #5            // x24 = n_blocks = D / 32
    mov x5, #36
    mul x25, x24, x5            // x25 = row_bytes
    mul x5, x25, x23
    add x26, x22, x5            // x26 = bias_ptr

    load_addr x3, layer_out_ptr
    ldr x9, [x3]
    load_addr x3, q_act_ptr
    ldr x10, [x3]
    fmov s15, wzr               // 0.0f for ReLU

    mov x11, #0                 // row r = 0 .. D - 1
.L_gemv_row:
    cmp x11, x23
    b.hs .L_gemv_done

    ldr s14, [x26, x11, lsl #2] // acc = bias[r]
    mul x12, x11, x25
    add x12, x22, x12           // w_blk_ptr
    mov x13, x10                // x_blk_ptr
    mov x14, x24                // blk_cnt

.L_gemv_blk:
    // Exact 32-element INT8xINT8 dot product using baseline ARMv8.0-A NEON (zero SIGILL!)
    add x15, x12, #4
    add x16, x13, #4
    ld1 {v0.16b}, [x15], #16
    ld1 {v1.16b}, [x16], #16
    smull  v2.8h, v0.8b, v1.8b
    smull2 v3.8h, v0.16b, v1.16b
    saddlp v4.4s, v2.8h
    sadalp v4.4s, v3.8h

    ld1 {v0.16b}, [x15]
    ld1 {v1.16b}, [x16]
    smull  v2.8h, v0.8b, v1.8b
    smull2 v3.8h, v0.16b, v1.16b
    sadalp v4.4s, v2.8h
    sadalp v4.4s, v3.8h

    addv s4, v4.4s              // exact signed i32 sum of 32 products
    scvtf s4, s4
    ldr s5, [x12]               // s_w
    ldr s6, [x13]               // s_x
    fmul s5, s5, s6
    fmadd s14, s4, s5, s14      // acc += dot_i32 * (s_w * s_x)

    add x12, x12, #36
    add x13, x13, #36
    subs x14, x14, #1
    b.ne .L_gemv_blk

    fmaxnm s14, s14, s15        // ReLU(acc)
    str s14, [x9, x11, lsl #2]
    add x11, x11, #1
    b .L_gemv_row

.L_gemv_done:
    // 4. Optional Restart-Test Delta Patch Overlay (PROT_READ base weights untouched!)
    load_addr x3, patch_ptr
    ldr x4, [x3]
    cbz x4, .L_res_add
    load_addr x3, patch_layer
    ldr x5, [x3]
    cmp x19, x5
    b.ne .L_res_add

    load_addr x3, patch_applied
    ldr x5, [x3]
    add x5, x5, #1
    str x5, [x3]

    load_addr x3, patch_kind
    ldr x5, [x3]
    add x6, x4, #PAT_VEC        // patch.vec
    ldr s10, [x4, #PAT_ALPHA]
    dup v10.4s, v10.s[0]
    load_addr x3, layer_out_ptr
    ldr x7, [x3]

    cmp x5, #1
    b.eq .L_pat_bias
    cmp x5, #2
    b.eq .L_pat_rank1
    b .L_res_add

.L_pat_bias:
    lsl x9, x23, #2
    mov x8, #0
.L_pb_loop:
    ldr q0, [x7, x8]
    ldr q1, [x6, x8]
    fmla v0.4s, v1.4s, v10.4s
    str q0, [x7, x8]
    add x8, x8, #16
    cmp x8, x9
    b.lo .L_pb_loop
    b .L_res_add

.L_pat_rank1:
    lsl x9, x23, #2
    movi v8.4s, #0
    mov x8, #0
.L_pr_dot:
    ldr q0, [x7, x8]
    ldr q1, [x6, x8]
    fmla v8.4s, v0.4s, v1.4s
    add x8, x8, #16
    cmp x8, x9
    b.lo .L_pr_dot
    faddp v8.4s, v8.4s, v8.4s
    faddp s8, v8.2s             // proj
    fmul s8, s8, s10            // scale = alpha * proj
    dup v8.4s, v8.s[0]

    mov x8, #0
.L_pr_sub:
    ldr q0, [x7, x8]
    ldr q1, [x6, x8]
    fmls v0.4s, v1.4s, v8.4s    // v0 -= v1 * scale
    str q0, [x7, x8]
    add x8, x8, #16
    cmp x8, x9
    b.lo .L_pr_sub

.L_res_add:
    // 5. Residual update: stream_a += layer_out
    load_addr x3, stream_a_ptr
    ldr x4, [x3]
    load_addr x3, layer_out_ptr
    ldr x5, [x3]
    lsl x9, x23, #2
    mov x8, #0
.L_res_loop:
    ldr q0, [x4, x8]
    ldr q1, [x5, x8]
    fadd v0.4s, v0.4s, v1.4s
    str q0, [x4, x8]
    add x8, x8, #16
    cmp x8, x9
    b.lo .L_res_loop

    // 6. Last-loop-only KV cache write gate
    cbz x20, .L_rl_ret
    load_addr x3, kv_writes
    ldr x5, [x3]
    add x5, x5, #1
    str x5, [x3]

    load_addr x3, vec_stride
    ldr x5, [x3]
    mul x5, x21, x5
    load_addr x3, kv_cache_ptr
    ldr x6, [x3]
    add x6, x6, x5
    mov x8, #0
.L_kv_cp:
    ldr q0, [x4, x8]
    str q0, [x6, x8]
    add x8, x8, #16
    cmp x8, x9
    b.lo .L_kv_cp

.L_rl_ret:
    ldp x25, x26, [sp, #64]
    ldp x23, x24, [sp, #48]
    ldp x21, x22, [sp, #32]
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #80
    ret

// ============================================================================
// rmsnorm_neon(x0 = in, x1 = out, x2 = dim)
// ============================================================================
rmsnorm_neon:
    lsl x5, x2, #2              // dim * 4 bytes
    movi v0.4s, #0
    mov x3, #0
.L_rn_sum:
    ldr q1, [x0, x3]
    fmla v0.4s, v1.4s, v1.4s
    add x3, x3, #16
    cmp x3, x5
    b.lo .L_rn_sum

    faddp v0.4s, v0.4s, v0.4s
    faddp s0, v0.2s
    ucvtf s2, x2
    fdiv s0, s0, s2
    load_addr x4, const_eps
    ldr s3, [x4]
    fadd s0, s0, s3
    fsqrt s0, s0
    load_addr x4, const_one
    ldr s3, [x4]
    fdiv s3, s3, s0             // inv_rms
    dup v3.4s, v3.s[0]

    mov x3, #0
.L_rn_mul:
    ldr q1, [x0, x3]
    fmul v1.4s, v1.4s, v3.4s
    str q1, [x1, x3]
    add x3, x3, #16
    cmp x3, x5
    b.lo .L_rn_mul
    ret

// ============================================================================
// quantize_q8_0_neon(x0 = f32_in, x1 = q8_out, x2 = dim)
// ============================================================================
quantize_q8_0_neon:
    load_addr x3, const_127
    ldr s10, [x3]
    dup v10.4s, v10.s[0]
    load_addr x3, const_neg127
    ldr s11, [x3]
    dup v11.4s, v11.s[0]
    load_addr x3, const_zero
    ldr s12, [x3]

    lsr x3, x2, #5              // n_blocks = dim / 32
.L_qb_loop:
    // Find max_abs across 32 floats (8 x 16-byte loads = 128 bytes)
    movi v0.4s, #0
    mov x4, #0
.L_qm_loop:
    ldr q1, [x0, x4]
    fabs v1.4s, v1.4s
    fmaxnm v0.4s, v0.4s, v1.4s
    add x4, x4, #16
    cmp x4, #128
    b.lo .L_qm_loop
    fmaxnmv s0, v0.4s

    fcmp s0, s12
    b.le .L_qb_zero

    fdiv s2, s0, s10            // scale = max_abs / 127.0
    fdiv s3, s10, s0            // inv_scale = 127.0 / max_abs
    str s2, [x1]
    dup v3.4s, v3.s[0]

    add x5, x1, #4
    mov x4, #0                  // byte offset in f32_in (0, 32, 64, 96)
    mov x7, #0                  // byte offset in q8 dst (0, 8, 16, 24)
.L_qc_loop:
    // Quantize 8 floats (32 bytes) -> 8 signed bytes (round-to-nearest-even via fcvtns!)
    ldr q4, [x0, x4]
    add x6, x4, #16
    ldr q5, [x0, x6]
    fmul v4.4s, v4.4s, v3.4s
    fmul v5.4s, v5.4s, v3.4s
    fminnm v4.4s, v4.4s, v10.4s
    fmaxnm v4.4s, v4.4s, v11.4s
    fminnm v5.4s, v5.4s, v10.4s
    fmaxnm v5.4s, v5.4s, v11.4s
    fcvtns v4.4s, v4.4s
    fcvtns v5.4s, v5.4s
    sqxtn  v6.4h, v4.4s
    sqxtn2 v6.8h, v5.4s
    sqxtn  v6.8b, v6.8h
    str d6, [x5, x7]
    add x4, x4, #32
    add x7, x7, #8
    cmp x4, #128
    b.lo .L_qc_loop
    b .L_qb_next

.L_qb_zero:
    str wzr, [x1]
    movi v6.16b, #0
    str q6, [x1, #4]
    str q6, [x1, #20]

.L_qb_next:
    add x0, x0, #128
    add x1, x1, #36
    subs x3, x3, #1
    b.ne .L_qb_loop
    ret

// ============================================================================
// apply_mhc_mix() — 2-stream manifold-constrained hyper-connection mixing
// ============================================================================
apply_mhc_mix:
    load_addr x0, model_ptr
    ldr x0, [x0]
    ldr s4, [x0, #HDR_MHC_M00]
    ldr s5, [x0, #HDR_MHC_M01]
    ldr s6, [x0, #HDR_MHC_M10]
    ldr s7, [x0, #HDR_MHC_M11]
    dup v4.4s, v4.s[0]
    dup v5.4s, v5.s[0]
    dup v6.4s, v6.s[0]
    dup v7.4s, v7.s[0]

    load_addr x0, stream_a_ptr
    ldr x1, [x0]
    load_addr x0, stream_b_ptr
    ldr x2, [x0]
    load_addr x0, dim_val
    ldr x3, [x0]
    lsl x3, x3, #2
    mov x8, #0
.L_mhc_l:
    ldr q0, [x1, x8]
    ldr q1, [x2, x8]
    fmul v2.4s, v0.4s, v4.4s
    fmla v2.4s, v1.4s, v5.4s
    fmul v3.4s, v0.4s, v6.4s
    fmla v3.4s, v1.4s, v7.4s
    str q2, [x1, x8]
    str q3, [x2, x8]
    add x8, x8, #16
    cmp x8, x3
    b.lo .L_mhc_l
    ret

// ============================================================================
// File & Syscall Helpers (Zero-libc)
// ============================================================================
mmap_readonly_file:
    stp x29, x30, [sp, #-32]!
    stp x19, x20, [sp, #16]
    mov x1, x0
    mov x0, #AT_FDCWD
    mov x2, #O_RDONLY
    mov x3, #0
    mov x8, #SYS_OPENAT
    svc #0
    cmp x0, #0
    b.lt .L_mf_fail
    mov x19, x0                 // fd

    mov x0, x19
    mov x1, #0
    mov x2, #SEEK_END
    mov x8, #SYS_LSEEK
    svc #0
    cmp x0, #0
    b.le .L_mf_close
    mov x20, x0                 // len

    mov x0, #0
    mov x1, x20
    mov x2, #PROT_READ
    mov x3, #MAP_PRIVATE
    mov x4, x19
    mov x5, #0
    mov x8, #SYS_MMAP
    svc #0
    cmn x0, #4095
    b.hi .L_mf_close

    mov x29, x0                 // save ptr
    mov x1, x20
    mov x2, #MADV_HUGEPAGE
    mov x8, #SYS_MADVISE
    svc #0

    mov x0, x19
    mov x8, #SYS_CLOSE
    svc #0

    mov x0, x29
    mov x1, x20
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

.L_mf_close:
    mov x0, x19
    mov x8, #SYS_CLOSE
    svc #0
.L_mf_fail:
    mov x0, #0
    mov x1, #0
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

// write_state_out(x1 = path) -> x0 = 0 on success
write_state_out:
    stp x29, x30, [sp, #-32]!
    stp x19, x20, [sp, #16]
    mov x0, #AT_FDCWD
    mov x2, #O_WR_CREATE_TRUNC
    mov x3, #0644
    mov x8, #SYS_OPENAT
    svc #0
    cmp x0, #0
    b.lt .L_wso_fail
    mov x19, x0                 // fd

    load_addr x0, dim_val
    ldr x20, [x0]
    lsl x20, x20, #2            // D * 4

    mov x0, x19
    load_addr x1, stream_a_ptr
    ldr x1, [x1]
    mov x2, x20
    mov x8, #SYS_WRITE
    svc #0
    cmp x0, x20
    b.ne .L_wso_close_fail

    mov x0, x19
    load_addr x1, stream_b_ptr
    ldr x1, [x1]
    mov x2, x20
    mov x8, #SYS_WRITE
    svc #0
    cmp x0, x20
    b.ne .L_wso_close_fail

    mov x0, x19
    mov x8, #SYS_CLOSE
    svc #0
    mov x0, #0
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

.L_wso_close_fail:
    mov x0, x19
    mov x8, #SYS_CLOSE
    svc #0
.L_wso_fail:
    mov x0, #1
    ldp x19, x20, [sp, #16]
    ldp x29, x30, [sp], #32
    ret

is_dash:
    ldrb w1, [x0]
    cmp w1, #'-'
    b.ne .L_not_dash
    ldrb w1, [x0, #1]
    cbnz w1, .L_not_dash
    mov x0, #1
    ret
.L_not_dash:
    mov x0, #0
    ret

parse_u64:
    mov x1, #0
    mov x3, #10
.L_pu_l:
    ldrb w2, [x0], #1
    sub w2, w2, #'0'
    cmp w2, #9
    b.hi .L_pu_d
    mul x1, x1, x3
    add x1, x1, x2
    b .L_pu_l
.L_pu_d:
    mov x0, x1
    ret

// Append helpers operating on global cursor register x19
buf_append_bytes:
    cbz x2, .L_bab_d
.L_bab_l:
    ldrb w3, [x1], #1
    strb w3, [x19], #1
    subs x2, x2, #1
    b.ne .L_bab_l
.L_bab_d:
    ret

buf_append_u64:
    sub sp, sp, #32
    add x2, sp, #31
    mov x3, #0
    mov x4, #10
.L_bu_l:
    udiv x5, x1, x4
    msub x6, x5, x4, x1
    add w6, w6, #'0'
    strb w6, [x2], #-1
    add x3, x3, #1
    mov x1, x5
    cbnz x1, .L_bu_l
    add x1, x2, #1
.L_bu_cp:
    ldrb w6, [x1], #1
    strb w6, [x19], #1
    subs x3, x3, #1
    b.ne .L_bu_cp
    add sp, sp, #32
    ret

buf_append_hex32:
    load_addr x2, hex_digits
    mov x3, #28
.L_bh32:
    lsr w4, w1, w3
    and w4, w4, #0xf
    ldrb w4, [x2, x4]
    strb w4, [x19], #1
    subs x3, x3, #4
    b.ge .L_bh32
    ret

buf_append_hex64:
    load_addr x2, hex_digits
    mov x3, #60
.L_bh64:
    lsr x4, x1, x3
    and x4, x4, #0xf
    ldrb w4, [x2, x4]
    strb w4, [x19], #1
    subs x3, x3, #4
    b.ge .L_bh64
    ret

.section .note.GNU-stack,"",@progbits
