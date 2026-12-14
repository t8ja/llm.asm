# loopbridge (llm.asm 08-looped-bridge-cluster) Bare-Metal x86-64 Ring-0 OS
# Zero Linux, Zero libc, Zero Drivers
#
# Boots directly from cold silicon (Multiboot1 -> 2 MiB huge-page 64-bit Long Mode) into:
#   - Ring-0 SSE + AVX + AVX2 + FMA bring-up (CR0/CR4/XCR0 XSETBV)
#   - Direct COM1 16550 UART (0x3F8) raw-TTY console (echo, BS/DEL, ANSI CSI swallow, Ctrl-C/D)
#   - Direct VGA text framebuffer (0xB8000) status banner
#   - Live CPUID hardware probe (brand string, AVX2/FMA, RDTSC)
#   - Ring-0 AVX2 Q8_0 INT8xINT8 Looped Transformer (dim=64, 1+2xK+1, 2-stream mHC,
#     constant last-loop-only KV cache, immutable base weights + Restart-Test delta patch)
#   - Interactive COM1 serial shell: help | probe | run 1|2|4 | patch on|off | selftest | shutdown

.intel_syntax noprefix

# ============================================================================
# Multiboot1 Header (must appear within first 8 KiB)
# ============================================================================
.section .multiboot, "a"
.align 4
.equ MB_MAGIC,    0x1BADB002
.equ MB_FLAGS,    0x00000003
.equ MB_CHECKSUM, -(MB_MAGIC + MB_FLAGS)
    .long MB_MAGIC
    .long MB_FLAGS
    .long MB_CHECKSUM

# ============================================================================
# 32-bit Protected Mode Bootstrap -> 2 MiB Huge-Page 64-bit Long Mode
# ============================================================================
.section .text
.code32
.global _start32

_start32:
    cli
    lea esp, [boot_stack_top]

    # Zero 12 KiB page tables (pml4, pdpt, pd)
    lea edi, [pml4_table]
    xor eax, eax
    mov ecx, 3072
    rep stosd

    # pml4[0] -> pdpt | Present | RW
    lea eax, [pdpt_table]
    or eax, 0x03
    mov [pml4_table], eax

    # pdpt[0] -> pd | Present | RW
    lea eax, [pd_table]
    or eax, 0x03
    mov [pdpt_table], eax

    # Fill 512 x 2 MiB identity-mapped huge pages (0 .. 1 GiB)
    lea edi, [pd_table]
    mov eax, 0x83                   # Present | RW | PS (2 MiB huge page)
    mov ecx, 512
.L_map_2m:
    mov [edi], eax
    mov dword ptr [edi + 4], 0
    add eax, 0x00200000             # +2 MiB
    add edi, 8
    dec ecx
    jnz .L_map_2m

    # Load PML4 into CR3
    lea eax, [pml4_table]
    mov cr3, eax

    # Enable PAE in CR4 (bit 5)
    mov eax, cr4
    or eax, (1 << 5)
    mov cr4, eax

    # Enable Long Mode (LME bit 8) in IA32_EFER MSR (0xC0000080)
    mov ecx, 0xC0000080
    rdmsr
    or eax, (1 << 8)
    wrmsr

    # Enable Paging (CR0.PG bit 31) and Protection (CR0.PE bit 0)
    mov eax, cr0
    or eax, 0x80000001
    mov cr0, eax

    # Load 64-bit GDT and far-jump into 64-bit Ring-0 Long Mode
    lgdt [gdt64_ptr]
    ljmp 0x08, offset long_mode_start

# ============================================================================
# 64-bit Ring-0 Long Mode Entry
# ============================================================================
.code64
long_mode_start:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov fs, ax
    mov gs, ax
    mov ss, ax
    lea rsp, [rip + boot_stack_top]

    # 1. Enable SSE + OSFXSR + OSXMMEXCPT + OSXSAVE + YMM (AVX/AVX2/FMA) in Ring 0
    mov rax, cr0
    and rax, ~((1 << 2) | (1 << 3)) # clear EM & TS
    or  rax, (1 << 1)               # set MP
    mov cr0, rax

    mov rax, cr4
    or  rax, (1 << 9) | (1 << 10) | (1 << 18) # OSFXSR | OSXMMEXCPT | OSXSAVE
    mov cr4, rax

    # Enable XCR0 bits 0 (x87), 1 (SSE), 2 (AVX YMM)
    xor ecx, ecx
    xgetbv
    or eax, 7
    xsetbv

    # 2. Initialize COM1 (0x3F8) 115200 8N1 and VGA (0xB8000)
    call serial_init
    call vga_banner

    # 3. Print Ring-0 Boot Banner & Hardware Probe
    lea rsi, [rip + msg_banner]
    call serial_puts
    call cmd_probe

    # 4. Initialize deterministic immutable Ring-0 Looped Q8_0 model weights & record SHA/FNV hash
    call init_ring0_model

    lea rsi, [rip + msg_ready]
    call serial_puts

# ============================================================================
# Interactive Ring-0 COM1 Command Shell
# ============================================================================
.L_shell_loop:
    lea rsi, [rip + msg_prompt]
    call serial_puts
    call serial_readline

    lea rdi, [rip + line_buf]
    cmp byte ptr [rdi], 0
    je .L_shell_loop

    lea rsi, [rip + kw_help]
    call str_eq
    test eax, eax
    jnz .L_do_help

    lea rdi, [rip + line_buf]
    lea rsi, [rip + kw_probe]
    call str_eq
    test eax, eax
    jnz .L_do_probe

    lea rdi, [rip + line_buf]
    lea rsi, [rip + kw_run1]
    call str_eq
    test eax, eax
    jnz .L_do_run1

    lea rdi, [rip + line_buf]
    lea rsi, [rip + kw_run2]
    call str_eq
    test eax, eax
    jnz .L_do_run2

    lea rdi, [rip + line_buf]
    lea rsi, [rip + kw_run4]
    call str_eq
    test eax, eax
    jnz .L_do_run4

    lea rdi, [rip + line_buf]
    lea rsi, [rip + kw_patch_on]
    call str_eq
    test eax, eax
    jnz .L_do_patch_on

    lea rdi, [rip + line_buf]
    lea rsi, [rip + kw_patch_off]
    call str_eq
    test eax, eax
    jnz .L_do_patch_off

    lea rdi, [rip + line_buf]
    lea rsi, [rip + kw_selftest]
    call str_eq
    test eax, eax
    jnz .L_do_selftest

    lea rdi, [rip + line_buf]
    lea rsi, [rip + kw_shutdown]
    call str_eq
    test eax, eax
    jnz .L_do_shutdown

    lea rsi, [rip + msg_unknown]
    call serial_puts
    jmp .L_shell_loop

.L_do_help:
    lea rsi, [rip + msg_help]
    call serial_puts
    jmp .L_shell_loop

.L_do_probe:
    call cmd_probe
    jmp .L_shell_loop

.L_do_run1:
    mov edi, 1
    call run_and_print
    jmp .L_shell_loop

.L_do_run2:
    mov edi, 2
    call run_and_print
    jmp .L_shell_loop

.L_do_run4:
    mov edi, 4
    call run_and_print
    jmp .L_shell_loop

.L_do_patch_on:
    mov qword ptr [rip + patch_enabled], 1
    lea rsi, [rip + msg_patch_on]
    call serial_puts
    jmp .L_shell_loop

.L_do_patch_off:
    mov qword ptr [rip + patch_enabled], 0
    lea rsi, [rip + msg_patch_off]
    call serial_puts
    jmp .L_shell_loop

.L_do_selftest:
    call cmd_selftest
    jmp .L_shell_loop

.L_do_shutdown:
    lea rsi, [rip + msg_shutdown]
    call serial_puts
    # QEMU ACPI PM1a shutdown (pc/i440fx + q35)
    mov dx, 0x604
    mov ax, 0x2000
    out dx, ax
    mov dx, 0xB004
    mov ax, 0x2000
    out dx, ax
.L_halt_forever:
    cli
    hlt
    jmp .L_halt_forever

# ============================================================================
# Hardware Probe (CPUID brand + AVX2/FMA + 2 MiB Paging)
# ============================================================================
cmd_probe:
    push rbx
    push r12
    lea rsi, [rip + msg_probe_hdr]
    call serial_puts

    # Read 48-byte CPU brand string (leaves 0x80000002..0x80000004)
    lea rdi, [rip + brand_buf]
    mov r12d, 0x80000002
.L_brand_loop:
    mov eax, r12d
    cpuid
    mov [rdi], eax
    mov [rdi + 4], ebx
    mov [rdi + 8], ecx
    mov [rdi + 12], edx
    add rdi, 16
    inc r12d
    cmp r12d, 0x80000005
    jb .L_brand_loop
    mov byte ptr [rdi], 0

    lea rsi, [rip + msg_cpu_lbl]
    call serial_puts
    lea rsi, [rip + brand_buf]
    call serial_puts
    lea rsi, [rip + msg_nl]
    call serial_puts

    # Verify AVX2 + FMA via CPUID
    mov eax, 1
    cpuid
    test ecx, (1 << 12)
    setnz al
    movzx r12d, al
    mov eax, 7
    xor ecx, ecx
    cpuid
    test ebx, (1 << 5)
    setnz al
    and r12b, al
    mov [rip + has_avx2], r12

    lea rsi, [rip + msg_avx_lbl]
    call serial_puts
    test r12, r12
    jz .L_no_avx_str
    lea rsi, [rip + msg_yes]
    jmp .L_print_avx
.L_no_avx_str:
    lea rsi, [rip + msg_no]
.L_print_avx:
    call serial_puts

    lea rsi, [rip + msg_ring0_mem]
    call serial_puts
    pop r12
    pop rbx
    ret

# ============================================================================
# Ring-0 Looped Q8_0 Transformer (dim=64, 1 in + 2 looped x K + 1 out = 4 stored layers)
# ============================================================================
.equ R0_DIM,          64
.equ R0_N_BLOCKS,     2         # 64 / 32
.equ R0_ROW_BYTES,    72        # 2 * 36
.equ R0_W_BYTES,      4608      # 64 * 72
.equ R0_BIAS_BYTES,   256       # 64 * 4
.equ R0_LAYER_STRIDE, 4864      # 4608 + 256
.equ R0_TOTAL_LAYERS, 4         # layer 0 (in), layers 1..2 (looped), layer 3 (out)
.equ R0_TOTAL_BYTES,  19456     # 4 * 4864

init_ring0_model:
    push rbx
    push r12
    # Deterministic xorshift64 populates x0[64], patch_vec[64], and 4 Q8_0 layers
    mov rbx, 0x51a7c0def00dbeef

    # Populate x0[64] in [-1.0, 1.0]
    lea rdi, [rip + model_x0]
    mov ecx, R0_DIM
.L_ix0:
    call next_rng
    and eax, 255
    sub eax, 128
    vcvtsi2ss xmm0, xmm0, eax
    vmulss xmm0, xmm0, dword ptr [rip + const_inv128]
    vmovss dword ptr [rdi], xmm0
    add rdi, 4
    dec ecx
    jnz .L_ix0

    # Populate patch_vec[64] = +0.25f (BIAS_ADD delta overlay)
    lea rdi, [rip + patch_vec]
    mov ecx, R0_DIM
    vmovss xmm0, dword ptr [rip + const_quarter]
.L_ipv:
    vmovss dword ptr [rdi], xmm0
    add rdi, 4
    dec ecx
    jnz .L_ipv

    # Populate 4 Q8_0 layers
    lea rdi, [rip + model_weights]
    mov r12d, R0_TOTAL_LAYERS
.L_ilay:
    mov r8d, R0_DIM                 # rows
.L_irow:
    mov r9d, R0_N_BLOCKS
.L_iblk:
    # scale = 0.008f
    vmovss xmm0, dword ptr [rip + const_scale]
    vmovss dword ptr [rdi], xmm0
    add rdi, 4
    mov r10d, 32
.L_iq:
    call next_rng
    and eax, 127
    sub eax, 64                     # signed int8 in [-64, 63]
    mov byte ptr [rdi], al
    inc rdi
    dec r10d
    jnz .L_iq
    dec r9d
    jnz .L_iblk
    dec r8d
    jnz .L_irow

    # 64 FP32 biases = 0.01f
    mov r8d, R0_DIM
    vmovss xmm0, dword ptr [rip + const_bias]
.L_ibias:
    vmovss dword ptr [rdi], xmm0
    add rdi, 4
    dec r8d
    jnz .L_ibias

    dec r12d
    jnz .L_ilay

    # Record FNV-1a hash of immutable base weights for Restart-Test verification
    lea rsi, [rip + model_weights]
    mov rcx, R0_TOTAL_BYTES
    call fnv1a_64
    mov [rip + base_weights_hash], rax

    pop r12
    pop rbx
    ret

# xorshift64 on rbx -> rax
next_rng:
    mov rax, rbx
    shl rax, 13
    xor rbx, rax
    mov rax, rbx
    shr rax, 7
    xor rbx, rax
    mov rax, rbx
    shl rax, 17
    xor rbx, rax
    mov rax, rbx
    ret

# run_forward(edi = K) -> rax = stream_a FNV-1a checksum, rdx = rdtsc cycles
run_forward:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov [rip + cur_k], rdi
    mov qword ptr [rip + layers_exec], 0
    mov qword ptr [rip + kv_writes], 0
    mov qword ptr [rip + patch_hits], 0

    # Copy x0 -> stream_a and stream_b
    lea rsi, [rip + model_x0]
    lea rdi, [rip + stream_a]
    lea rdx, [rip + stream_b]
    xor ecx, ecx
.L_cp_x0:
    vmovaps ymm0, ymmword ptr [rsi + rcx * 4]
    vmovaps ymmword ptr [rdi + rcx * 4], ymm0
    vmovaps ymmword ptr [rdx + rcx * 4], ymm0
    add ecx, 8
    cmp ecx, R0_DIM
    jb .L_cp_x0

    rdtsc
    shl rdx, 32
    or rax, rdx
    mov r14, rax                    # start tsc

    # Phase A: Input layer 0
    xor edi, edi
    xor esi, esi
    xor edx, edx
    call run_r0_layer

    # Phase B: Shared looped layers [1, 2] repeated K times
    xor r12d, r12d                  # pass = 0
.L_r0_pass:
    cmp r12, [rip + cur_k]
    jae .L_r0_out
    mov r13, [rip + cur_k]
    dec r13
    xor r15d, r15d
    cmp r12, r13
    sete r15b                       # last-loop-only KV cache write gate!

    mov edi, 1
    mov rsi, r15
    xor edx, edx
    call run_r0_layer
    call apply_r0_mhc

    mov edi, 2
    mov rsi, r15
    mov edx, 1
    call run_r0_layer
    call apply_r0_mhc

    inc r12
    jmp .L_r0_pass

    # Phase C: Output layer 3
.L_r0_out:
    mov edi, 3
    xor esi, esi
    xor edx, edx
    call run_r0_layer

    rdtsc
    shl rdx, 32
    or rax, rdx
    sub rax, r14
    mov r15, rax                    # elapsed cycles

    lea rsi, [rip + stream_a]
    mov rcx, R0_DIM * 4
    call fnv1a_64
    mov rdx, r15

    vzeroupper
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# run_r0_layer(edi = layer_idx, esi = write_kv, edx = kv_slot)
run_r0_layer:
    push rbx
    push r12
    push r13
    push r14
    push r15

    mov r12, rdi
    mov r13, rsi
    mov r14, rdx
    inc qword ptr [rip + layers_exec]

    # 1. RMSNorm(stream_a) -> layer_out
    lea rdi, [rip + stream_a]
    lea rsi, [rip + layer_out]
    vxorps ymm0, ymm0, ymm0
    xor ecx, ecx
.L_rn_sum:
    vmovaps ymm1, ymmword ptr [rdi + rcx * 4]
    vfmadd231ps ymm0, ymm1, ymm1
    add ecx, 8
    cmp ecx, R0_DIM
    jb .L_rn_sum
    vextractf128 xmm1, ymm0, 1
    vaddps xmm0, xmm0, xmm1
    vhaddps xmm0, xmm0, xmm0
    vhaddps xmm0, xmm0, xmm0
    vdivss xmm0, xmm0, dword ptr [rip + const_dim_f32]
    vaddss xmm0, xmm0, dword ptr [rip + const_eps]
    vsqrtss xmm0, xmm0, xmm0
    vmovss xmm2, dword ptr [rip + const_one]
    vdivss xmm2, xmm2, xmm0
    vbroadcastss ymm2, xmm2
    xor ecx, ecx
.L_rn_mul:
    vmovaps ymm1, ymmword ptr [rdi + rcx * 4]
    vmulps ymm1, ymm1, ymm2
    vmovaps ymmword ptr [rsi + rcx * 4], ymm1
    add ecx, 8
    cmp ecx, R0_DIM
    jb .L_rn_mul

    # 2. Quantize layer_out -> q_act (2 blocks of 32)
    lea rdi, [rip + layer_out]
    lea rsi, [rip + q_act]
    vmovdqa ymm10, ymmword ptr [rip + abs_mask_f32]
    vbroadcastss ymm11, dword ptr [rip + const_127]
    vbroadcastss ymm12, dword ptr [rip + const_neg127]
    mov ecx, R0_N_BLOCKS
.L_rq_blk:
    vandps ymm0, ymm10, ymmword ptr [rdi + 0]
    vandps ymm1, ymm10, ymmword ptr [rdi + 32]
    vandps ymm2, ymm10, ymmword ptr [rdi + 64]
    vandps ymm3, ymm10, ymmword ptr [rdi + 96]
    vmaxps ymm0, ymm0, ymm1
    vmaxps ymm2, ymm2, ymm3
    vmaxps ymm0, ymm0, ymm2
    vextractf128 xmm1, ymm0, 1
    vmaxps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0x4E
    vmaxps xmm0, xmm0, xmm1
    vpermilps xmm1, xmm0, 0xB1
    vmaxps xmm0, xmm0, xmm1

    vcomiss xmm0, dword ptr [rip + const_zero]
    jbe .L_rq_zero
    vmovss xmm1, dword ptr [rip + const_127]
    vdivss xmm2, xmm0, xmm1
    vdivss xmm3, xmm1, xmm0
    vmovss dword ptr [rsi], xmm2
    vbroadcastss ymm3, xmm3
    xor r8d, r8d
.L_rq_ch:
    vmovaps ymm4, ymmword ptr [rdi + r8 * 4]
    vmulps ymm4, ymm4, ymm3
    vminps ymm4, ymm4, ymm11
    vmaxps ymm4, ymm4, ymm12
    vcvtps2dq ymm4, ymm4
    vextracti128 xmm5, ymm4, 1
    vpackssdw xmm4, xmm4, xmm5
    vpacksswb xmm4, xmm4, xmm4
    vmovq qword ptr [rsi + 4 + r8], xmm4
    add r8, 8
    cmp r8, 32
    jb .L_rq_ch
    jmp .L_rq_next
.L_rq_zero:
    mov dword ptr [rsi], 0
    vxorps ymm4, ymm4, ymm4
    vmovdqu ymmword ptr [rsi + 4], ymm4
.L_rq_next:
    add rdi, 128
    add rsi, 36
    dec ecx
    jnz .L_rq_blk

    # 3. AVX2 Q8_0 INT8xINT8 GEMV + bias + ReLU
    mov rax, r12
    imul rax, R0_LAYER_STRIDE
    lea r15, [rip + model_weights]
    add r15, rax                    # W_ptr
    lea r9, [r15 + R0_W_BYTES]      # bias_ptr
    lea r10, [rip + layer_out]
    vmovdqa ymm15, ymmword ptr [rip + ones_i16]
    vxorps xmm14, xmm14, xmm14

    xor r11d, r11d
.L_rg_row:
    cmp r11, R0_DIM
    jae .L_rg_done
    vmovss xmm13, dword ptr [r9 + r11 * 4]
    mov rax, r11
    imul rax, R0_ROW_BYTES
    lea rsi, [r15 + rax]
    lea rdi, [rip + q_act]
    mov edx, R0_N_BLOCKS
.L_rg_blk:
    vmovdqu ymm0, ymmword ptr [rsi + 4]
    vmovdqu ymm1, ymmword ptr [rdi + 4]
    vpabsb ymm2, ymm0
    vpsignb ymm3, ymm1, ymm0
    vpmaddubsw ymm2, ymm2, ymm3
    vpmaddwd ymm2, ymm2, ymm15
    vextracti128 xmm4, ymm2, 1
    vpaddd xmm2, xmm2, xmm4
    vpshufd xmm4, xmm2, 0x4E
    vpaddd xmm2, xmm2, xmm4
    vpshufd xmm4, xmm2, 0xB1
    vpaddd xmm2, xmm2, xmm4
    vmovd eax, xmm2
    vcvtsi2ss xmm5, xmm5, eax
    vmovss xmm6, dword ptr [rsi]
    vmulss xmm6, xmm6, dword ptr [rdi]
    vfmadd231ss xmm13, xmm5, xmm6
    add rsi, 36
    add rdi, 36
    dec edx
    jnz .L_rg_blk
    vmaxss xmm13, xmm13, xmm14
    vmovss dword ptr [r10 + r11 * 4], xmm13
    inc r11
    jmp .L_rg_row

.L_rg_done:
    # 4. Optional Ring-0 Restart-Test BIAS_ADD patch on looped layer 1 (base weights untouched!)
    cmp qword ptr [rip + patch_enabled], 0
    je .L_r0_res
    cmp r12, 1
    jne .L_r0_res
    inc qword ptr [rip + patch_hits]
    lea rdi, [rip + layer_out]
    lea rsi, [rip + patch_vec]
    xor ecx, ecx
.L_rp_loop:
    vmovaps ymm0, ymmword ptr [rdi + rcx * 4]
    vaddps ymm0, ymm0, ymmword ptr [rsi + rcx * 4]
    vmovaps ymmword ptr [rdi + rcx * 4], ymm0
    add ecx, 8
    cmp ecx, R0_DIM
    jb .L_rp_loop

.L_r0_res:
    # 5. Residual update: stream_a += layer_out
    lea rdi, [rip + stream_a]
    lea rsi, [rip + layer_out]
    xor ecx, ecx
.L_rr_loop:
    vmovaps ymm0, ymmword ptr [rdi + rcx * 4]
    vaddps ymm0, ymm0, ymmword ptr [rsi + rcx * 4]
    vmovaps ymmword ptr [rdi + rcx * 4], ymm0
    add ecx, 8
    cmp ecx, R0_DIM
    jb .L_rr_loop

    # 6. Last-loop-only KV cache write gate
    test r13, r13
    jz .L_r0_ret
    inc qword ptr [rip + kv_writes]
    mov rax, r14
    imul rax, R0_DIM * 4
    lea rdi, [rip + kv_cache]
    add rdi, rax
    lea rsi, [rip + stream_a]
    xor ecx, ecx
.L_rkv_cp:
    vmovaps ymm0, ymmword ptr [rsi + rcx * 4]
    vmovaps ymmword ptr [rdi + rcx * 4], ymm0
    add ecx, 8
    cmp ecx, R0_DIM
    jb .L_rkv_cp

.L_r0_ret:
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    ret

# 2-stream mHC Sinkhorn mixing ([[0.75, 0.25], [0.25, 0.75]])
apply_r0_mhc:
    vbroadcastss ymm4, dword ptr [rip + const_m00]
    vbroadcastss ymm5, dword ptr [rip + const_m01]
    lea rdi, [rip + stream_a]
    lea rsi, [rip + stream_b]
    xor ecx, ecx
.L_rmhc:
    vmovaps ymm0, ymmword ptr [rdi + rcx * 4]
    vmovaps ymm1, ymmword ptr [rsi + rcx * 4]
    vmulps ymm2, ymm0, ymm4
    vfmadd231ps ymm2, ymm1, ymm5
    vmulps ymm3, ymm0, ymm5
    vfmadd231ps ymm3, ymm1, ymm4
    vmovaps ymmword ptr [rdi + rcx * 4], ymm2
    vmovaps ymmword ptr [rsi + rcx * 4], ymm3
    add ecx, 8
    cmp ecx, R0_DIM
    jb .L_rmhc
    ret

run_and_print:
    push r12
    push r13
    call run_forward
    mov r12, rax                    # cksum
    mov r13, rdx                    # cycles

    lea rsi, [rip + msg_run_k]
    call serial_puts
    mov rdi, [rip + cur_k]
    call serial_put_u64

    lea rsi, [rip + msg_run_lay]
    call serial_puts
    mov rdi, [rip + layers_exec]
    call serial_put_u64

    lea rsi, [rip + msg_run_kv]
    call serial_puts
    mov rdi, [rip + kv_writes]
    call serial_put_u64

    lea rsi, [rip + msg_run_pat]
    call serial_puts
    mov rdi, [rip + patch_hits]
    call serial_put_u64

    lea rsi, [rip + msg_run_ck]
    call serial_puts
    mov rdi, r12
    call serial_put_hex64

    lea rsi, [rip + msg_run_cyc]
    call serial_puts
    mov rdi, r13
    call serial_put_u64

    lea rsi, [rip + msg_nl]
    call serial_puts
    mov rax, r12
    pop r13
    pop r12
    ret

# Automated Ring-0 Selftest: K=1, K=2, K=4, Patched K=2, Unpatched Restart Test + Base Hash Check
cmd_selftest:
    push r12
    push r13
    push r14

    mov qword ptr [rip + patch_enabled], 0
    mov edi, 1
    call run_and_print
    cmp qword ptr [rip + kv_writes], 2
    jne .L_st_fail
    cmp qword ptr [rip + layers_exec], 4
    jne .L_st_fail

    mov edi, 2
    call run_and_print
    mov r12, rax                    # base K=2 cksum
    cmp qword ptr [rip + kv_writes], 2
    jne .L_st_fail
    cmp qword ptr [rip + layers_exec], 6
    jne .L_st_fail

    mov edi, 4
    call run_and_print
    cmp qword ptr [rip + kv_writes], 2
    jne .L_st_fail
    cmp qword ptr [rip + layers_exec], 10
    jne .L_st_fail

    # Apply Restart-Test delta patch
    mov qword ptr [rip + patch_enabled], 1
    mov edi, 2
    call run_and_print
    mov r13, rax                    # patched K=2 cksum
    cmp r13, r12
    je .L_st_fail
    cmp qword ptr [rip + patch_hits], 2
    jne .L_st_fail

    # Disable patch -> Restart Test must restore exact base K=2 checksum & base weights hash!
    mov qword ptr [rip + patch_enabled], 0
    mov edi, 2
    call run_and_print
    cmp rax, r12
    jne .L_st_fail

    lea rsi, [rip + model_weights]
    mov rcx, R0_TOTAL_BYTES
    call fnv1a_64
    cmp rax, [rip + base_weights_hash]
    jne .L_st_fail

    lea rsi, [rip + msg_st_pass]
    call serial_puts
    pop r14
    pop r13
    pop r12
    ret

.L_st_fail:
    lea rsi, [rip + msg_st_fail]
    call serial_puts
    pop r14
    pop r13
    pop r12
    ret

# ============================================================================
# COM1 Serial (0x3F8), VGA (0xB8000), FNV-1a, and String Helpers
# ============================================================================
serial_init:
    mov dx, 0x3F9
    xor al, al
    out dx, al
    mov dx, 0x3FB
    mov al, 0x80
    out dx, al
    mov dx, 0x3F8
    mov al, 0x01                    # 115200 baud
    out dx, al
    mov dx, 0x3F9
    xor al, al
    out dx, al
    mov dx, 0x3FB
    mov al, 0x03                    # 8N1
    out dx, al
    mov dx, 0x3FA
    mov al, 0xC7                    # FIFO
    out dx, al
    mov dx, 0x3FC
    mov al, 0x0B
    out dx, al
    ret

serial_putc_raw:
    push rdx
    push rax
    mov dx, 0x3FD
.L_sp_wait:
    in al, dx
    test al, 0x20
    jz .L_sp_wait
    pop rax
    mov dx, 0x3F8
    out dx, al
    pop rdx
    ret

serial_putc:
    cmp al, 10                      # translate '\n' -> "\r\n" for raw PTYs
    jne serial_putc_raw
    push rax
    mov al, 13
    call serial_putc_raw
    pop rax
    jmp serial_putc_raw

serial_puts:
.L_sps:
    mov al, byte ptr [rsi]
    test al, al
    jz .L_sps_done
    call serial_putc
    inc rsi
    jmp .L_sps
.L_sps_done:
    ret

serial_getc:
    mov dx, 0x3FD
.L_sg_wait:
    in al, dx
    test al, 0x01
    jz .L_sg_wait
    mov dx, 0x3F8
    in al, dx
    ret

serial_readline:
    lea rdi, [rip + line_buf]
    xor ecx, ecx
    mov byte ptr [rip + esc_state], 0
.L_srl:
    call serial_getc

    # Dedup LF immediately following CR (CRLF from Enter on some terminals)
    cmp byte ptr [rip + last_was_cr], 0
    je .L_srl_chk_esc
    mov byte ptr [rip + last_was_cr], 0
    cmp al, 10
    je .L_srl

.L_srl_chk_esc:
    mov dl, byte ptr [rip + esc_state]
    test dl, dl
    jz .L_srl_normal
    cmp dl, 1
    jne .L_srl_esc_csi
    # After 0x1B: '[' (CSI) or 'O' (SS3) enters multi-byte sequence; else finish
    cmp al, '['
    je .L_srl_enter_csi
    cmp al, 'O'
    je .L_srl_enter_csi
    mov byte ptr [rip + esc_state], 0
    jmp .L_srl
.L_srl_enter_csi:
    mov byte ptr [rip + esc_state], 2
    jmp .L_srl
.L_srl_esc_csi:
    # Final byte of ANSI CSI/SS3 sequence lies in 0x40..=0x7E
    cmp al, 0x40
    jb .L_srl
    cmp al, 0x7E
    ja .L_srl
    mov byte ptr [rip + esc_state], 0
    jmp .L_srl

.L_srl_normal:
    cmp al, 0x1B                    # ESC starts ANSI escape sequence
    jne .L_srl_not_esc
    mov byte ptr [rip + esc_state], 1
    jmp .L_srl

.L_srl_not_esc:
    cmp al, 13                      # CR (Enter on raw PTY)
    jne .L_srl_not_cr
    mov byte ptr [rip + last_was_cr], 1
    jmp .L_srl_eol

.L_srl_not_cr:
    cmp al, 10                      # LF (piped stdin / scripts)
    je .L_srl_eol

    cmp al, 3                       # Ctrl-C: cancel current line cleanly
    jne .L_srl_not_ctrlc
    mov al, '^'
    call serial_putc
    mov al, 'C'
    call serial_putc
    mov al, 10
    call serial_putc
    xor ecx, ecx
    mov byte ptr [rdi], 0
    ret

.L_srl_not_ctrlc:
    cmp al, 4                       # Ctrl-D on empty line -> clean ACPI shutdown
    jne .L_srl_not_ctrld
    test ecx, ecx
    jnz .L_srl
    lea rsi, [rip + kw_shutdown]
.L_srl_copy_sd:
    mov al, byte ptr [rsi]
    mov byte ptr [rdi + rcx], al
    test al, al
    jz .L_srl_echo_sd
    inc rsi
    inc ecx
    jmp .L_srl_copy_sd
.L_srl_echo_sd:
    lea rsi, [rip + kw_shutdown]
    call serial_puts
    mov al, 10
    call serial_putc
    ret

.L_srl_not_ctrld:
    cmp al, 8                       # Backspace (0x08)
    je .L_srl_bs
    cmp al, 127                     # DEL (0x7F, Backspace on Linux/macOS PTYs)
    je .L_srl_bs

    # Ignore other non-printable control characters
    cmp al, 0x20
    jb .L_srl
    cmp al, 0x7E
    ja .L_srl

    cmp ecx, 60
    jae .L_srl
    mov byte ptr [rdi + rcx], al
    inc ecx
    call serial_putc                # live echo to raw terminal
    jmp .L_srl

.L_srl_bs:
    test ecx, ecx
    jz .L_srl
    dec ecx
    mov al, 8
    call serial_putc_raw
    mov al, ' '
    call serial_putc_raw
    mov al, 8
    call serial_putc_raw
    jmp .L_srl

.L_srl_eol:
    mov al, 10
    call serial_putc
.L_srl_trim:
    test ecx, ecx
    jz .L_srl_done
    cmp byte ptr [rdi + rcx - 1], ' '
    jne .L_srl_done
    dec ecx
    jmp .L_srl_trim
.L_srl_done:
    mov byte ptr [rdi + rcx], 0
    ret

serial_put_u64:
    push rbx
    sub rsp, 32
    mov rax, rdi
    lea rbx, [rsp + 31]
    mov byte ptr [rbx], 0
    mov r8, 10
.L_su_div:
    xor edx, edx
    div r8
    add dl, '0'
    dec rbx
    mov byte ptr [rbx], dl
    test rax, rax
    jnz .L_su_div
    mov rsi, rbx
    call serial_puts
    add rsp, 32
    pop rbx
    ret

serial_put_hex64:
    push rbx
    push r12
    mov rbx, rdi
    lea r12, [rip + hex_chars]
    mov ecx, 16
.L_sh_loop:
    rol rbx, 4
    mov rax, rbx
    and eax, 0x0f
    mov al, byte ptr [r12 + rax]
    call serial_putc
    dec ecx
    jnz .L_sh_loop
    pop r12
    pop rbx
    ret

vga_banner:
    mov rdi, 0xB8000
    lea rsi, [rip + msg_vga]
    mov ah, 0x0A                    # bright green on black
.L_vga_l:
    lodsb
    test al, al
    jz .L_vga_done
    stosw
    jmp .L_vga_l
.L_vga_done:
    ret

fnv1a_64:
    mov rax, 0xcbf29ce484222325
    mov r9,  0x00000100000001b3
.L_fnv_l:
    movzx rdx, byte ptr [rsi]
    xor rax, rdx
    imul rax, r9
    inc rsi
    dec rcx
    jnz .L_fnv_l
    ret

str_eq:
.L_se_l:
    mov al, byte ptr [rdi]
    mov dl, byte ptr [rsi]
    cmp al, dl
    jne .L_se_no
    test al, al
    jz .L_se_yes
    inc rdi
    inc rsi
    jmp .L_se_l
.L_se_yes:
    mov eax, 1
    ret
.L_se_no:
    xor eax, eax
    ret

# ============================================================================
# Read-Only Data & 64-bit GDT
# ============================================================================
.section .rodata
.align 32
ones_i16:
    .word 1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1
abs_mask_f32:
    .long 0x7fffffff,0x7fffffff,0x7fffffff,0x7fffffff
    .long 0x7fffffff,0x7fffffff,0x7fffffff,0x7fffffff
const_127:      .float 127.0
const_neg127:   .float -127.0
const_dim_f32:  .float 64.0
const_eps:      .float 1.0e-6
const_one:      .float 1.0
const_zero:     .float 0.0
const_inv128:   .float 0.0078125
const_quarter:  .float 0.25
const_scale:    .float 0.008
const_bias:     .float 0.01
const_m00:      .float 0.75
const_m01:      .float 0.25

.align 8
gdt64:
    .quad 0x0000000000000000        # null descriptor
    .quad 0x00AF9A000000FFFF        # 0x08: 64-bit Ring-0 code
    .quad 0x00AF92000000FFFF        # 0x10: 64-bit Ring-0 data
gdt64_end:
gdt64_ptr:
    .word gdt64_end - gdt64 - 1
    .quad gdt64

hex_chars:      .ascii "0123456789abcdef"
msg_vga:        .asciz "loopbridge Ring-0 Bare-Metal x86-64 AVX2 AI Kernel [ZERO LINUX / ZERO LIBC]"
msg_banner:     .asciz "\n====================================================================\n  loopbridge Bare-Metal Ring-0 OS (x86-64 Long Mode, 2 MiB Huge Pages)\n  Zero Linux | Zero libc | Direct AVX2 Q8_0 Looped + Restart-Test\n====================================================================\n"
msg_probe_hdr:  .asciz "[RING0] Hardware Silicon Probe:\n"
msg_cpu_lbl:    .asciz "  CPU Brand:  "
msg_avx_lbl:    .asciz "  AVX2+FMA:   "
msg_yes:        .asciz "ENABLED (CR4.OSXSAVE + XCR0=0x7)\n"
msg_no:         .asciz "UNAVAILABLE\n"
msg_ring0_mem:  .asciz "  Paging:     Identity 0..1 GiB via 2 MiB Huge Pages\n"
msg_ready:      .asciz "[RING0] Immutable Q8_0 model ready (dim=64, 1+2xK+1, 2-stream mHC).\n[RING0] Type 'help', 'selftest', or 'shutdown' (Ctrl-D or Ctrl-A X to exit).\n"
msg_prompt:     .asciz "loopbridge-ring0> "
msg_help:       .asciz "Commands: help | probe | run 1 | run 2 | run 4 | patch on | patch off | selftest | shutdown\n"
msg_unknown:    .asciz "Unknown command (try: help | probe | run 1 | run 2 | run 4 | patch on | patch off | selftest | shutdown)\n"
msg_patch_on:   .asciz "[RING0] Restart-Test BIAS_ADD overlay ENABLED on looped layer 1 (base weights untouched)\n"
msg_patch_off:  .asciz "[RING0] Restart-Test overlay DISABLED (base checkpoint restored)\n"
msg_shutdown:   .asciz "[RING0] Powering off cleanly via ACPI PM1a...\n"
msg_run_k:      .asciz "RING0_RUN k="
msg_run_lay:    .asciz " layers_exec="
msg_run_kv:     .asciz " kv_writes="
msg_run_pat:    .asciz " patch_hits="
msg_run_ck:     .asciz " cksum="
msg_run_cyc:    .asciz " cycles="
msg_st_pass:    .asciz "LOOPBRIDGE_RING0_SELFTEST=PASS (K=1/2/4, constant last-loop KV, delta patch, Restart-Test base hash intact)\n"
msg_st_fail:    .asciz "LOOPBRIDGE_RING0_SELFTEST=FAIL\n"
msg_nl:         .asciz "\n"

kw_help:        .asciz "help"
kw_probe:       .asciz "probe"
kw_run1:        .asciz "run 1"
kw_run2:        .asciz "run 2"
kw_run4:        .asciz "run 4"
kw_patch_on:    .asciz "patch on"
kw_patch_off:   .asciz "patch off"
kw_selftest:    .asciz "selftest"
kw_shutdown:    .asciz "shutdown"

# ============================================================================
# BSS: 4 KiB-Aligned Page Tables, Ring-0 Stack, Contiguous Model & Scratchpad
# ============================================================================
.section .bss
.align 4096
pml4_table:     .space 4096
pdpt_table:     .space 4096
pd_table:       .space 4096

.align 64
boot_stack:     .space 16384
boot_stack_top:

.align 64
model_x0:       .space 256
patch_vec:      .space 256
stream_a:       .space 256
stream_b:       .space 256
layer_out:      .space 256
q_act:          .space 128
kv_cache:       .space 512          # 2 looped layers * 64 * 4 (constant for any K!)
model_weights:  .space 19456

brand_buf:      .space 64
line_buf:       .space 64
last_was_cr:    .byte 0
esc_state:      .byte 0
.align 8
has_avx2:       .quad 0
cur_k:          .quad 0
layers_exec:    .quad 0
kv_writes:      .quad 0
patch_enabled:  .quad 0
patch_hits:     .quad 0
base_weights_hash: .quad 0
