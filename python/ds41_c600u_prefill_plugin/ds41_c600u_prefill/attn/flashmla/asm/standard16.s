	.text
	.weak	__cxa_pure_virtual              ; -- Begin function __cxa_pure_virtual
	.p2align	3
	.type	__cxa_pure_virtual,@function
	__cxa_pure_virtual:                     ; @__cxa_pure_virtual
; %bb.0:
	arrive 0
	trap 2
.Lfunc_end0:
	.size	__cxa_pure_virtual, .Lfunc_end0-__cxa_pure_virtual
	; -- End function
	.section	.MetaXGPU.csdata
; Function info:
	; codeLenInByte = 16
	; NumSTRegs: 0
	; NumMTRegs: 1
	; PrivateSize: 0
	.text
	.weak	__cxa_deleted_virtual           ; -- Begin function __cxa_deleted_virtual
	.p2align	3
	.type	__cxa_deleted_virtual,@function
	__cxa_deleted_virtual:                  ; @__cxa_deleted_virtual
; %bb.0:
	arrive 0
	trap 2
.Lfunc_end1:
	.size	__cxa_deleted_virtual, .Lfunc_end1-__cxa_deleted_virtual
	; -- End function
	.section	.MetaXGPU.csdata
; Function info:
	; codeLenInByte = 16
	; NumSTRegs: 0
	; NumMTRegs: 1
	; PrivateSize: 0
	.section	.text._Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams,#alloc,#execinstr
	.protected	_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams ; -- Begin function _Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams
	.globl	_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams
	.p2align	8
	.type	_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams,@function
	_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams: ; @_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams
	; %bb.0:                                ; %v1
	ldu_b64 s50, s0, 0x80
	and_b32 r255, 0x3ff, r0
	and_b32 r1, 63, r255
	sshl_b32 s4, 4, s4
	shl_b32 r1, 4, r1
	smov_b32 s60, 0x42800000
	snop 4
	shl_add_u32 r1, 8, s4, r1
	add_u32 r2, 0x1000, r1
	arrive slcnt(0)
	snop 5
	ldg_b128 r8, s50, r1, 0x0
	ldg_b128 r12, s50, r1, 0x400
	ldg_b128 r16, s50, r1, 0x800
	ldg_b128 r20, s50, r1, 0xc00
	arrive gvmcnt(0)
	max_f32 r8, abs(r8), abs(r9)
	max_f32 r10, abs(r10), abs(r11)
	max_f32 r12, abs(r12), abs(r13)
	max_f32 r14, abs(r14), abs(r15)
	max_f32 r16, abs(r16), abs(r17)
	max_f32 r18, abs(r18), abs(r19)
	max_f32 r20, abs(r20), abs(r21)
	max_f32 r22, abs(r22), abs(r23)
	max_f32 r8, r8, r10
	max_f32 r12, r12, r14
	max_f32 r16, r16, r18
	max_f32 r20, r20, r22
	max_f32 r8, r8, r12
	max_f32 r16, r16, r20
	max_f32 r8, r8, r16
	cmp_nle_f32 s58, r8, s60
	smov_b32 s16, 16
	snop 5
	scmp_ne_u64 s58, 0
	snop 5
	bra_smskz Lskip
LcheckRow:
	ldu_b64 s50, s0, 0x80
	and_b32 r1, 63, r0
	shl_b32 r1, 2, r1
	shl_add_u32 r1, 8, s4, r1
	smov_b32 s60, 0x42800000
	snop 5
	arrive slcnt(0)
	ldg_b32 r2, s50, r1, 0x0
	arrive gvmcnt(0)
	cmp_nle_f32 s58, abs(r2), s60
	snop 5
	scmp_ne_u64 s58, 0
	snop 5
	bra_smskz Ladvance
	and_b32 r255, 0x3ff, r0
	ldu_b64 s2, s0, 0x78
	ldu_b32 s5, s0, 0x0
	ldu_b32 s6, s0, 0x20
	ldu_b256 s40, s0, 0x28
	ldu_b64 s48, s0, 0x48
	ldu_b64 s50, s0, 0x80
	ldu_b64 s52, s0, 0x88
	shl_b32 r20, 4, r255
	and_b32 r21, 63, r255
	shr_b32 r22, 6, r255
	and_b32 r10, 4, r22
	and_b32 r11, 3, r22
	and_b32 r12, 0, r22
	shr_b32 r12, 1, r12
	or_b32 r13, r11, r12
	rfl_b32 s32, r10
	cmp_eq_u32 s34, 0, r10
	shl_b32 r249, 1, r13
	and_b32 r14, 2, r13
	and_b32 r15, 1, r13
	shl_add_u32 r14, 1, r14, r15
	snop 4
	csel_b32 r22, r14, r249, s34
	rfl_b32 s20, r20
	smov_b32 s19, md
	and_b32 r23, 0xf, r21
	shr_b32 r24, 4, r21
	and_b32 r1, 3, r22
	shl_add_u32 r28, 6, r23, r24
	shl_add_u32 r2, 10, r1, r28
	shl_b32 r247, 4, r2
	and_b32 r1, 4, r22
	shl_add_u32 r2, 2, r1, r23
	and_b32 r1, 1, r22
	shl_b32 r1, 14, r1
	shl_add_u32 r1, 8, r2, r1
	mov_b32 r3, r24
	and_b32 r16, 1, r2
	and_b32 r17, 4, r2
	and_b32 r18, 2, r2
	shr_b32 r17, 1, r17
	shl_add_u32 r18, 1, r18, r16
	or_b32 r18, r17, r18
	xor_b32 r3, r3, r18
	shl_add_u32 r232, 4, r3, r1
	add_u32 r233, 0x8000, r232
	add_u32 r234, 0x10000, r232
	shr_b32 r2, 2, r21
	and_b32 r3, 3, r21
	shr_b32 r1, 1, r22
	and_b32 r4, 1, r22
	shl_b32 r1, 13, r1
	shl_add_u32 r1, 7, r4, r1
	shl_add_u32 r1, 8, r2, r1
	and_b32 r4, 1, r3
	shl_add_u32 r1, 3, r4, r1
	and_b32 r16, 1, r2
	and_b32 r17, 4, r2
	and_b32 r18, 2, r2
	shr_b32 r17, 1, r17
	shl_add_u32 r18, 1, r18, r16
	or_b32 r18, r17, r18
	xor_b32 r3, r3, r18
	shl_add_u32 r235, 4, r3, r1
	xor_b32 r236, 8, r235
	add_u32 r237, 0x8000, r235
	add_u32 r238, 0x8000, r236
	add_u32 r239, 0x10000, r235
	add_u32 r240, 0x10000, r236
	shl_add_u32 r8, 6, r13, r21
	shl_b32 r8, 4, r8
	add_u32 r241, 0x18000, r8
	xor_b32 r242, 0x400, r241
	shl_add_u32 r8, 6, r22, r21
	shl_b32 r8, 3, r8
	add_u32 r243, 0x1a000, r8
	shl_b32 r1, 3, r21
	add_u32 r244, 0x1a000, r1
	add_u32 r244, 0x1a000, r1
	shr_b32 r2, 4, r255
	and_b32 r2, 31, r2
	and_b32 r3, 15, r255
	shl_b32 r245, 2, r2
	and_b32 r16, 1, r2
	and_b32 r17, 4, r2
	and_b32 r18, 2, r2
	shr_b32 r17, 1, r17
	shl_add_u32 r18, 1, r18, r16
	or_b32 r18, r17, r18
	xor_b32 r3, r3, r18
	shl_b32 r246, 4, r3
	arrive slcnt(0)
	smov_b32 s7, s6
	smov_b32 s8, 0x3f800000
	smov_b32 s9, 0x3f800000
	smov_b32 s10, 0x03020706
	smov_b32 s12, 0
	smov_b32 s13, 0
	sadd_co_u32 s21, 0x2000, s20
	sadd_co_u32 s22, 0x4000, s20
	sadd_co_u32 s23, 0x6000, s20
	sadd_co_u32 s24, 0x8000, s20
	sadd_co_u32 s25, 0xa000, s20
	sadd_co_u32 s26, 0xc000, s20
	sadd_co_u32 s27, 0xe000, s20
	sadd_co_u32 s28, 0x10000, s20
	sadd_co_u32 s29, 0x12000, s20
	sadd_co_u32 s30, 0x14000, s20
	sadd_co_u32 s31, 0x16000, s20
	mov_b32 r1, s4
	mul_u32 r1, 0xa00, r1
	add_u32 r245, r1, r245
	shl_b32 r2, 16, s4
	add_u32 r247, r2, r247
	snop 5
Lrow:
	and_b32 r110, 1, r22
	shl_add_u32 r110, 4, r110, r23
	shl_b32 r110, 2, r110
	shl_add_u32 r110, 8, s4, r110
	snop 5
	ldg_b32 r212, s50, r110, 0x0
	ldg_b32 r214, s50, r110, 0x80
	arrive gvmcnt(0)
	sub_f32 r212, 0, r212
	sub_f32 r214, 0, r214
	mov_b32 r213, r212
	mov_b32 r215, r214
	ldg_b32 r248, s44, r245, 0x0
	arrive gvmcnt(0)
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	smov_b32 md, s20
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s21
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s22
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s23
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	add_u32 r245, 0x80, r245
	snop 4
	ldg_b32 r248, s44, r245, 0x0
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz LpvInit
	and_b32 r184, 2, r249
	shl_add_u32 r184, 8, r184, r247
	xor_b32 r185, 0x4000, r184
	add_u32 r186, 0x80, r184
	add_u32 r187, 0x80, r185
	add_u32 r188, 0x100, r184
	add_u32 r189, 0x100, r185
	add_u32 r190, 0x180, r184
	add_u32 r191, 0x180, r185
	add_u32 r192, 0x8000, r184
	add_u32 r193, 0x8000, r185
	add_u32 r194, 0x8080, r184
	add_u32 r195, 0x8080, r185
	add_u32 r196, 0x8100, r184
	add_u32 r197, 0x8100, r185
	add_u32 r198, 0x8180, r184
	add_u32 r199, 0x8180, r185
	ldg_b128 r0, s40, r184, 0x0
	ldg_b128 r4, s40, r185, 0x0
	ldg_b128 r8, s40, r184, 0x40
	ldg_b128 r12, s40, r185, 0x40
	ldg_b128 r16, s40, r186, 0x0
	ldg_b128 r20, s40, r187, 0x0
	ldg_b128 r24, s40, r186, 0x40
	ldg_b128 r28, s40, r187, 0x40
	ldg_b128 r32, s40, r188, 0x0
	ldg_b128 r36, s40, r189, 0x0
	ldg_b128 r40, s40, r188, 0x40
	ldg_b128 r44, s40, r189, 0x40
	ldg_b128 r48, s40, r190, 0x0
	ldg_b128 r52, s40, r191, 0x0
	ldg_b128 r56, s40, r190, 0x40
	ldg_b128 r60, s40, r191, 0x40
	ldg_b128 r64, s40, r192, 0x0
	ldg_b128 r68, s40, r193, 0x0
	ldg_b128 r72, s40, r192, 0x40
	ldg_b128 r76, s40, r193, 0x40
	ldg_b128 r80, s40, r194, 0x0
	ldg_b128 r84, s40, r195, 0x0
	ldg_b128 r88, s40, r194, 0x40
	ldg_b128 r92, s40, r195, 0x40
	ldg_b128 r96, s40, r196, 0x0
	ldg_b128 r100, s40, r197, 0x0
	ldg_b128 r104, s40, r196, 0x40
	ldg_b128 r108, s40, r197, 0x40
	ldg_b128 r112, s40, r198, 0x0
	ldg_b128 r116, s40, r199, 0x0
	ldg_b128 r120, s40, r198, 0x40
	ldg_b128 r124, s40, r199, 0x40
	shl_b64 r204, 0, 0
	shl_b64 r206, 0, 0
	mov_b32 r208, 0
	mov_b32 r209, 0xff800000
	mov_b32 r210, 0
	mov_b32 r211, 0xff800000
	bra LdoneInit
LpvInit:
	shl_b64 r0, 0, 0
	shl_b64 r2, 0, 0
	shl_b64 r4, 0, 0
	shl_b64 r6, 0, 0
	shl_b64 r8, 0, 0
	shl_b64 r10, 0, 0
	shl_b64 r12, 0, 0
	shl_b64 r14, 0, 0
	shl_b64 r16, 0, 0
	shl_b64 r18, 0, 0
	shl_b64 r20, 0, 0
	shl_b64 r22, 0, 0
	shl_b64 r24, 0, 0
	shl_b64 r26, 0, 0
	shl_b64 r28, 0, 0
	shl_b64 r30, 0, 0
	shl_b64 r32, 0, 0
	shl_b64 r34, 0, 0
	shl_b64 r36, 0, 0
	shl_b64 r38, 0, 0
	shl_b64 r40, 0, 0
	shl_b64 r42, 0, 0
	shl_b64 r44, 0, 0
	shl_b64 r46, 0, 0
	shl_b64 r48, 0, 0
	shl_b64 r50, 0, 0
	shl_b64 r52, 0, 0
	shl_b64 r54, 0, 0
	shl_b64 r56, 0, 0
	shl_b64 r58, 0, 0
	shl_b64 r60, 0, 0
	shl_b64 r62, 0, 0
	shl_b64 r64, 0, 0
	shl_b64 r66, 0, 0
	shl_b64 r68, 0, 0
	shl_b64 r70, 0, 0
	shl_b64 r72, 0, 0
	shl_b64 r74, 0, 0
	shl_b64 r76, 0, 0
	shl_b64 r78, 0, 0
	shl_b64 r80, 0, 0
	shl_b64 r82, 0, 0
	shl_b64 r84, 0, 0
	shl_b64 r86, 0, 0
	shl_b64 r88, 0, 0
	shl_b64 r90, 0, 0
	shl_b64 r92, 0, 0
	shl_b64 r94, 0, 0
	shl_b64 r96, 0, 0
	shl_b64 r98, 0, 0
	shl_b64 r100, 0, 0
	shl_b64 r102, 0, 0
	shl_b64 r104, 0, 0
	shl_b64 r106, 0, 0
	shl_b64 r108, 0, 0
	shl_b64 r110, 0, 0
	shl_b64 r112, 0, 0
	shl_b64 r114, 0, 0
	shl_b64 r116, 0, 0
	shl_b64 r118, 0, 0
	shl_b64 r120, 0, 0
	shl_b64 r122, 0, 0
	shl_b64 r124, 0, 0
	shl_b64 r126, 0, 0
LdoneInit:
	arrive 0
	barrier
	smov_b32 s18, 3
	xor_b32 r254, 64, r232
	xor_b32 r250, 64, r239
	xor_b32 r251, 64, r240
	add_u32 r245, 0x80, r245
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	ldg_b32 r248, s44, r245, 0x0
	smov_b32 md, s24
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s25
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s26
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s27
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv0
	lds_b128 r128, r232, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r232, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r232, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r232, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	mma_f32_16x16x16bf16 r168, r128, r0, r204
	mma_f32_16x16x16bf16 r172, r128, r64, r204
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	mma_f32_16x16x16bf16 r168, r130, r2, r168
	mma_f32_16x16x16bf16 r172, r130, r66, r172
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	mma_f32_16x16x16bf16 r168, r132, r8, r168
	mma_f32_16x16x16bf16 r172, r132, r72, r172
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	mma_f32_16x16x16bf16 r168, r134, r10, r168
	mma_f32_16x16x16bf16 r172, r134, r74, r172
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	mma_f32_16x16x16bf16 r168, r136, r16, r168
	mma_f32_16x16x16bf16 r172, r136, r80, r172
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	mma_f32_16x16x16bf16 r168, r138, r18, r168
	mma_f32_16x16x16bf16 r172, r138, r82, r172
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	mma_f32_16x16x16bf16 r168, r140, r24, r168
	mma_f32_16x16x16bf16 r172, r140, r88, r172
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	mma_f32_16x16x16bf16 r168, r142, r26, r168
	mma_f32_16x16x16bf16 r172, r142, r90, r172
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	mma_f32_16x16x16bf16 r168, r144, r32, r168
	mma_f32_16x16x16bf16 r172, r144, r96, r172
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	mma_f32_16x16x16bf16 r168, r146, r34, r168
	mma_f32_16x16x16bf16 r172, r146, r98, r172
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	mma_f32_16x16x16bf16 r168, r148, r40, r168
	mma_f32_16x16x16bf16 r172, r148, r104, r172
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	mma_f32_16x16x16bf16 r168, r150, r42, r168
	mma_f32_16x16x16bf16 r172, r150, r106, r172
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r168, r152, r48, r168
	mma_f32_16x16x16bf16 r172, r152, r112, r172
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r168, r154, r50, r168
	mma_f32_16x16x16bf16 r172, r154, r114, r172
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r168, r156, r56, r168
	mma_f32_16x16x16bf16 r172, r156, r120, r172
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r168, r158, r58, r168
	mma_f32_16x16x16bf16 r172, r158, r122, r172
	snop 3
	sts_b128 r241, 0x0, r160
	sts_b128 r241, 0x1000, r164
	bra Ldone0
Lpv0:
Ldone0:
	arrive 0
	barrier
	xor_b32 r254, 64, r233
	xor_b32 r250, 64, r235
	xor_b32 r251, 64, r236
	add_u32 r245, 0x80, r245
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	ldg_b32 r248, s44, r245, 0x0
	smov_b32 md, s28
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s29
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s30
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s31
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv1
	lds_b128 r184, r242, 0x0
	lds_b128 r188, r242, 0x1000
	lds_b128 r128, r233, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r233, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r233, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r233, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(8)
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	pk_fma_f32 r184, r168, s8, r184
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	pk_fma_f32 r188, r172, s8, r188
	mma_f32_16x16x16bf16 r176, r128, r0, r204
	pk_fma_f32 r186, r170, s8, r186
	mma_f32_16x16x16bf16 r180, r128, r64, r204
	pk_fma_f32 r190, r174, s8, r190
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	max_f32 r209, r209, r184
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	max_f32 r211, r211, r188
	mma_f32_16x16x16bf16 r176, r130, r2, r176
	max_f32 r209, r209, r185
	mma_f32_16x16x16bf16 r180, r130, r66, r180
	max_f32 r211, r211, r189
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	max_f32 r209, r209, r186
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	max_f32 r211, r211, r190
	mma_f32_16x16x16bf16 r176, r132, r8, r176
	max_f32 r209, r209, r187
	mma_f32_16x16x16bf16 r180, r132, r72, r180
	max_f32 r211, r211, r191
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	pk_fma_f32 r184, r184, s6, r212
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	pk_fma_f32 r188, r188, s6, r214
	mma_f32_16x16x16bf16 r176, r134, r10, r176
	pk_fma_f32 r186, r186, s6, r212
	mma_f32_16x16x16bf16 r180, r134, r74, r180
	pk_fma_f32 r190, r190, s6, r214
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	exp_f32 r196, r184
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	exp_f32 r200, r188
	mma_f32_16x16x16bf16 r176, r136, r16, r176
	exp_f32 r197, r185
	mma_f32_16x16x16bf16 r180, r136, r80, r180
	exp_f32 r201, r189
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	exp_f32 r198, r186
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	exp_f32 r202, r190
	mma_f32_16x16x16bf16 r176, r138, r18, r176
	exp_f32 r199, r187
	mma_f32_16x16x16bf16 r180, r138, r82, r180
	exp_f32 r203, r191
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	add_u32 r184, 0x8000, r196
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	add_u32 r188, 0x8000, r200
	mma_f32_16x16x16bf16 r176, r140, r24, r176
	add_u32 r185, 0x8000, r197
	mma_f32_16x16x16bf16 r180, r140, r88, r180
	add_u32 r189, 0x8000, r201
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	add_u32 r186, 0x8000, r198
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	add_u32 r190, 0x8000, r202
	mma_f32_16x16x16bf16 r176, r142, r26, r176
	add_u32 r187, 0x8000, r199
	mma_f32_16x16x16bf16 r180, r142, r90, r180
	add_u32 r191, 0x8000, r203
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	pk_fma_f32 r196, r196, s8, r198
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	pk_fma_f32 r200, r200, s8, r202
	mma_f32_16x16x16bf16 r176, r144, r32, r176
	perm_b32 r184, r184, r185, s10
	mma_f32_16x16x16bf16 r180, r144, r96, r180
	perm_b32 r188, r188, r189, s10
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	perm_b32 r185, r186, r187, s10
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	perm_b32 r189, r190, r191, s10
	mma_f32_16x16x16bf16 r176, r146, r34, r176
	add_f32 r208, r208, r196
	mma_f32_16x16x16bf16 r180, r146, r98, r180
	add_f32 r210, r210, r200
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	add_f32 r208, r208, r197
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	add_f32 r210, r210, r201
	mma_f32_16x16x16bf16 r176, r148, r40, r176
	snop 2
	mma_f32_16x16x16bf16 r180, r148, r104, r180
	snop 2
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	sts_b64 r243, 0x2000, r184
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	sts_b64 r243, 0x2400, r188
	mma_f32_16x16x16bf16 r176, r150, r42, r176
	mma_f32_16x16x16bf16 r180, r150, r106, r180
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r176, r152, r48, r176
	mma_f32_16x16x16bf16 r180, r152, r112, r180
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r176, r154, r50, r176
	mma_f32_16x16x16bf16 r180, r154, r114, r180
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r176, r156, r56, r176
	mma_f32_16x16x16bf16 r180, r156, r120, r180
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r176, r158, r58, r176
	mma_f32_16x16x16bf16 r180, r158, r122, r180
	snop 3
	sts_b128 r241, 0x2000, r160
	sts_b128 r241, 0x3000, r164
	bra Ldone1
Lpv1:
	lds_b64_trans_4x16 r128, r235, 0x0
	lds_b64_trans_4x16 r130, r236, 0x0
	lds_b64_trans_4x16 r132, r250, 0x0
	lds_b64_trans_4x16 r134, r251, 0x0
	lds_b64_trans_4x16 r136, r235, 0x80
	lds_b64_trans_4x16 r138, r236, 0x80
	lds_b64_trans_4x16 r140, r250, 0x80
	lds_b64_trans_4x16 r142, r251, 0x80
	lds_b64_trans_4x16 r144, r235, 0x1000
	lds_b64_trans_4x16 r146, r236, 0x1000
	lds_b64_trans_4x16 r148, r250, 0x1000
	lds_b64_trans_4x16 r150, r251, 0x1000
	lds_b64_trans_4x16 r152, r235, 0x1080
	lds_b64_trans_4x16 r154, r236, 0x1080
	lds_b64_trans_4x16 r156, r250, 0x1080
	lds_b64_trans_4x16 r158, r251, 0x1080
Ldone1:
	arrive 0
	barrier
LRsteady:
	xor_b32 r254, 64, r234
	xor_b32 r250, 64, r237
	xor_b32 r251, 64, r238
	add_u32 r245, 0x80, r245
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	ldg_b32 r248, s44, r245, 0x0
	smov_b32 md, s20
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s21
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s22
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s23
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv2
	lds_b128 r184, r242, 0x2000
	lds_b128 r188, r242, 0x3000
	lds_b128 r128, r234, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r234, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r234, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r234, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(8)
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	pk_fma_f32 r184, r176, s8, r184
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	pk_fma_f32 r188, r180, s8, r188
	mma_f32_16x16x16bf16 r168, r128, r0, r204
	pk_fma_f32 r186, r178, s8, r186
	mma_f32_16x16x16bf16 r172, r128, r64, r204
	pk_fma_f32 r190, r182, s8, r190
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	max_f32 r209, r209, r184
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	max_f32 r211, r211, r188
	mma_f32_16x16x16bf16 r168, r130, r2, r168
	max_f32 r209, r209, r185
	mma_f32_16x16x16bf16 r172, r130, r66, r172
	max_f32 r211, r211, r189
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	max_f32 r209, r209, r186
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	max_f32 r211, r211, r190
	mma_f32_16x16x16bf16 r168, r132, r8, r168
	max_f32 r209, r209, r187
	mma_f32_16x16x16bf16 r172, r132, r72, r172
	max_f32 r211, r211, r191
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	pk_fma_f32 r184, r184, s6, r212
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	pk_fma_f32 r188, r188, s6, r214
	mma_f32_16x16x16bf16 r168, r134, r10, r168
	pk_fma_f32 r186, r186, s6, r212
	mma_f32_16x16x16bf16 r172, r134, r74, r172
	pk_fma_f32 r190, r190, s6, r214
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	exp_f32 r196, r184
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	exp_f32 r200, r188
	mma_f32_16x16x16bf16 r168, r136, r16, r168
	exp_f32 r197, r185
	mma_f32_16x16x16bf16 r172, r136, r80, r172
	exp_f32 r201, r189
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	exp_f32 r198, r186
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	exp_f32 r202, r190
	mma_f32_16x16x16bf16 r168, r138, r18, r168
	exp_f32 r199, r187
	mma_f32_16x16x16bf16 r172, r138, r82, r172
	exp_f32 r203, r191
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	add_u32 r184, 0x8000, r196
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	add_u32 r188, 0x8000, r200
	mma_f32_16x16x16bf16 r168, r140, r24, r168
	add_u32 r185, 0x8000, r197
	mma_f32_16x16x16bf16 r172, r140, r88, r172
	add_u32 r189, 0x8000, r201
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	add_u32 r186, 0x8000, r198
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	add_u32 r190, 0x8000, r202
	mma_f32_16x16x16bf16 r168, r142, r26, r168
	add_u32 r187, 0x8000, r199
	mma_f32_16x16x16bf16 r172, r142, r90, r172
	add_u32 r191, 0x8000, r203
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	pk_fma_f32 r196, r196, s8, r198
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	pk_fma_f32 r200, r200, s8, r202
	mma_f32_16x16x16bf16 r168, r144, r32, r168
	perm_b32 r184, r184, r185, s10
	mma_f32_16x16x16bf16 r172, r144, r96, r172
	perm_b32 r188, r188, r189, s10
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	perm_b32 r185, r186, r187, s10
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	perm_b32 r189, r190, r191, s10
	mma_f32_16x16x16bf16 r168, r146, r34, r168
	add_f32 r208, r208, r196
	mma_f32_16x16x16bf16 r172, r146, r98, r172
	add_f32 r210, r210, r200
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	add_f32 r208, r208, r197
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	add_f32 r210, r210, r201
	mma_f32_16x16x16bf16 r168, r148, r40, r168
	snop 2
	mma_f32_16x16x16bf16 r172, r148, r104, r172
	snop 2
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	sts_b64 r243, 0x3000, r184
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	sts_b64 r243, 0x3400, r188
	mma_f32_16x16x16bf16 r168, r150, r42, r168
	mma_f32_16x16x16bf16 r172, r150, r106, r172
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r168, r152, r48, r168
	mma_f32_16x16x16bf16 r172, r152, r112, r172
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r168, r154, r50, r168
	mma_f32_16x16x16bf16 r172, r154, r114, r172
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r168, r156, r56, r168
	mma_f32_16x16x16bf16 r172, r156, r120, r172
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r168, r158, r58, r168
	mma_f32_16x16x16bf16 r172, r158, r122, r172
	snop 3
	sts_b128 r241, 0x0, r160
	sts_b128 r241, 0x1000, r164
	bra Ldone2
Lpv2:
	lds_b64 r196, r244, 0x2000
	lds_b64 r198, r244, 0x2200
	lds_b64 r200, r244, 0x2400
	lds_b64 r202, r244, 0x2600
	lds_b64 r204, r244, 0x2800
	lds_b64 r206, r244, 0x2a00
	lds_b64 r208, r244, 0x2c00
	lds_b64 r210, r244, 0x2e00
	lds_b64_trans_4x16 r160, r237, 0x0
	lds_b64_trans_4x16 r162, r238, 0x0
	lds_b64_trans_4x16 r164, r250, 0x0
	lds_b64_trans_4x16 r166, r251, 0x0
	arrive bsmcnt(11)
	mma_f32_16x16x16bf16 r0, r128, r196, r0
	mma_f32_16x16x16bf16 r4, r130, r196, r4
	lds_b64_trans_4x16 r168, r237, 0x80
	mma_f32_16x16x16bf16 r8, r132, r196, r8
	mma_f32_16x16x16bf16 r12, r134, r196, r12
	mma_f32_16x16x16bf16 r64, r136, r196, r64
	mma_f32_16x16x16bf16 r68, r138, r196, r68
	lds_b64_trans_4x16 r170, r238, 0x80
	mma_f32_16x16x16bf16 r72, r140, r196, r72
	mma_f32_16x16x16bf16 r76, r142, r196, r76
	arrive bsmcnt(12)
	mma_f32_16x16x16bf16 r16, r128, r198, r16
	mma_f32_16x16x16bf16 r20, r130, r198, r20
	lds_b64_trans_4x16 r172, r250, 0x80
	mma_f32_16x16x16bf16 r24, r132, r198, r24
	mma_f32_16x16x16bf16 r28, r134, r198, r28
	mma_f32_16x16x16bf16 r80, r136, r198, r80
	mma_f32_16x16x16bf16 r84, r138, r198, r84
	lds_b64_trans_4x16 r174, r251, 0x80
	mma_f32_16x16x16bf16 r88, r140, r198, r88
	mma_f32_16x16x16bf16 r92, r142, r198, r92
	arrive bsmcnt(13)
	mma_f32_16x16x16bf16 r32, r128, r200, r32
	mma_f32_16x16x16bf16 r36, r130, r200, r36
	lds_b64_trans_4x16 r176, r237, 0x1000
	mma_f32_16x16x16bf16 r40, r132, r200, r40
	mma_f32_16x16x16bf16 r44, r134, r200, r44
	mma_f32_16x16x16bf16 r96, r136, r200, r96
	mma_f32_16x16x16bf16 r100, r138, r200, r100
	lds_b64_trans_4x16 r178, r238, 0x1000
	mma_f32_16x16x16bf16 r104, r140, r200, r104
	mma_f32_16x16x16bf16 r108, r142, r200, r108
	arrive bsmcnt(14)
	mma_f32_16x16x16bf16 r48, r128, r202, r48
	mma_f32_16x16x16bf16 r52, r130, r202, r52
	lds_b64_trans_4x16 r180, r250, 0x1000
	mma_f32_16x16x16bf16 r56, r132, r202, r56
	mma_f32_16x16x16bf16 r60, r134, r202, r60
	mma_f32_16x16x16bf16 r112, r136, r202, r112
	mma_f32_16x16x16bf16 r116, r138, r202, r116
	lds_b64_trans_4x16 r182, r251, 0x1000
	mma_f32_16x16x16bf16 r120, r140, r202, r120
	mma_f32_16x16x16bf16 r124, r142, r202, r124
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r0, r144, r204, r0
	mma_f32_16x16x16bf16 r4, r146, r204, r4
	lds_b64_trans_4x16 r184, r237, 0x1080
	mma_f32_16x16x16bf16 r8, r148, r204, r8
	mma_f32_16x16x16bf16 r12, r150, r204, r12
	mma_f32_16x16x16bf16 r64, r152, r204, r64
	mma_f32_16x16x16bf16 r68, r154, r204, r68
	lds_b64_trans_4x16 r186, r238, 0x1080
	mma_f32_16x16x16bf16 r72, r156, r204, r72
	mma_f32_16x16x16bf16 r76, r158, r204, r76
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r16, r144, r206, r16
	mma_f32_16x16x16bf16 r20, r146, r206, r20
	lds_b64_trans_4x16 r188, r250, 0x1080
	mma_f32_16x16x16bf16 r24, r148, r206, r24
	mma_f32_16x16x16bf16 r28, r150, r206, r28
	mma_f32_16x16x16bf16 r80, r152, r206, r80
	mma_f32_16x16x16bf16 r84, r154, r206, r84
	lds_b64_trans_4x16 r190, r251, 0x1080
	mma_f32_16x16x16bf16 r88, r156, r206, r88
	mma_f32_16x16x16bf16 r92, r158, r206, r92
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r32, r144, r208, r32
	mma_f32_16x16x16bf16 r36, r146, r208, r36
	mma_f32_16x16x16bf16 r40, r148, r208, r40
	mma_f32_16x16x16bf16 r44, r150, r208, r44
	mma_f32_16x16x16bf16 r96, r152, r208, r96
	mma_f32_16x16x16bf16 r100, r154, r208, r100
	mma_f32_16x16x16bf16 r104, r156, r208, r104
	mma_f32_16x16x16bf16 r108, r158, r208, r108
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r48, r144, r210, r48
	mma_f32_16x16x16bf16 r52, r146, r210, r52
	mma_f32_16x16x16bf16 r56, r148, r210, r56
	mma_f32_16x16x16bf16 r60, r150, r210, r60
	mma_f32_16x16x16bf16 r112, r152, r210, r112
	mma_f32_16x16x16bf16 r116, r154, r210, r116
	mma_f32_16x16x16bf16 r120, r156, r210, r120
	mma_f32_16x16x16bf16 r124, r158, r210, r124
Ldone2:
	arrive 0
	barrier
	xor_b32 r254, 64, r232
	xor_b32 r250, 64, r239
	xor_b32 r251, 64, r240
	add_u32 r245, 0x80, r245
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	ldg_b32 r248, s44, r245, 0x0
	smov_b32 md, s24
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s25
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s26
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s27
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv3
	lds_b128 r184, r242, 0x0
	lds_b128 r188, r242, 0x1000
	lds_b128 r128, r232, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r232, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r232, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r232, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(8)
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	pk_fma_f32 r184, r168, s8, r184
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	pk_fma_f32 r188, r172, s8, r188
	mma_f32_16x16x16bf16 r176, r128, r0, r204
	pk_fma_f32 r186, r170, s8, r186
	mma_f32_16x16x16bf16 r180, r128, r64, r204
	pk_fma_f32 r190, r174, s8, r190
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	max_f32 r209, r209, r184
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	max_f32 r211, r211, r188
	mma_f32_16x16x16bf16 r176, r130, r2, r176
	max_f32 r209, r209, r185
	mma_f32_16x16x16bf16 r180, r130, r66, r180
	max_f32 r211, r211, r189
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	max_f32 r209, r209, r186
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	max_f32 r211, r211, r190
	mma_f32_16x16x16bf16 r176, r132, r8, r176
	max_f32 r209, r209, r187
	mma_f32_16x16x16bf16 r180, r132, r72, r180
	max_f32 r211, r211, r191
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	pk_fma_f32 r184, r184, s6, r212
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	pk_fma_f32 r188, r188, s6, r214
	mma_f32_16x16x16bf16 r176, r134, r10, r176
	pk_fma_f32 r186, r186, s6, r212
	mma_f32_16x16x16bf16 r180, r134, r74, r180
	pk_fma_f32 r190, r190, s6, r214
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	exp_f32 r196, r184
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	exp_f32 r200, r188
	mma_f32_16x16x16bf16 r176, r136, r16, r176
	exp_f32 r197, r185
	mma_f32_16x16x16bf16 r180, r136, r80, r180
	exp_f32 r201, r189
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	exp_f32 r198, r186
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	exp_f32 r202, r190
	mma_f32_16x16x16bf16 r176, r138, r18, r176
	exp_f32 r199, r187
	mma_f32_16x16x16bf16 r180, r138, r82, r180
	exp_f32 r203, r191
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	add_u32 r184, 0x8000, r196
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	add_u32 r188, 0x8000, r200
	mma_f32_16x16x16bf16 r176, r140, r24, r176
	add_u32 r185, 0x8000, r197
	mma_f32_16x16x16bf16 r180, r140, r88, r180
	add_u32 r189, 0x8000, r201
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	add_u32 r186, 0x8000, r198
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	add_u32 r190, 0x8000, r202
	mma_f32_16x16x16bf16 r176, r142, r26, r176
	add_u32 r187, 0x8000, r199
	mma_f32_16x16x16bf16 r180, r142, r90, r180
	add_u32 r191, 0x8000, r203
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	pk_fma_f32 r196, r196, s8, r198
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	pk_fma_f32 r200, r200, s8, r202
	mma_f32_16x16x16bf16 r176, r144, r32, r176
	perm_b32 r184, r184, r185, s10
	mma_f32_16x16x16bf16 r180, r144, r96, r180
	perm_b32 r188, r188, r189, s10
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	perm_b32 r185, r186, r187, s10
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	perm_b32 r189, r190, r191, s10
	mma_f32_16x16x16bf16 r176, r146, r34, r176
	add_f32 r208, r208, r196
	mma_f32_16x16x16bf16 r180, r146, r98, r180
	add_f32 r210, r210, r200
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	add_f32 r208, r208, r197
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	add_f32 r210, r210, r201
	mma_f32_16x16x16bf16 r176, r148, r40, r176
	snop 2
	mma_f32_16x16x16bf16 r180, r148, r104, r180
	snop 2
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	sts_b64 r243, 0x2000, r184
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	sts_b64 r243, 0x2400, r188
	mma_f32_16x16x16bf16 r176, r150, r42, r176
	mma_f32_16x16x16bf16 r180, r150, r106, r180
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r176, r152, r48, r176
	mma_f32_16x16x16bf16 r180, r152, r112, r180
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r176, r154, r50, r176
	mma_f32_16x16x16bf16 r180, r154, r114, r180
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r176, r156, r56, r176
	mma_f32_16x16x16bf16 r180, r156, r120, r180
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r176, r158, r58, r176
	mma_f32_16x16x16bf16 r180, r158, r122, r180
	snop 3
	sts_b128 r241, 0x2000, r160
	sts_b128 r241, 0x3000, r164
	bra Ldone3
Lpv3:
	lds_b64 r196, r244, 0x3000
	lds_b64 r198, r244, 0x3200
	lds_b64 r200, r244, 0x3400
	lds_b64 r202, r244, 0x3600
	lds_b64 r204, r244, 0x3800
	lds_b64 r206, r244, 0x3a00
	lds_b64 r208, r244, 0x3c00
	lds_b64 r210, r244, 0x3e00
	lds_b64_trans_4x16 r128, r239, 0x0
	lds_b64_trans_4x16 r130, r240, 0x0
	lds_b64_trans_4x16 r132, r250, 0x0
	lds_b64_trans_4x16 r134, r251, 0x0
	arrive bsmcnt(11)
	mma_f32_16x16x16bf16 r0, r160, r196, r0
	mma_f32_16x16x16bf16 r4, r162, r196, r4
	lds_b64_trans_4x16 r136, r239, 0x80
	mma_f32_16x16x16bf16 r8, r164, r196, r8
	mma_f32_16x16x16bf16 r12, r166, r196, r12
	mma_f32_16x16x16bf16 r64, r168, r196, r64
	mma_f32_16x16x16bf16 r68, r170, r196, r68
	lds_b64_trans_4x16 r138, r240, 0x80
	mma_f32_16x16x16bf16 r72, r172, r196, r72
	mma_f32_16x16x16bf16 r76, r174, r196, r76
	arrive bsmcnt(12)
	mma_f32_16x16x16bf16 r16, r160, r198, r16
	mma_f32_16x16x16bf16 r20, r162, r198, r20
	lds_b64_trans_4x16 r140, r250, 0x80
	mma_f32_16x16x16bf16 r24, r164, r198, r24
	mma_f32_16x16x16bf16 r28, r166, r198, r28
	mma_f32_16x16x16bf16 r80, r168, r198, r80
	mma_f32_16x16x16bf16 r84, r170, r198, r84
	lds_b64_trans_4x16 r142, r251, 0x80
	mma_f32_16x16x16bf16 r88, r172, r198, r88
	mma_f32_16x16x16bf16 r92, r174, r198, r92
	arrive bsmcnt(13)
	mma_f32_16x16x16bf16 r32, r160, r200, r32
	mma_f32_16x16x16bf16 r36, r162, r200, r36
	lds_b64_trans_4x16 r144, r239, 0x1000
	mma_f32_16x16x16bf16 r40, r164, r200, r40
	mma_f32_16x16x16bf16 r44, r166, r200, r44
	mma_f32_16x16x16bf16 r96, r168, r200, r96
	mma_f32_16x16x16bf16 r100, r170, r200, r100
	lds_b64_trans_4x16 r146, r240, 0x1000
	mma_f32_16x16x16bf16 r104, r172, r200, r104
	mma_f32_16x16x16bf16 r108, r174, r200, r108
	arrive bsmcnt(14)
	mma_f32_16x16x16bf16 r48, r160, r202, r48
	mma_f32_16x16x16bf16 r52, r162, r202, r52
	lds_b64_trans_4x16 r148, r250, 0x1000
	mma_f32_16x16x16bf16 r56, r164, r202, r56
	mma_f32_16x16x16bf16 r60, r166, r202, r60
	mma_f32_16x16x16bf16 r112, r168, r202, r112
	mma_f32_16x16x16bf16 r116, r170, r202, r116
	lds_b64_trans_4x16 r150, r251, 0x1000
	mma_f32_16x16x16bf16 r120, r172, r202, r120
	mma_f32_16x16x16bf16 r124, r174, r202, r124
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r0, r176, r204, r0
	mma_f32_16x16x16bf16 r4, r178, r204, r4
	lds_b64_trans_4x16 r152, r239, 0x1080
	mma_f32_16x16x16bf16 r8, r180, r204, r8
	mma_f32_16x16x16bf16 r12, r182, r204, r12
	mma_f32_16x16x16bf16 r64, r184, r204, r64
	mma_f32_16x16x16bf16 r68, r186, r204, r68
	lds_b64_trans_4x16 r154, r240, 0x1080
	mma_f32_16x16x16bf16 r72, r188, r204, r72
	mma_f32_16x16x16bf16 r76, r190, r204, r76
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r16, r176, r206, r16
	mma_f32_16x16x16bf16 r20, r178, r206, r20
	lds_b64_trans_4x16 r156, r250, 0x1080
	mma_f32_16x16x16bf16 r24, r180, r206, r24
	mma_f32_16x16x16bf16 r28, r182, r206, r28
	mma_f32_16x16x16bf16 r80, r184, r206, r80
	mma_f32_16x16x16bf16 r84, r186, r206, r84
	lds_b64_trans_4x16 r158, r251, 0x1080
	mma_f32_16x16x16bf16 r88, r188, r206, r88
	mma_f32_16x16x16bf16 r92, r190, r206, r92
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r32, r176, r208, r32
	mma_f32_16x16x16bf16 r36, r178, r208, r36
	mma_f32_16x16x16bf16 r40, r180, r208, r40
	mma_f32_16x16x16bf16 r44, r182, r208, r44
	mma_f32_16x16x16bf16 r96, r184, r208, r96
	mma_f32_16x16x16bf16 r100, r186, r208, r100
	mma_f32_16x16x16bf16 r104, r188, r208, r104
	mma_f32_16x16x16bf16 r108, r190, r208, r108
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r48, r176, r210, r48
	mma_f32_16x16x16bf16 r52, r178, r210, r52
	mma_f32_16x16x16bf16 r56, r180, r210, r56
	mma_f32_16x16x16bf16 r60, r182, r210, r60
	mma_f32_16x16x16bf16 r112, r184, r210, r112
	mma_f32_16x16x16bf16 r116, r186, r210, r116
	mma_f32_16x16x16bf16 r120, r188, r210, r120
	mma_f32_16x16x16bf16 r124, r190, r210, r124
Ldone3:
	arrive 0
	barrier
	xor_b32 r254, 64, r233
	xor_b32 r250, 64, r235
	xor_b32 r251, 64, r236
	add_u32 r245, 0x80, r245
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	ldg_b32 r248, s44, r245, 0x0
	smov_b32 md, s28
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s29
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s30
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s31
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv4
	lds_b128 r184, r242, 0x2000
	lds_b128 r188, r242, 0x3000
	lds_b128 r128, r233, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r233, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r233, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r233, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(8)
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	pk_fma_f32 r184, r176, s8, r184
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	pk_fma_f32 r188, r180, s8, r188
	mma_f32_16x16x16bf16 r168, r128, r0, r204
	pk_fma_f32 r186, r178, s8, r186
	mma_f32_16x16x16bf16 r172, r128, r64, r204
	pk_fma_f32 r190, r182, s8, r190
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	max_f32 r209, r209, r184
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	max_f32 r211, r211, r188
	mma_f32_16x16x16bf16 r168, r130, r2, r168
	max_f32 r209, r209, r185
	mma_f32_16x16x16bf16 r172, r130, r66, r172
	max_f32 r211, r211, r189
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	max_f32 r209, r209, r186
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	max_f32 r211, r211, r190
	mma_f32_16x16x16bf16 r168, r132, r8, r168
	max_f32 r209, r209, r187
	mma_f32_16x16x16bf16 r172, r132, r72, r172
	max_f32 r211, r211, r191
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	pk_fma_f32 r184, r184, s6, r212
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	pk_fma_f32 r188, r188, s6, r214
	mma_f32_16x16x16bf16 r168, r134, r10, r168
	pk_fma_f32 r186, r186, s6, r212
	mma_f32_16x16x16bf16 r172, r134, r74, r172
	pk_fma_f32 r190, r190, s6, r214
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	exp_f32 r196, r184
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	exp_f32 r200, r188
	mma_f32_16x16x16bf16 r168, r136, r16, r168
	exp_f32 r197, r185
	mma_f32_16x16x16bf16 r172, r136, r80, r172
	exp_f32 r201, r189
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	exp_f32 r198, r186
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	exp_f32 r202, r190
	mma_f32_16x16x16bf16 r168, r138, r18, r168
	exp_f32 r199, r187
	mma_f32_16x16x16bf16 r172, r138, r82, r172
	exp_f32 r203, r191
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	add_u32 r184, 0x8000, r196
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	add_u32 r188, 0x8000, r200
	mma_f32_16x16x16bf16 r168, r140, r24, r168
	add_u32 r185, 0x8000, r197
	mma_f32_16x16x16bf16 r172, r140, r88, r172
	add_u32 r189, 0x8000, r201
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	add_u32 r186, 0x8000, r198
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	add_u32 r190, 0x8000, r202
	mma_f32_16x16x16bf16 r168, r142, r26, r168
	add_u32 r187, 0x8000, r199
	mma_f32_16x16x16bf16 r172, r142, r90, r172
	add_u32 r191, 0x8000, r203
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	pk_fma_f32 r196, r196, s8, r198
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	pk_fma_f32 r200, r200, s8, r202
	mma_f32_16x16x16bf16 r168, r144, r32, r168
	perm_b32 r184, r184, r185, s10
	mma_f32_16x16x16bf16 r172, r144, r96, r172
	perm_b32 r188, r188, r189, s10
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	perm_b32 r185, r186, r187, s10
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	perm_b32 r189, r190, r191, s10
	mma_f32_16x16x16bf16 r168, r146, r34, r168
	add_f32 r208, r208, r196
	mma_f32_16x16x16bf16 r172, r146, r98, r172
	add_f32 r210, r210, r200
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	add_f32 r208, r208, r197
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	add_f32 r210, r210, r201
	mma_f32_16x16x16bf16 r168, r148, r40, r168
	snop 2
	mma_f32_16x16x16bf16 r172, r148, r104, r172
	snop 2
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	sts_b64 r243, 0x3000, r184
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	sts_b64 r243, 0x3400, r188
	mma_f32_16x16x16bf16 r168, r150, r42, r168
	mma_f32_16x16x16bf16 r172, r150, r106, r172
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r168, r152, r48, r168
	mma_f32_16x16x16bf16 r172, r152, r112, r172
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r168, r154, r50, r168
	mma_f32_16x16x16bf16 r172, r154, r114, r172
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r168, r156, r56, r168
	mma_f32_16x16x16bf16 r172, r156, r120, r172
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r168, r158, r58, r168
	mma_f32_16x16x16bf16 r172, r158, r122, r172
	snop 3
	sts_b128 r241, 0x0, r160
	sts_b128 r241, 0x1000, r164
	bra Ldone4
Lpv4:
	lds_b64 r196, r244, 0x2000
	lds_b64 r198, r244, 0x2200
	lds_b64 r200, r244, 0x2400
	lds_b64 r202, r244, 0x2600
	lds_b64 r204, r244, 0x2800
	lds_b64 r206, r244, 0x2a00
	lds_b64 r208, r244, 0x2c00
	lds_b64 r210, r244, 0x2e00
	lds_b64_trans_4x16 r160, r235, 0x0
	lds_b64_trans_4x16 r162, r236, 0x0
	lds_b64_trans_4x16 r164, r250, 0x0
	lds_b64_trans_4x16 r166, r251, 0x0
	arrive bsmcnt(11)
	mma_f32_16x16x16bf16 r0, r128, r196, r0
	mma_f32_16x16x16bf16 r4, r130, r196, r4
	lds_b64_trans_4x16 r168, r235, 0x80
	mma_f32_16x16x16bf16 r8, r132, r196, r8
	mma_f32_16x16x16bf16 r12, r134, r196, r12
	mma_f32_16x16x16bf16 r64, r136, r196, r64
	mma_f32_16x16x16bf16 r68, r138, r196, r68
	lds_b64_trans_4x16 r170, r236, 0x80
	mma_f32_16x16x16bf16 r72, r140, r196, r72
	mma_f32_16x16x16bf16 r76, r142, r196, r76
	arrive bsmcnt(12)
	mma_f32_16x16x16bf16 r16, r128, r198, r16
	mma_f32_16x16x16bf16 r20, r130, r198, r20
	lds_b64_trans_4x16 r172, r250, 0x80
	mma_f32_16x16x16bf16 r24, r132, r198, r24
	mma_f32_16x16x16bf16 r28, r134, r198, r28
	mma_f32_16x16x16bf16 r80, r136, r198, r80
	mma_f32_16x16x16bf16 r84, r138, r198, r84
	lds_b64_trans_4x16 r174, r251, 0x80
	mma_f32_16x16x16bf16 r88, r140, r198, r88
	mma_f32_16x16x16bf16 r92, r142, r198, r92
	arrive bsmcnt(13)
	mma_f32_16x16x16bf16 r32, r128, r200, r32
	mma_f32_16x16x16bf16 r36, r130, r200, r36
	lds_b64_trans_4x16 r176, r235, 0x1000
	mma_f32_16x16x16bf16 r40, r132, r200, r40
	mma_f32_16x16x16bf16 r44, r134, r200, r44
	mma_f32_16x16x16bf16 r96, r136, r200, r96
	mma_f32_16x16x16bf16 r100, r138, r200, r100
	lds_b64_trans_4x16 r178, r236, 0x1000
	mma_f32_16x16x16bf16 r104, r140, r200, r104
	mma_f32_16x16x16bf16 r108, r142, r200, r108
	arrive bsmcnt(14)
	mma_f32_16x16x16bf16 r48, r128, r202, r48
	mma_f32_16x16x16bf16 r52, r130, r202, r52
	lds_b64_trans_4x16 r180, r250, 0x1000
	mma_f32_16x16x16bf16 r56, r132, r202, r56
	mma_f32_16x16x16bf16 r60, r134, r202, r60
	mma_f32_16x16x16bf16 r112, r136, r202, r112
	mma_f32_16x16x16bf16 r116, r138, r202, r116
	lds_b64_trans_4x16 r182, r251, 0x1000
	mma_f32_16x16x16bf16 r120, r140, r202, r120
	mma_f32_16x16x16bf16 r124, r142, r202, r124
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r0, r144, r204, r0
	mma_f32_16x16x16bf16 r4, r146, r204, r4
	lds_b64_trans_4x16 r184, r235, 0x1080
	mma_f32_16x16x16bf16 r8, r148, r204, r8
	mma_f32_16x16x16bf16 r12, r150, r204, r12
	mma_f32_16x16x16bf16 r64, r152, r204, r64
	mma_f32_16x16x16bf16 r68, r154, r204, r68
	lds_b64_trans_4x16 r186, r236, 0x1080
	mma_f32_16x16x16bf16 r72, r156, r204, r72
	mma_f32_16x16x16bf16 r76, r158, r204, r76
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r16, r144, r206, r16
	mma_f32_16x16x16bf16 r20, r146, r206, r20
	lds_b64_trans_4x16 r188, r250, 0x1080
	mma_f32_16x16x16bf16 r24, r148, r206, r24
	mma_f32_16x16x16bf16 r28, r150, r206, r28
	mma_f32_16x16x16bf16 r80, r152, r206, r80
	mma_f32_16x16x16bf16 r84, r154, r206, r84
	lds_b64_trans_4x16 r190, r251, 0x1080
	mma_f32_16x16x16bf16 r88, r156, r206, r88
	mma_f32_16x16x16bf16 r92, r158, r206, r92
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r32, r144, r208, r32
	mma_f32_16x16x16bf16 r36, r146, r208, r36
	mma_f32_16x16x16bf16 r40, r148, r208, r40
	mma_f32_16x16x16bf16 r44, r150, r208, r44
	mma_f32_16x16x16bf16 r96, r152, r208, r96
	mma_f32_16x16x16bf16 r100, r154, r208, r100
	mma_f32_16x16x16bf16 r104, r156, r208, r104
	mma_f32_16x16x16bf16 r108, r158, r208, r108
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r48, r144, r210, r48
	mma_f32_16x16x16bf16 r52, r146, r210, r52
	mma_f32_16x16x16bf16 r56, r148, r210, r56
	mma_f32_16x16x16bf16 r60, r150, r210, r60
	mma_f32_16x16x16bf16 r112, r152, r210, r112
	mma_f32_16x16x16bf16 r116, r154, r210, r116
	mma_f32_16x16x16bf16 r120, r156, r210, r120
	mma_f32_16x16x16bf16 r124, r158, r210, r124
Ldone4:
	arrive 0
	barrier
	xor_b32 r254, 64, r234
	xor_b32 r250, 64, r237
	xor_b32 r251, 64, r238
	add_u32 r245, 0x80, r245
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	ldg_b32 r248, s44, r245, 0x0
	smov_b32 md, s20
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s21
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s22
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s23
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv5
	lds_b128 r184, r242, 0x0
	lds_b128 r188, r242, 0x1000
	lds_b128 r128, r234, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r234, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r234, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r234, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(8)
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	pk_fma_f32 r184, r168, s8, r184
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	pk_fma_f32 r188, r172, s8, r188
	mma_f32_16x16x16bf16 r176, r128, r0, r204
	pk_fma_f32 r186, r170, s8, r186
	mma_f32_16x16x16bf16 r180, r128, r64, r204
	pk_fma_f32 r190, r174, s8, r190
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	max_f32 r209, r209, r184
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	max_f32 r211, r211, r188
	mma_f32_16x16x16bf16 r176, r130, r2, r176
	max_f32 r209, r209, r185
	mma_f32_16x16x16bf16 r180, r130, r66, r180
	max_f32 r211, r211, r189
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	max_f32 r209, r209, r186
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	max_f32 r211, r211, r190
	mma_f32_16x16x16bf16 r176, r132, r8, r176
	max_f32 r209, r209, r187
	mma_f32_16x16x16bf16 r180, r132, r72, r180
	max_f32 r211, r211, r191
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	pk_fma_f32 r184, r184, s6, r212
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	pk_fma_f32 r188, r188, s6, r214
	mma_f32_16x16x16bf16 r176, r134, r10, r176
	pk_fma_f32 r186, r186, s6, r212
	mma_f32_16x16x16bf16 r180, r134, r74, r180
	pk_fma_f32 r190, r190, s6, r214
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	exp_f32 r196, r184
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	exp_f32 r200, r188
	mma_f32_16x16x16bf16 r176, r136, r16, r176
	exp_f32 r197, r185
	mma_f32_16x16x16bf16 r180, r136, r80, r180
	exp_f32 r201, r189
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	exp_f32 r198, r186
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	exp_f32 r202, r190
	mma_f32_16x16x16bf16 r176, r138, r18, r176
	exp_f32 r199, r187
	mma_f32_16x16x16bf16 r180, r138, r82, r180
	exp_f32 r203, r191
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	add_u32 r184, 0x8000, r196
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	add_u32 r188, 0x8000, r200
	mma_f32_16x16x16bf16 r176, r140, r24, r176
	add_u32 r185, 0x8000, r197
	mma_f32_16x16x16bf16 r180, r140, r88, r180
	add_u32 r189, 0x8000, r201
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	add_u32 r186, 0x8000, r198
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	add_u32 r190, 0x8000, r202
	mma_f32_16x16x16bf16 r176, r142, r26, r176
	add_u32 r187, 0x8000, r199
	mma_f32_16x16x16bf16 r180, r142, r90, r180
	add_u32 r191, 0x8000, r203
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	pk_fma_f32 r196, r196, s8, r198
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	pk_fma_f32 r200, r200, s8, r202
	mma_f32_16x16x16bf16 r176, r144, r32, r176
	perm_b32 r184, r184, r185, s10
	mma_f32_16x16x16bf16 r180, r144, r96, r180
	perm_b32 r188, r188, r189, s10
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	perm_b32 r185, r186, r187, s10
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	perm_b32 r189, r190, r191, s10
	mma_f32_16x16x16bf16 r176, r146, r34, r176
	add_f32 r208, r208, r196
	mma_f32_16x16x16bf16 r180, r146, r98, r180
	add_f32 r210, r210, r200
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	add_f32 r208, r208, r197
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	add_f32 r210, r210, r201
	mma_f32_16x16x16bf16 r176, r148, r40, r176
	snop 2
	mma_f32_16x16x16bf16 r180, r148, r104, r180
	snop 2
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	sts_b64 r243, 0x2000, r184
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	sts_b64 r243, 0x2400, r188
	mma_f32_16x16x16bf16 r176, r150, r42, r176
	mma_f32_16x16x16bf16 r180, r150, r106, r180
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r176, r152, r48, r176
	mma_f32_16x16x16bf16 r180, r152, r112, r180
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r176, r154, r50, r176
	mma_f32_16x16x16bf16 r180, r154, r114, r180
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r176, r156, r56, r176
	mma_f32_16x16x16bf16 r180, r156, r120, r180
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r176, r158, r58, r176
	mma_f32_16x16x16bf16 r180, r158, r122, r180
	snop 3
	sts_b128 r241, 0x2000, r160
	sts_b128 r241, 0x3000, r164
	bra Ldone5
Lpv5:
	lds_b64 r196, r244, 0x3000
	lds_b64 r198, r244, 0x3200
	lds_b64 r200, r244, 0x3400
	lds_b64 r202, r244, 0x3600
	lds_b64 r204, r244, 0x3800
	lds_b64 r206, r244, 0x3a00
	lds_b64 r208, r244, 0x3c00
	lds_b64 r210, r244, 0x3e00
	lds_b64_trans_4x16 r128, r237, 0x0
	lds_b64_trans_4x16 r130, r238, 0x0
	lds_b64_trans_4x16 r132, r250, 0x0
	lds_b64_trans_4x16 r134, r251, 0x0
	arrive bsmcnt(11)
	mma_f32_16x16x16bf16 r0, r160, r196, r0
	mma_f32_16x16x16bf16 r4, r162, r196, r4
	lds_b64_trans_4x16 r136, r237, 0x80
	mma_f32_16x16x16bf16 r8, r164, r196, r8
	mma_f32_16x16x16bf16 r12, r166, r196, r12
	mma_f32_16x16x16bf16 r64, r168, r196, r64
	mma_f32_16x16x16bf16 r68, r170, r196, r68
	lds_b64_trans_4x16 r138, r238, 0x80
	mma_f32_16x16x16bf16 r72, r172, r196, r72
	mma_f32_16x16x16bf16 r76, r174, r196, r76
	arrive bsmcnt(12)
	mma_f32_16x16x16bf16 r16, r160, r198, r16
	mma_f32_16x16x16bf16 r20, r162, r198, r20
	lds_b64_trans_4x16 r140, r250, 0x80
	mma_f32_16x16x16bf16 r24, r164, r198, r24
	mma_f32_16x16x16bf16 r28, r166, r198, r28
	mma_f32_16x16x16bf16 r80, r168, r198, r80
	mma_f32_16x16x16bf16 r84, r170, r198, r84
	lds_b64_trans_4x16 r142, r251, 0x80
	mma_f32_16x16x16bf16 r88, r172, r198, r88
	mma_f32_16x16x16bf16 r92, r174, r198, r92
	arrive bsmcnt(13)
	mma_f32_16x16x16bf16 r32, r160, r200, r32
	mma_f32_16x16x16bf16 r36, r162, r200, r36
	lds_b64_trans_4x16 r144, r237, 0x1000
	mma_f32_16x16x16bf16 r40, r164, r200, r40
	mma_f32_16x16x16bf16 r44, r166, r200, r44
	mma_f32_16x16x16bf16 r96, r168, r200, r96
	mma_f32_16x16x16bf16 r100, r170, r200, r100
	lds_b64_trans_4x16 r146, r238, 0x1000
	mma_f32_16x16x16bf16 r104, r172, r200, r104
	mma_f32_16x16x16bf16 r108, r174, r200, r108
	arrive bsmcnt(14)
	mma_f32_16x16x16bf16 r48, r160, r202, r48
	mma_f32_16x16x16bf16 r52, r162, r202, r52
	lds_b64_trans_4x16 r148, r250, 0x1000
	mma_f32_16x16x16bf16 r56, r164, r202, r56
	mma_f32_16x16x16bf16 r60, r166, r202, r60
	mma_f32_16x16x16bf16 r112, r168, r202, r112
	mma_f32_16x16x16bf16 r116, r170, r202, r116
	lds_b64_trans_4x16 r150, r251, 0x1000
	mma_f32_16x16x16bf16 r120, r172, r202, r120
	mma_f32_16x16x16bf16 r124, r174, r202, r124
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r0, r176, r204, r0
	mma_f32_16x16x16bf16 r4, r178, r204, r4
	lds_b64_trans_4x16 r152, r237, 0x1080
	mma_f32_16x16x16bf16 r8, r180, r204, r8
	mma_f32_16x16x16bf16 r12, r182, r204, r12
	mma_f32_16x16x16bf16 r64, r184, r204, r64
	mma_f32_16x16x16bf16 r68, r186, r204, r68
	lds_b64_trans_4x16 r154, r238, 0x1080
	mma_f32_16x16x16bf16 r72, r188, r204, r72
	mma_f32_16x16x16bf16 r76, r190, r204, r76
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r16, r176, r206, r16
	mma_f32_16x16x16bf16 r20, r178, r206, r20
	lds_b64_trans_4x16 r156, r250, 0x1080
	mma_f32_16x16x16bf16 r24, r180, r206, r24
	mma_f32_16x16x16bf16 r28, r182, r206, r28
	mma_f32_16x16x16bf16 r80, r184, r206, r80
	mma_f32_16x16x16bf16 r84, r186, r206, r84
	lds_b64_trans_4x16 r158, r251, 0x1080
	mma_f32_16x16x16bf16 r88, r188, r206, r88
	mma_f32_16x16x16bf16 r92, r190, r206, r92
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r32, r176, r208, r32
	mma_f32_16x16x16bf16 r36, r178, r208, r36
	mma_f32_16x16x16bf16 r40, r180, r208, r40
	mma_f32_16x16x16bf16 r44, r182, r208, r44
	mma_f32_16x16x16bf16 r96, r184, r208, r96
	mma_f32_16x16x16bf16 r100, r186, r208, r100
	mma_f32_16x16x16bf16 r104, r188, r208, r104
	mma_f32_16x16x16bf16 r108, r190, r208, r108
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r48, r176, r210, r48
	mma_f32_16x16x16bf16 r52, r178, r210, r52
	mma_f32_16x16x16bf16 r56, r180, r210, r56
	mma_f32_16x16x16bf16 r60, r182, r210, r60
	mma_f32_16x16x16bf16 r112, r184, r210, r112
	mma_f32_16x16x16bf16 r116, r186, r210, r116
	mma_f32_16x16x16bf16 r120, r188, r210, r120
	mma_f32_16x16x16bf16 r124, r190, r210, r124
Ldone5:
	arrive 0
	barrier
	sadd_co_i32 s18, -1, s18
	scmp_eq_u32 0, s18
	snop 5
	bra_smsks LRout
	xor_b32 r254, 64, r232
	xor_b32 r250, 64, r239
	xor_b32 r251, 64, r240
	add_u32 r245, 0x80, r245
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	ldg_b32 r248, s44, r245, 0x0
	smov_b32 md, s24
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s25
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s26
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s27
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv6
	lds_b128 r184, r242, 0x2000
	lds_b128 r188, r242, 0x3000
	lds_b128 r128, r232, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r232, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r232, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r232, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(8)
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	pk_fma_f32 r184, r176, s8, r184
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	pk_fma_f32 r188, r180, s8, r188
	mma_f32_16x16x16bf16 r168, r128, r0, r204
	pk_fma_f32 r186, r178, s8, r186
	mma_f32_16x16x16bf16 r172, r128, r64, r204
	pk_fma_f32 r190, r182, s8, r190
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	max_f32 r209, r209, r184
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	max_f32 r211, r211, r188
	mma_f32_16x16x16bf16 r168, r130, r2, r168
	max_f32 r209, r209, r185
	mma_f32_16x16x16bf16 r172, r130, r66, r172
	max_f32 r211, r211, r189
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	max_f32 r209, r209, r186
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	max_f32 r211, r211, r190
	mma_f32_16x16x16bf16 r168, r132, r8, r168
	max_f32 r209, r209, r187
	mma_f32_16x16x16bf16 r172, r132, r72, r172
	max_f32 r211, r211, r191
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	pk_fma_f32 r184, r184, s6, r212
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	pk_fma_f32 r188, r188, s6, r214
	mma_f32_16x16x16bf16 r168, r134, r10, r168
	pk_fma_f32 r186, r186, s6, r212
	mma_f32_16x16x16bf16 r172, r134, r74, r172
	pk_fma_f32 r190, r190, s6, r214
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	exp_f32 r196, r184
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	exp_f32 r200, r188
	mma_f32_16x16x16bf16 r168, r136, r16, r168
	exp_f32 r197, r185
	mma_f32_16x16x16bf16 r172, r136, r80, r172
	exp_f32 r201, r189
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	exp_f32 r198, r186
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	exp_f32 r202, r190
	mma_f32_16x16x16bf16 r168, r138, r18, r168
	exp_f32 r199, r187
	mma_f32_16x16x16bf16 r172, r138, r82, r172
	exp_f32 r203, r191
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	add_u32 r184, 0x8000, r196
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	add_u32 r188, 0x8000, r200
	mma_f32_16x16x16bf16 r168, r140, r24, r168
	add_u32 r185, 0x8000, r197
	mma_f32_16x16x16bf16 r172, r140, r88, r172
	add_u32 r189, 0x8000, r201
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	add_u32 r186, 0x8000, r198
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	add_u32 r190, 0x8000, r202
	mma_f32_16x16x16bf16 r168, r142, r26, r168
	add_u32 r187, 0x8000, r199
	mma_f32_16x16x16bf16 r172, r142, r90, r172
	add_u32 r191, 0x8000, r203
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	pk_fma_f32 r196, r196, s8, r198
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	pk_fma_f32 r200, r200, s8, r202
	mma_f32_16x16x16bf16 r168, r144, r32, r168
	perm_b32 r184, r184, r185, s10
	mma_f32_16x16x16bf16 r172, r144, r96, r172
	perm_b32 r188, r188, r189, s10
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	perm_b32 r185, r186, r187, s10
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	perm_b32 r189, r190, r191, s10
	mma_f32_16x16x16bf16 r168, r146, r34, r168
	add_f32 r208, r208, r196
	mma_f32_16x16x16bf16 r172, r146, r98, r172
	add_f32 r210, r210, r200
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	add_f32 r208, r208, r197
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	add_f32 r210, r210, r201
	mma_f32_16x16x16bf16 r168, r148, r40, r168
	snop 2
	mma_f32_16x16x16bf16 r172, r148, r104, r172
	snop 2
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	sts_b64 r243, 0x3000, r184
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	sts_b64 r243, 0x3400, r188
	mma_f32_16x16x16bf16 r168, r150, r42, r168
	mma_f32_16x16x16bf16 r172, r150, r106, r172
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r168, r152, r48, r168
	mma_f32_16x16x16bf16 r172, r152, r112, r172
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r168, r154, r50, r168
	mma_f32_16x16x16bf16 r172, r154, r114, r172
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r168, r156, r56, r168
	mma_f32_16x16x16bf16 r172, r156, r120, r172
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r168, r158, r58, r168
	mma_f32_16x16x16bf16 r172, r158, r122, r172
	snop 3
	sts_b128 r241, 0x0, r160
	sts_b128 r241, 0x1000, r164
	bra Ldone6
Lpv6:
	lds_b64 r196, r244, 0x2000
	lds_b64 r198, r244, 0x2200
	lds_b64 r200, r244, 0x2400
	lds_b64 r202, r244, 0x2600
	lds_b64 r204, r244, 0x2800
	lds_b64 r206, r244, 0x2a00
	lds_b64 r208, r244, 0x2c00
	lds_b64 r210, r244, 0x2e00
	lds_b64_trans_4x16 r160, r239, 0x0
	lds_b64_trans_4x16 r162, r240, 0x0
	lds_b64_trans_4x16 r164, r250, 0x0
	lds_b64_trans_4x16 r166, r251, 0x0
	arrive bsmcnt(11)
	mma_f32_16x16x16bf16 r0, r128, r196, r0
	mma_f32_16x16x16bf16 r4, r130, r196, r4
	lds_b64_trans_4x16 r168, r239, 0x80
	mma_f32_16x16x16bf16 r8, r132, r196, r8
	mma_f32_16x16x16bf16 r12, r134, r196, r12
	mma_f32_16x16x16bf16 r64, r136, r196, r64
	mma_f32_16x16x16bf16 r68, r138, r196, r68
	lds_b64_trans_4x16 r170, r240, 0x80
	mma_f32_16x16x16bf16 r72, r140, r196, r72
	mma_f32_16x16x16bf16 r76, r142, r196, r76
	arrive bsmcnt(12)
	mma_f32_16x16x16bf16 r16, r128, r198, r16
	mma_f32_16x16x16bf16 r20, r130, r198, r20
	lds_b64_trans_4x16 r172, r250, 0x80
	mma_f32_16x16x16bf16 r24, r132, r198, r24
	mma_f32_16x16x16bf16 r28, r134, r198, r28
	mma_f32_16x16x16bf16 r80, r136, r198, r80
	mma_f32_16x16x16bf16 r84, r138, r198, r84
	lds_b64_trans_4x16 r174, r251, 0x80
	mma_f32_16x16x16bf16 r88, r140, r198, r88
	mma_f32_16x16x16bf16 r92, r142, r198, r92
	arrive bsmcnt(13)
	mma_f32_16x16x16bf16 r32, r128, r200, r32
	mma_f32_16x16x16bf16 r36, r130, r200, r36
	lds_b64_trans_4x16 r176, r239, 0x1000
	mma_f32_16x16x16bf16 r40, r132, r200, r40
	mma_f32_16x16x16bf16 r44, r134, r200, r44
	mma_f32_16x16x16bf16 r96, r136, r200, r96
	mma_f32_16x16x16bf16 r100, r138, r200, r100
	lds_b64_trans_4x16 r178, r240, 0x1000
	mma_f32_16x16x16bf16 r104, r140, r200, r104
	mma_f32_16x16x16bf16 r108, r142, r200, r108
	arrive bsmcnt(14)
	mma_f32_16x16x16bf16 r48, r128, r202, r48
	mma_f32_16x16x16bf16 r52, r130, r202, r52
	lds_b64_trans_4x16 r180, r250, 0x1000
	mma_f32_16x16x16bf16 r56, r132, r202, r56
	mma_f32_16x16x16bf16 r60, r134, r202, r60
	mma_f32_16x16x16bf16 r112, r136, r202, r112
	mma_f32_16x16x16bf16 r116, r138, r202, r116
	lds_b64_trans_4x16 r182, r251, 0x1000
	mma_f32_16x16x16bf16 r120, r140, r202, r120
	mma_f32_16x16x16bf16 r124, r142, r202, r124
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r0, r144, r204, r0
	mma_f32_16x16x16bf16 r4, r146, r204, r4
	lds_b64_trans_4x16 r184, r239, 0x1080
	mma_f32_16x16x16bf16 r8, r148, r204, r8
	mma_f32_16x16x16bf16 r12, r150, r204, r12
	mma_f32_16x16x16bf16 r64, r152, r204, r64
	mma_f32_16x16x16bf16 r68, r154, r204, r68
	lds_b64_trans_4x16 r186, r240, 0x1080
	mma_f32_16x16x16bf16 r72, r156, r204, r72
	mma_f32_16x16x16bf16 r76, r158, r204, r76
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r16, r144, r206, r16
	mma_f32_16x16x16bf16 r20, r146, r206, r20
	lds_b64_trans_4x16 r188, r250, 0x1080
	mma_f32_16x16x16bf16 r24, r148, r206, r24
	mma_f32_16x16x16bf16 r28, r150, r206, r28
	mma_f32_16x16x16bf16 r80, r152, r206, r80
	mma_f32_16x16x16bf16 r84, r154, r206, r84
	lds_b64_trans_4x16 r190, r251, 0x1080
	mma_f32_16x16x16bf16 r88, r156, r206, r88
	mma_f32_16x16x16bf16 r92, r158, r206, r92
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r32, r144, r208, r32
	mma_f32_16x16x16bf16 r36, r146, r208, r36
	mma_f32_16x16x16bf16 r40, r148, r208, r40
	mma_f32_16x16x16bf16 r44, r150, r208, r44
	mma_f32_16x16x16bf16 r96, r152, r208, r96
	mma_f32_16x16x16bf16 r100, r154, r208, r100
	mma_f32_16x16x16bf16 r104, r156, r208, r104
	mma_f32_16x16x16bf16 r108, r158, r208, r108
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r48, r144, r210, r48
	mma_f32_16x16x16bf16 r52, r146, r210, r52
	mma_f32_16x16x16bf16 r56, r148, r210, r56
	mma_f32_16x16x16bf16 r60, r150, r210, r60
	mma_f32_16x16x16bf16 r112, r152, r210, r112
	mma_f32_16x16x16bf16 r116, r154, r210, r116
	mma_f32_16x16x16bf16 r120, r156, r210, r120
	mma_f32_16x16x16bf16 r124, r158, r210, r124
Ldone6:
	arrive 0
	barrier
	xor_b32 r254, 64, r233
	xor_b32 r250, 64, r235
	xor_b32 r251, 64, r236
	add_u32 r245, 0x80, r245
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	ldg_b32 r248, s44, r245, 0x0
	smov_b32 md, s28
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s29
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s30
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s31
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv7
	lds_b128 r184, r242, 0x0
	lds_b128 r188, r242, 0x1000
	lds_b128 r128, r233, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r233, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r233, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r233, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(8)
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	pk_fma_f32 r184, r168, s8, r184
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	pk_fma_f32 r188, r172, s8, r188
	mma_f32_16x16x16bf16 r176, r128, r0, r204
	pk_fma_f32 r186, r170, s8, r186
	mma_f32_16x16x16bf16 r180, r128, r64, r204
	pk_fma_f32 r190, r174, s8, r190
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	max_f32 r209, r209, r184
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	max_f32 r211, r211, r188
	mma_f32_16x16x16bf16 r176, r130, r2, r176
	max_f32 r209, r209, r185
	mma_f32_16x16x16bf16 r180, r130, r66, r180
	max_f32 r211, r211, r189
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	max_f32 r209, r209, r186
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	max_f32 r211, r211, r190
	mma_f32_16x16x16bf16 r176, r132, r8, r176
	max_f32 r209, r209, r187
	mma_f32_16x16x16bf16 r180, r132, r72, r180
	max_f32 r211, r211, r191
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	pk_fma_f32 r184, r184, s6, r212
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	pk_fma_f32 r188, r188, s6, r214
	mma_f32_16x16x16bf16 r176, r134, r10, r176
	pk_fma_f32 r186, r186, s6, r212
	mma_f32_16x16x16bf16 r180, r134, r74, r180
	pk_fma_f32 r190, r190, s6, r214
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	exp_f32 r196, r184
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	exp_f32 r200, r188
	mma_f32_16x16x16bf16 r176, r136, r16, r176
	exp_f32 r197, r185
	mma_f32_16x16x16bf16 r180, r136, r80, r180
	exp_f32 r201, r189
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	exp_f32 r198, r186
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	exp_f32 r202, r190
	mma_f32_16x16x16bf16 r176, r138, r18, r176
	exp_f32 r199, r187
	mma_f32_16x16x16bf16 r180, r138, r82, r180
	exp_f32 r203, r191
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	add_u32 r184, 0x8000, r196
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	add_u32 r188, 0x8000, r200
	mma_f32_16x16x16bf16 r176, r140, r24, r176
	add_u32 r185, 0x8000, r197
	mma_f32_16x16x16bf16 r180, r140, r88, r180
	add_u32 r189, 0x8000, r201
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	add_u32 r186, 0x8000, r198
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	add_u32 r190, 0x8000, r202
	mma_f32_16x16x16bf16 r176, r142, r26, r176
	add_u32 r187, 0x8000, r199
	mma_f32_16x16x16bf16 r180, r142, r90, r180
	add_u32 r191, 0x8000, r203
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	pk_fma_f32 r196, r196, s8, r198
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	pk_fma_f32 r200, r200, s8, r202
	mma_f32_16x16x16bf16 r176, r144, r32, r176
	perm_b32 r184, r184, r185, s10
	mma_f32_16x16x16bf16 r180, r144, r96, r180
	perm_b32 r188, r188, r189, s10
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	perm_b32 r185, r186, r187, s10
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	perm_b32 r189, r190, r191, s10
	mma_f32_16x16x16bf16 r176, r146, r34, r176
	add_f32 r208, r208, r196
	mma_f32_16x16x16bf16 r180, r146, r98, r180
	add_f32 r210, r210, r200
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	add_f32 r208, r208, r197
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	add_f32 r210, r210, r201
	mma_f32_16x16x16bf16 r176, r148, r40, r176
	snop 2
	mma_f32_16x16x16bf16 r180, r148, r104, r180
	snop 2
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	sts_b64 r243, 0x2000, r184
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	sts_b64 r243, 0x2400, r188
	mma_f32_16x16x16bf16 r176, r150, r42, r176
	mma_f32_16x16x16bf16 r180, r150, r106, r180
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r176, r152, r48, r176
	mma_f32_16x16x16bf16 r180, r152, r112, r180
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r176, r154, r50, r176
	mma_f32_16x16x16bf16 r180, r154, r114, r180
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r176, r156, r56, r176
	mma_f32_16x16x16bf16 r180, r156, r120, r180
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r176, r158, r58, r176
	mma_f32_16x16x16bf16 r180, r158, r122, r180
	snop 3
	sts_b128 r241, 0x2000, r160
	sts_b128 r241, 0x3000, r164
	bra Ldone7
Lpv7:
	lds_b64 r196, r244, 0x3000
	lds_b64 r198, r244, 0x3200
	lds_b64 r200, r244, 0x3400
	lds_b64 r202, r244, 0x3600
	lds_b64 r204, r244, 0x3800
	lds_b64 r206, r244, 0x3a00
	lds_b64 r208, r244, 0x3c00
	lds_b64 r210, r244, 0x3e00
	lds_b64_trans_4x16 r128, r235, 0x0
	lds_b64_trans_4x16 r130, r236, 0x0
	lds_b64_trans_4x16 r132, r250, 0x0
	lds_b64_trans_4x16 r134, r251, 0x0
	arrive bsmcnt(11)
	mma_f32_16x16x16bf16 r0, r160, r196, r0
	mma_f32_16x16x16bf16 r4, r162, r196, r4
	lds_b64_trans_4x16 r136, r235, 0x80
	mma_f32_16x16x16bf16 r8, r164, r196, r8
	mma_f32_16x16x16bf16 r12, r166, r196, r12
	mma_f32_16x16x16bf16 r64, r168, r196, r64
	mma_f32_16x16x16bf16 r68, r170, r196, r68
	lds_b64_trans_4x16 r138, r236, 0x80
	mma_f32_16x16x16bf16 r72, r172, r196, r72
	mma_f32_16x16x16bf16 r76, r174, r196, r76
	arrive bsmcnt(12)
	mma_f32_16x16x16bf16 r16, r160, r198, r16
	mma_f32_16x16x16bf16 r20, r162, r198, r20
	lds_b64_trans_4x16 r140, r250, 0x80
	mma_f32_16x16x16bf16 r24, r164, r198, r24
	mma_f32_16x16x16bf16 r28, r166, r198, r28
	mma_f32_16x16x16bf16 r80, r168, r198, r80
	mma_f32_16x16x16bf16 r84, r170, r198, r84
	lds_b64_trans_4x16 r142, r251, 0x80
	mma_f32_16x16x16bf16 r88, r172, r198, r88
	mma_f32_16x16x16bf16 r92, r174, r198, r92
	arrive bsmcnt(13)
	mma_f32_16x16x16bf16 r32, r160, r200, r32
	mma_f32_16x16x16bf16 r36, r162, r200, r36
	lds_b64_trans_4x16 r144, r235, 0x1000
	mma_f32_16x16x16bf16 r40, r164, r200, r40
	mma_f32_16x16x16bf16 r44, r166, r200, r44
	mma_f32_16x16x16bf16 r96, r168, r200, r96
	mma_f32_16x16x16bf16 r100, r170, r200, r100
	lds_b64_trans_4x16 r146, r236, 0x1000
	mma_f32_16x16x16bf16 r104, r172, r200, r104
	mma_f32_16x16x16bf16 r108, r174, r200, r108
	arrive bsmcnt(14)
	mma_f32_16x16x16bf16 r48, r160, r202, r48
	mma_f32_16x16x16bf16 r52, r162, r202, r52
	lds_b64_trans_4x16 r148, r250, 0x1000
	mma_f32_16x16x16bf16 r56, r164, r202, r56
	mma_f32_16x16x16bf16 r60, r166, r202, r60
	mma_f32_16x16x16bf16 r112, r168, r202, r112
	mma_f32_16x16x16bf16 r116, r170, r202, r116
	lds_b64_trans_4x16 r150, r251, 0x1000
	mma_f32_16x16x16bf16 r120, r172, r202, r120
	mma_f32_16x16x16bf16 r124, r174, r202, r124
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r0, r176, r204, r0
	mma_f32_16x16x16bf16 r4, r178, r204, r4
	lds_b64_trans_4x16 r152, r235, 0x1080
	mma_f32_16x16x16bf16 r8, r180, r204, r8
	mma_f32_16x16x16bf16 r12, r182, r204, r12
	mma_f32_16x16x16bf16 r64, r184, r204, r64
	mma_f32_16x16x16bf16 r68, r186, r204, r68
	lds_b64_trans_4x16 r154, r236, 0x1080
	mma_f32_16x16x16bf16 r72, r188, r204, r72
	mma_f32_16x16x16bf16 r76, r190, r204, r76
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r16, r176, r206, r16
	mma_f32_16x16x16bf16 r20, r178, r206, r20
	lds_b64_trans_4x16 r156, r250, 0x1080
	mma_f32_16x16x16bf16 r24, r180, r206, r24
	mma_f32_16x16x16bf16 r28, r182, r206, r28
	mma_f32_16x16x16bf16 r80, r184, r206, r80
	mma_f32_16x16x16bf16 r84, r186, r206, r84
	lds_b64_trans_4x16 r158, r251, 0x1080
	mma_f32_16x16x16bf16 r88, r188, r206, r88
	mma_f32_16x16x16bf16 r92, r190, r206, r92
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r32, r176, r208, r32
	mma_f32_16x16x16bf16 r36, r178, r208, r36
	mma_f32_16x16x16bf16 r40, r180, r208, r40
	mma_f32_16x16x16bf16 r44, r182, r208, r44
	mma_f32_16x16x16bf16 r96, r184, r208, r96
	mma_f32_16x16x16bf16 r100, r186, r208, r100
	mma_f32_16x16x16bf16 r104, r188, r208, r104
	mma_f32_16x16x16bf16 r108, r190, r208, r108
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r48, r176, r210, r48
	mma_f32_16x16x16bf16 r52, r178, r210, r52
	mma_f32_16x16x16bf16 r56, r180, r210, r56
	mma_f32_16x16x16bf16 r60, r182, r210, r60
	mma_f32_16x16x16bf16 r112, r184, r210, r112
	mma_f32_16x16x16bf16 r116, r186, r210, r116
	mma_f32_16x16x16bf16 r120, r188, r210, r120
	mma_f32_16x16x16bf16 r124, r190, r210, r124
Ldone7:
	arrive 0
	barrier
	bra LRsteady
LRout:
	xor_b32 r254, 64, r232
	xor_b32 r250, 64, r239
	xor_b32 r251, 64, r240
	shl_add_u32 r192, 10, r248, r246
	add_u32 r193, 0x100, r192
	add_u32 r194, 0x200, r192
	add_u32 r195, 0x300, r192
	smov_b32 md, s24
	snop 0
	ldg_b128 r0, s42, r192, 0x0 ret0_en bsm
	smov_b32 md, s25
	snop 0
	ldg_b128 r0, s42, r193, 0x0 ret0_en bsm
	smov_b32 md, s26
	snop 0
	ldg_b128 r0, s42, r194, 0x0 ret0_en bsm
	smov_b32 md, s27
	snop 0
	ldg_b128 r0, s42, r195, 0x0 ret0_en bsm
	smov_b32 md, s19
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv18
	lds_b128 r184, r242, 0x2000
	lds_b128 r188, r242, 0x3000
	lds_b128 r128, r232, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r232, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r232, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r232, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(8)
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	pk_fma_f32 r184, r176, s8, r184
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	pk_fma_f32 r188, r180, s8, r188
	mma_f32_16x16x16bf16 r168, r128, r0, r204
	pk_fma_f32 r186, r178, s8, r186
	mma_f32_16x16x16bf16 r172, r128, r64, r204
	pk_fma_f32 r190, r182, s8, r190
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	max_f32 r209, r209, r184
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	max_f32 r211, r211, r188
	mma_f32_16x16x16bf16 r168, r130, r2, r168
	max_f32 r209, r209, r185
	mma_f32_16x16x16bf16 r172, r130, r66, r172
	max_f32 r211, r211, r189
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	max_f32 r209, r209, r186
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	max_f32 r211, r211, r190
	mma_f32_16x16x16bf16 r168, r132, r8, r168
	max_f32 r209, r209, r187
	mma_f32_16x16x16bf16 r172, r132, r72, r172
	max_f32 r211, r211, r191
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	pk_fma_f32 r184, r184, s6, r212
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	pk_fma_f32 r188, r188, s6, r214
	mma_f32_16x16x16bf16 r168, r134, r10, r168
	pk_fma_f32 r186, r186, s6, r212
	mma_f32_16x16x16bf16 r172, r134, r74, r172
	pk_fma_f32 r190, r190, s6, r214
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	exp_f32 r196, r184
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	exp_f32 r200, r188
	mma_f32_16x16x16bf16 r168, r136, r16, r168
	exp_f32 r197, r185
	mma_f32_16x16x16bf16 r172, r136, r80, r172
	exp_f32 r201, r189
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	exp_f32 r198, r186
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	exp_f32 r202, r190
	mma_f32_16x16x16bf16 r168, r138, r18, r168
	exp_f32 r199, r187
	mma_f32_16x16x16bf16 r172, r138, r82, r172
	exp_f32 r203, r191
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	add_u32 r184, 0x8000, r196
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	add_u32 r188, 0x8000, r200
	mma_f32_16x16x16bf16 r168, r140, r24, r168
	add_u32 r185, 0x8000, r197
	mma_f32_16x16x16bf16 r172, r140, r88, r172
	add_u32 r189, 0x8000, r201
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	add_u32 r186, 0x8000, r198
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	add_u32 r190, 0x8000, r202
	mma_f32_16x16x16bf16 r168, r142, r26, r168
	add_u32 r187, 0x8000, r199
	mma_f32_16x16x16bf16 r172, r142, r90, r172
	add_u32 r191, 0x8000, r203
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	pk_fma_f32 r196, r196, s8, r198
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	pk_fma_f32 r200, r200, s8, r202
	mma_f32_16x16x16bf16 r168, r144, r32, r168
	perm_b32 r184, r184, r185, s10
	mma_f32_16x16x16bf16 r172, r144, r96, r172
	perm_b32 r188, r188, r189, s10
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	perm_b32 r185, r186, r187, s10
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	perm_b32 r189, r190, r191, s10
	mma_f32_16x16x16bf16 r168, r146, r34, r168
	add_f32 r208, r208, r196
	mma_f32_16x16x16bf16 r172, r146, r98, r172
	add_f32 r210, r210, r200
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	add_f32 r208, r208, r197
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	add_f32 r210, r210, r201
	mma_f32_16x16x16bf16 r168, r148, r40, r168
	snop 2
	mma_f32_16x16x16bf16 r172, r148, r104, r172
	snop 2
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	sts_b64 r243, 0x3000, r184
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	sts_b64 r243, 0x3400, r188
	mma_f32_16x16x16bf16 r168, r150, r42, r168
	mma_f32_16x16x16bf16 r172, r150, r106, r172
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r168, r152, r48, r168
	mma_f32_16x16x16bf16 r172, r152, r112, r172
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r168, r154, r50, r168
	mma_f32_16x16x16bf16 r172, r154, r114, r172
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r168, r156, r56, r168
	mma_f32_16x16x16bf16 r172, r156, r120, r172
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r168, r158, r58, r168
	mma_f32_16x16x16bf16 r172, r158, r122, r172
	snop 3
	sts_b128 r241, 0x0, r160
	sts_b128 r241, 0x1000, r164
	bra Ldone18
Lpv18:
	lds_b64 r196, r244, 0x2000
	lds_b64 r198, r244, 0x2200
	lds_b64 r200, r244, 0x2400
	lds_b64 r202, r244, 0x2600
	lds_b64 r204, r244, 0x2800
	lds_b64 r206, r244, 0x2a00
	lds_b64 r208, r244, 0x2c00
	lds_b64 r210, r244, 0x2e00
	lds_b64_trans_4x16 r160, r239, 0x0
	lds_b64_trans_4x16 r162, r240, 0x0
	lds_b64_trans_4x16 r164, r250, 0x0
	lds_b64_trans_4x16 r166, r251, 0x0
	arrive bsmcnt(11)
	mma_f32_16x16x16bf16 r0, r128, r196, r0
	mma_f32_16x16x16bf16 r4, r130, r196, r4
	lds_b64_trans_4x16 r168, r239, 0x80
	mma_f32_16x16x16bf16 r8, r132, r196, r8
	mma_f32_16x16x16bf16 r12, r134, r196, r12
	mma_f32_16x16x16bf16 r64, r136, r196, r64
	mma_f32_16x16x16bf16 r68, r138, r196, r68
	lds_b64_trans_4x16 r170, r240, 0x80
	mma_f32_16x16x16bf16 r72, r140, r196, r72
	mma_f32_16x16x16bf16 r76, r142, r196, r76
	arrive bsmcnt(12)
	mma_f32_16x16x16bf16 r16, r128, r198, r16
	mma_f32_16x16x16bf16 r20, r130, r198, r20
	lds_b64_trans_4x16 r172, r250, 0x80
	mma_f32_16x16x16bf16 r24, r132, r198, r24
	mma_f32_16x16x16bf16 r28, r134, r198, r28
	mma_f32_16x16x16bf16 r80, r136, r198, r80
	mma_f32_16x16x16bf16 r84, r138, r198, r84
	lds_b64_trans_4x16 r174, r251, 0x80
	mma_f32_16x16x16bf16 r88, r140, r198, r88
	mma_f32_16x16x16bf16 r92, r142, r198, r92
	arrive bsmcnt(13)
	mma_f32_16x16x16bf16 r32, r128, r200, r32
	mma_f32_16x16x16bf16 r36, r130, r200, r36
	lds_b64_trans_4x16 r176, r239, 0x1000
	mma_f32_16x16x16bf16 r40, r132, r200, r40
	mma_f32_16x16x16bf16 r44, r134, r200, r44
	mma_f32_16x16x16bf16 r96, r136, r200, r96
	mma_f32_16x16x16bf16 r100, r138, r200, r100
	lds_b64_trans_4x16 r178, r240, 0x1000
	mma_f32_16x16x16bf16 r104, r140, r200, r104
	mma_f32_16x16x16bf16 r108, r142, r200, r108
	arrive bsmcnt(14)
	mma_f32_16x16x16bf16 r48, r128, r202, r48
	mma_f32_16x16x16bf16 r52, r130, r202, r52
	lds_b64_trans_4x16 r180, r250, 0x1000
	mma_f32_16x16x16bf16 r56, r132, r202, r56
	mma_f32_16x16x16bf16 r60, r134, r202, r60
	mma_f32_16x16x16bf16 r112, r136, r202, r112
	mma_f32_16x16x16bf16 r116, r138, r202, r116
	lds_b64_trans_4x16 r182, r251, 0x1000
	mma_f32_16x16x16bf16 r120, r140, r202, r120
	mma_f32_16x16x16bf16 r124, r142, r202, r124
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r0, r144, r204, r0
	mma_f32_16x16x16bf16 r4, r146, r204, r4
	lds_b64_trans_4x16 r184, r239, 0x1080
	mma_f32_16x16x16bf16 r8, r148, r204, r8
	mma_f32_16x16x16bf16 r12, r150, r204, r12
	mma_f32_16x16x16bf16 r64, r152, r204, r64
	mma_f32_16x16x16bf16 r68, r154, r204, r68
	lds_b64_trans_4x16 r186, r240, 0x1080
	mma_f32_16x16x16bf16 r72, r156, r204, r72
	mma_f32_16x16x16bf16 r76, r158, r204, r76
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r16, r144, r206, r16
	mma_f32_16x16x16bf16 r20, r146, r206, r20
	lds_b64_trans_4x16 r188, r250, 0x1080
	mma_f32_16x16x16bf16 r24, r148, r206, r24
	mma_f32_16x16x16bf16 r28, r150, r206, r28
	mma_f32_16x16x16bf16 r80, r152, r206, r80
	mma_f32_16x16x16bf16 r84, r154, r206, r84
	lds_b64_trans_4x16 r190, r251, 0x1080
	mma_f32_16x16x16bf16 r88, r156, r206, r88
	mma_f32_16x16x16bf16 r92, r158, r206, r92
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r32, r144, r208, r32
	mma_f32_16x16x16bf16 r36, r146, r208, r36
	mma_f32_16x16x16bf16 r40, r148, r208, r40
	mma_f32_16x16x16bf16 r44, r150, r208, r44
	mma_f32_16x16x16bf16 r96, r152, r208, r96
	mma_f32_16x16x16bf16 r100, r154, r208, r100
	mma_f32_16x16x16bf16 r104, r156, r208, r104
	mma_f32_16x16x16bf16 r108, r158, r208, r108
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r48, r144, r210, r48
	mma_f32_16x16x16bf16 r52, r146, r210, r52
	mma_f32_16x16x16bf16 r56, r148, r210, r56
	mma_f32_16x16x16bf16 r60, r150, r210, r60
	mma_f32_16x16x16bf16 r112, r152, r210, r112
	mma_f32_16x16x16bf16 r116, r154, r210, r116
	mma_f32_16x16x16bf16 r120, r156, r210, r120
	mma_f32_16x16x16bf16 r124, r158, r210, r124
Ldone18:
	arrive 0
	barrier
	xor_b32 r254, 64, r233
	xor_b32 r250, 64, r235
	xor_b32 r251, 64, r236
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv19
	lds_b128 r184, r242, 0x0
	lds_b128 r188, r242, 0x1000
	lds_b128 r128, r233, 0x0
	lds_b128 r132, r254, 0x0
	lds_b128 r136, r233, 0x80
	lds_b128 r140, r254, 0x80
	lds_b128 r144, r233, 0x2000
	lds_b128 r148, r254, 0x2000
	lds_b128 r152, r233, 0x2080
	lds_b128 r156, r254, 0x2080
	arrive bsmcnt(8)
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r160, r128, r4, r204
	pk_fma_f32 r184, r168, s8, r184
	mma_f32_16x16x16bf16 r164, r128, r68, r204
	pk_fma_f32 r188, r172, s8, r188
	mma_f32_16x16x16bf16 r176, r128, r0, r204
	pk_fma_f32 r186, r170, s8, r186
	mma_f32_16x16x16bf16 r180, r128, r64, r204
	pk_fma_f32 r190, r174, s8, r190
	mma_f32_16x16x16bf16 r160, r130, r6, r160
	max_f32 r209, r209, r184
	mma_f32_16x16x16bf16 r164, r130, r70, r164
	max_f32 r211, r211, r188
	mma_f32_16x16x16bf16 r176, r130, r2, r176
	max_f32 r209, r209, r185
	mma_f32_16x16x16bf16 r180, r130, r66, r180
	max_f32 r211, r211, r189
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r160, r132, r12, r160
	max_f32 r209, r209, r186
	mma_f32_16x16x16bf16 r164, r132, r76, r164
	max_f32 r211, r211, r190
	mma_f32_16x16x16bf16 r176, r132, r8, r176
	max_f32 r209, r209, r187
	mma_f32_16x16x16bf16 r180, r132, r72, r180
	max_f32 r211, r211, r191
	mma_f32_16x16x16bf16 r160, r134, r14, r160
	pk_fma_f32 r184, r184, s6, r212
	mma_f32_16x16x16bf16 r164, r134, r78, r164
	pk_fma_f32 r188, r188, s6, r214
	mma_f32_16x16x16bf16 r176, r134, r10, r176
	pk_fma_f32 r186, r186, s6, r212
	mma_f32_16x16x16bf16 r180, r134, r74, r180
	pk_fma_f32 r190, r190, s6, r214
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r160, r136, r20, r160
	exp_f32 r196, r184
	mma_f32_16x16x16bf16 r164, r136, r84, r164
	exp_f32 r200, r188
	mma_f32_16x16x16bf16 r176, r136, r16, r176
	exp_f32 r197, r185
	mma_f32_16x16x16bf16 r180, r136, r80, r180
	exp_f32 r201, r189
	mma_f32_16x16x16bf16 r160, r138, r22, r160
	exp_f32 r198, r186
	mma_f32_16x16x16bf16 r164, r138, r86, r164
	exp_f32 r202, r190
	mma_f32_16x16x16bf16 r176, r138, r18, r176
	exp_f32 r199, r187
	mma_f32_16x16x16bf16 r180, r138, r82, r180
	exp_f32 r203, r191
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r160, r140, r28, r160
	add_u32 r184, 0x8000, r196
	mma_f32_16x16x16bf16 r164, r140, r92, r164
	add_u32 r188, 0x8000, r200
	mma_f32_16x16x16bf16 r176, r140, r24, r176
	add_u32 r185, 0x8000, r197
	mma_f32_16x16x16bf16 r180, r140, r88, r180
	add_u32 r189, 0x8000, r201
	mma_f32_16x16x16bf16 r160, r142, r30, r160
	add_u32 r186, 0x8000, r198
	mma_f32_16x16x16bf16 r164, r142, r94, r164
	add_u32 r190, 0x8000, r202
	mma_f32_16x16x16bf16 r176, r142, r26, r176
	add_u32 r187, 0x8000, r199
	mma_f32_16x16x16bf16 r180, r142, r90, r180
	add_u32 r191, 0x8000, r203
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r160, r144, r36, r160
	pk_fma_f32 r196, r196, s8, r198
	mma_f32_16x16x16bf16 r164, r144, r100, r164
	pk_fma_f32 r200, r200, s8, r202
	mma_f32_16x16x16bf16 r176, r144, r32, r176
	perm_b32 r184, r184, r185, s10
	mma_f32_16x16x16bf16 r180, r144, r96, r180
	perm_b32 r188, r188, r189, s10
	mma_f32_16x16x16bf16 r160, r146, r38, r160
	perm_b32 r185, r186, r187, s10
	mma_f32_16x16x16bf16 r164, r146, r102, r164
	perm_b32 r189, r190, r191, s10
	mma_f32_16x16x16bf16 r176, r146, r34, r176
	add_f32 r208, r208, r196
	mma_f32_16x16x16bf16 r180, r146, r98, r180
	add_f32 r210, r210, r200
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r160, r148, r44, r160
	add_f32 r208, r208, r197
	mma_f32_16x16x16bf16 r164, r148, r108, r164
	add_f32 r210, r210, r201
	mma_f32_16x16x16bf16 r176, r148, r40, r176
	snop 2
	mma_f32_16x16x16bf16 r180, r148, r104, r180
	snop 2
	mma_f32_16x16x16bf16 r160, r150, r46, r160
	sts_b64 r243, 0x2000, r184
	mma_f32_16x16x16bf16 r164, r150, r110, r164
	sts_b64 r243, 0x2400, r188
	mma_f32_16x16x16bf16 r176, r150, r42, r176
	mma_f32_16x16x16bf16 r180, r150, r106, r180
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r160, r152, r52, r160
	mma_f32_16x16x16bf16 r164, r152, r116, r164
	mma_f32_16x16x16bf16 r176, r152, r48, r176
	mma_f32_16x16x16bf16 r180, r152, r112, r180
	mma_f32_16x16x16bf16 r160, r154, r54, r160
	mma_f32_16x16x16bf16 r164, r154, r118, r164
	mma_f32_16x16x16bf16 r176, r154, r50, r176
	mma_f32_16x16x16bf16 r180, r154, r114, r180
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r160, r156, r60, r160
	mma_f32_16x16x16bf16 r164, r156, r124, r164
	mma_f32_16x16x16bf16 r176, r156, r56, r176
	mma_f32_16x16x16bf16 r180, r156, r120, r180
	mma_f32_16x16x16bf16 r160, r158, r62, r160
	mma_f32_16x16x16bf16 r164, r158, r126, r164
	mma_f32_16x16x16bf16 r176, r158, r58, r176
	mma_f32_16x16x16bf16 r180, r158, r122, r180
	snop 3
	sts_b128 r241, 0x2000, r160
	sts_b128 r241, 0x3000, r164
	bra Ldone19
Lpv19:
	lds_b64 r196, r244, 0x3000
	lds_b64 r198, r244, 0x3200
	lds_b64 r200, r244, 0x3400
	lds_b64 r202, r244, 0x3600
	lds_b64 r204, r244, 0x3800
	lds_b64 r206, r244, 0x3a00
	lds_b64 r208, r244, 0x3c00
	lds_b64 r210, r244, 0x3e00
	lds_b64_trans_4x16 r128, r235, 0x0
	lds_b64_trans_4x16 r130, r236, 0x0
	lds_b64_trans_4x16 r132, r250, 0x0
	lds_b64_trans_4x16 r134, r251, 0x0
	arrive bsmcnt(11)
	mma_f32_16x16x16bf16 r0, r160, r196, r0
	mma_f32_16x16x16bf16 r4, r162, r196, r4
	lds_b64_trans_4x16 r136, r235, 0x80
	mma_f32_16x16x16bf16 r8, r164, r196, r8
	mma_f32_16x16x16bf16 r12, r166, r196, r12
	mma_f32_16x16x16bf16 r64, r168, r196, r64
	mma_f32_16x16x16bf16 r68, r170, r196, r68
	lds_b64_trans_4x16 r138, r236, 0x80
	mma_f32_16x16x16bf16 r72, r172, r196, r72
	mma_f32_16x16x16bf16 r76, r174, r196, r76
	arrive bsmcnt(12)
	mma_f32_16x16x16bf16 r16, r160, r198, r16
	mma_f32_16x16x16bf16 r20, r162, r198, r20
	lds_b64_trans_4x16 r140, r250, 0x80
	mma_f32_16x16x16bf16 r24, r164, r198, r24
	mma_f32_16x16x16bf16 r28, r166, r198, r28
	mma_f32_16x16x16bf16 r80, r168, r198, r80
	mma_f32_16x16x16bf16 r84, r170, r198, r84
	lds_b64_trans_4x16 r142, r251, 0x80
	mma_f32_16x16x16bf16 r88, r172, r198, r88
	mma_f32_16x16x16bf16 r92, r174, r198, r92
	arrive bsmcnt(13)
	mma_f32_16x16x16bf16 r32, r160, r200, r32
	mma_f32_16x16x16bf16 r36, r162, r200, r36
	lds_b64_trans_4x16 r144, r235, 0x1000
	mma_f32_16x16x16bf16 r40, r164, r200, r40
	mma_f32_16x16x16bf16 r44, r166, r200, r44
	mma_f32_16x16x16bf16 r96, r168, r200, r96
	mma_f32_16x16x16bf16 r100, r170, r200, r100
	lds_b64_trans_4x16 r146, r236, 0x1000
	mma_f32_16x16x16bf16 r104, r172, r200, r104
	mma_f32_16x16x16bf16 r108, r174, r200, r108
	arrive bsmcnt(14)
	mma_f32_16x16x16bf16 r48, r160, r202, r48
	mma_f32_16x16x16bf16 r52, r162, r202, r52
	lds_b64_trans_4x16 r148, r250, 0x1000
	mma_f32_16x16x16bf16 r56, r164, r202, r56
	mma_f32_16x16x16bf16 r60, r166, r202, r60
	mma_f32_16x16x16bf16 r112, r168, r202, r112
	mma_f32_16x16x16bf16 r116, r170, r202, r116
	lds_b64_trans_4x16 r150, r251, 0x1000
	mma_f32_16x16x16bf16 r120, r172, r202, r120
	mma_f32_16x16x16bf16 r124, r174, r202, r124
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r0, r176, r204, r0
	mma_f32_16x16x16bf16 r4, r178, r204, r4
	lds_b64_trans_4x16 r152, r235, 0x1080
	mma_f32_16x16x16bf16 r8, r180, r204, r8
	mma_f32_16x16x16bf16 r12, r182, r204, r12
	mma_f32_16x16x16bf16 r64, r184, r204, r64
	mma_f32_16x16x16bf16 r68, r186, r204, r68
	lds_b64_trans_4x16 r154, r236, 0x1080
	mma_f32_16x16x16bf16 r72, r188, r204, r72
	mma_f32_16x16x16bf16 r76, r190, r204, r76
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r16, r176, r206, r16
	mma_f32_16x16x16bf16 r20, r178, r206, r20
	lds_b64_trans_4x16 r156, r250, 0x1080
	mma_f32_16x16x16bf16 r24, r180, r206, r24
	mma_f32_16x16x16bf16 r28, r182, r206, r28
	mma_f32_16x16x16bf16 r80, r184, r206, r80
	mma_f32_16x16x16bf16 r84, r186, r206, r84
	lds_b64_trans_4x16 r158, r251, 0x1080
	mma_f32_16x16x16bf16 r88, r188, r206, r88
	mma_f32_16x16x16bf16 r92, r190, r206, r92
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r32, r176, r208, r32
	mma_f32_16x16x16bf16 r36, r178, r208, r36
	mma_f32_16x16x16bf16 r40, r180, r208, r40
	mma_f32_16x16x16bf16 r44, r182, r208, r44
	mma_f32_16x16x16bf16 r96, r184, r208, r96
	mma_f32_16x16x16bf16 r100, r186, r208, r100
	mma_f32_16x16x16bf16 r104, r188, r208, r104
	mma_f32_16x16x16bf16 r108, r190, r208, r108
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r48, r176, r210, r48
	mma_f32_16x16x16bf16 r52, r178, r210, r52
	mma_f32_16x16x16bf16 r56, r180, r210, r56
	mma_f32_16x16x16bf16 r60, r182, r210, r60
	mma_f32_16x16x16bf16 r112, r184, r210, r112
	mma_f32_16x16x16bf16 r116, r186, r210, r116
	mma_f32_16x16x16bf16 r120, r188, r210, r120
	mma_f32_16x16x16bf16 r124, r190, r210, r124
Ldone19:
	arrive 0
	barrier
	xor_b32 r254, 64, r234
	xor_b32 r250, 64, r237
	xor_b32 r251, 64, r238
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv20
	lds_b128 r184, r242, 0x2000
	lds_b128 r188, r242, 0x3000
	arrive bsmcnt(0)
	pk_fma_f32 r184, r176, s8, r184
	pk_fma_f32 r186, r178, s8, r186
	max_f32 r209, r209, r184
	max_f32 r209, r209, r185
	max_f32 r209, r209, r186
	max_f32 r209, r209, r187
	pk_fma_f32 r184, r184, s6, r212
	pk_fma_f32 r186, r186, s6, r212
	exp_f32 r196, r184
	exp_f32 r197, r185
	exp_f32 r198, r186
	exp_f32 r199, r187
	add_u32 r184, 0x8000, r196
	add_u32 r185, 0x8000, r197
	add_u32 r186, 0x8000, r198
	add_u32 r187, 0x8000, r199
	pk_fma_f32 r196, r196, s8, r198
	perm_b32 r184, r184, r185, s10
	perm_b32 r185, r186, r187, s10
	add_f32 r208, r208, r196
	add_f32 r208, r208, r197
	snop 2
	sts_b64 r243, 0x3000, r184
	pk_fma_f32 r188, r180, s8, r188
	pk_fma_f32 r190, r182, s8, r190
	max_f32 r211, r211, r188
	max_f32 r211, r211, r189
	max_f32 r211, r211, r190
	max_f32 r211, r211, r191
	pk_fma_f32 r188, r188, s6, r214
	pk_fma_f32 r190, r190, s6, r214
	exp_f32 r200, r188
	exp_f32 r201, r189
	exp_f32 r202, r190
	exp_f32 r203, r191
	add_u32 r188, 0x8000, r200
	add_u32 r189, 0x8000, r201
	add_u32 r190, 0x8000, r202
	add_u32 r191, 0x8000, r203
	pk_fma_f32 r200, r200, s8, r202
	perm_b32 r188, r188, r189, s10
	perm_b32 r189, r190, r191, s10
	add_f32 r210, r210, r200
	add_f32 r210, r210, r201
	snop 2
	sts_b64 r243, 0x3400, r188
	bra Ldone20
Lpv20:
	lds_b64 r196, r244, 0x2000
	lds_b64 r198, r244, 0x2200
	lds_b64 r200, r244, 0x2400
	lds_b64 r202, r244, 0x2600
	lds_b64 r204, r244, 0x2800
	lds_b64 r206, r244, 0x2a00
	lds_b64 r208, r244, 0x2c00
	lds_b64 r210, r244, 0x2e00
	lds_b64_trans_4x16 r160, r237, 0x0
	lds_b64_trans_4x16 r162, r238, 0x0
	lds_b64_trans_4x16 r164, r250, 0x0
	lds_b64_trans_4x16 r166, r251, 0x0
	arrive bsmcnt(11)
	mma_f32_16x16x16bf16 r0, r128, r196, r0
	mma_f32_16x16x16bf16 r4, r130, r196, r4
	lds_b64_trans_4x16 r168, r237, 0x80
	mma_f32_16x16x16bf16 r8, r132, r196, r8
	mma_f32_16x16x16bf16 r12, r134, r196, r12
	mma_f32_16x16x16bf16 r64, r136, r196, r64
	mma_f32_16x16x16bf16 r68, r138, r196, r68
	lds_b64_trans_4x16 r170, r238, 0x80
	mma_f32_16x16x16bf16 r72, r140, r196, r72
	mma_f32_16x16x16bf16 r76, r142, r196, r76
	arrive bsmcnt(12)
	mma_f32_16x16x16bf16 r16, r128, r198, r16
	mma_f32_16x16x16bf16 r20, r130, r198, r20
	lds_b64_trans_4x16 r172, r250, 0x80
	mma_f32_16x16x16bf16 r24, r132, r198, r24
	mma_f32_16x16x16bf16 r28, r134, r198, r28
	mma_f32_16x16x16bf16 r80, r136, r198, r80
	mma_f32_16x16x16bf16 r84, r138, r198, r84
	lds_b64_trans_4x16 r174, r251, 0x80
	mma_f32_16x16x16bf16 r88, r140, r198, r88
	mma_f32_16x16x16bf16 r92, r142, r198, r92
	arrive bsmcnt(13)
	mma_f32_16x16x16bf16 r32, r128, r200, r32
	mma_f32_16x16x16bf16 r36, r130, r200, r36
	lds_b64_trans_4x16 r176, r237, 0x1000
	mma_f32_16x16x16bf16 r40, r132, r200, r40
	mma_f32_16x16x16bf16 r44, r134, r200, r44
	mma_f32_16x16x16bf16 r96, r136, r200, r96
	mma_f32_16x16x16bf16 r100, r138, r200, r100
	lds_b64_trans_4x16 r178, r238, 0x1000
	mma_f32_16x16x16bf16 r104, r140, r200, r104
	mma_f32_16x16x16bf16 r108, r142, r200, r108
	arrive bsmcnt(14)
	mma_f32_16x16x16bf16 r48, r128, r202, r48
	mma_f32_16x16x16bf16 r52, r130, r202, r52
	lds_b64_trans_4x16 r180, r250, 0x1000
	mma_f32_16x16x16bf16 r56, r132, r202, r56
	mma_f32_16x16x16bf16 r60, r134, r202, r60
	mma_f32_16x16x16bf16 r112, r136, r202, r112
	mma_f32_16x16x16bf16 r116, r138, r202, r116
	lds_b64_trans_4x16 r182, r251, 0x1000
	mma_f32_16x16x16bf16 r120, r140, r202, r120
	mma_f32_16x16x16bf16 r124, r142, r202, r124
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r0, r144, r204, r0
	mma_f32_16x16x16bf16 r4, r146, r204, r4
	lds_b64_trans_4x16 r184, r237, 0x1080
	mma_f32_16x16x16bf16 r8, r148, r204, r8
	mma_f32_16x16x16bf16 r12, r150, r204, r12
	mma_f32_16x16x16bf16 r64, r152, r204, r64
	mma_f32_16x16x16bf16 r68, r154, r204, r68
	lds_b64_trans_4x16 r186, r238, 0x1080
	mma_f32_16x16x16bf16 r72, r156, r204, r72
	mma_f32_16x16x16bf16 r76, r158, r204, r76
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r16, r144, r206, r16
	mma_f32_16x16x16bf16 r20, r146, r206, r20
	lds_b64_trans_4x16 r188, r250, 0x1080
	mma_f32_16x16x16bf16 r24, r148, r206, r24
	mma_f32_16x16x16bf16 r28, r150, r206, r28
	mma_f32_16x16x16bf16 r80, r152, r206, r80
	mma_f32_16x16x16bf16 r84, r154, r206, r84
	lds_b64_trans_4x16 r190, r251, 0x1080
	mma_f32_16x16x16bf16 r88, r156, r206, r88
	mma_f32_16x16x16bf16 r92, r158, r206, r92
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r32, r144, r208, r32
	mma_f32_16x16x16bf16 r36, r146, r208, r36
	mma_f32_16x16x16bf16 r40, r148, r208, r40
	mma_f32_16x16x16bf16 r44, r150, r208, r44
	mma_f32_16x16x16bf16 r96, r152, r208, r96
	mma_f32_16x16x16bf16 r100, r154, r208, r100
	mma_f32_16x16x16bf16 r104, r156, r208, r104
	mma_f32_16x16x16bf16 r108, r158, r208, r108
	arrive bsmcnt(15)
	mma_f32_16x16x16bf16 r48, r144, r210, r48
	mma_f32_16x16x16bf16 r52, r146, r210, r52
	mma_f32_16x16x16bf16 r56, r148, r210, r56
	mma_f32_16x16x16bf16 r60, r150, r210, r60
	mma_f32_16x16x16bf16 r112, r152, r210, r112
	mma_f32_16x16x16bf16 r116, r154, r210, r116
	mma_f32_16x16x16bf16 r120, r156, r210, r120
	mma_f32_16x16x16bf16 r124, r158, r210, r124
Ldone20:
	arrive 0
	barrier
	xor_b32 r254, 64, r232
	xor_b32 r250, 64, r239
	xor_b32 r251, 64, r240
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz Lpv21
	bra Ldone21
Lpv21:
	lds_b64 r196, r244, 0x3000
	lds_b64 r198, r244, 0x3200
	lds_b64 r200, r244, 0x3400
	lds_b64 r202, r244, 0x3600
	lds_b64 r204, r244, 0x3800
	lds_b64 r206, r244, 0x3a00
	lds_b64 r208, r244, 0x3c00
	lds_b64 r210, r244, 0x3e00
	arrive bsmcnt(7)
	mma_f32_16x16x16bf16 r0, r160, r196, r0
	mma_f32_16x16x16bf16 r4, r162, r196, r4
	mma_f32_16x16x16bf16 r8, r164, r196, r8
	mma_f32_16x16x16bf16 r12, r166, r196, r12
	mma_f32_16x16x16bf16 r64, r168, r196, r64
	mma_f32_16x16x16bf16 r68, r170, r196, r68
	mma_f32_16x16x16bf16 r72, r172, r196, r72
	mma_f32_16x16x16bf16 r76, r174, r196, r76
	arrive bsmcnt(6)
	mma_f32_16x16x16bf16 r16, r160, r198, r16
	mma_f32_16x16x16bf16 r20, r162, r198, r20
	mma_f32_16x16x16bf16 r24, r164, r198, r24
	mma_f32_16x16x16bf16 r28, r166, r198, r28
	mma_f32_16x16x16bf16 r80, r168, r198, r80
	mma_f32_16x16x16bf16 r84, r170, r198, r84
	mma_f32_16x16x16bf16 r88, r172, r198, r88
	mma_f32_16x16x16bf16 r92, r174, r198, r92
	arrive bsmcnt(5)
	mma_f32_16x16x16bf16 r32, r160, r200, r32
	mma_f32_16x16x16bf16 r36, r162, r200, r36
	mma_f32_16x16x16bf16 r40, r164, r200, r40
	mma_f32_16x16x16bf16 r44, r166, r200, r44
	mma_f32_16x16x16bf16 r96, r168, r200, r96
	mma_f32_16x16x16bf16 r100, r170, r200, r100
	mma_f32_16x16x16bf16 r104, r172, r200, r104
	mma_f32_16x16x16bf16 r108, r174, r200, r108
	arrive bsmcnt(4)
	mma_f32_16x16x16bf16 r48, r160, r202, r48
	mma_f32_16x16x16bf16 r52, r162, r202, r52
	mma_f32_16x16x16bf16 r56, r164, r202, r56
	mma_f32_16x16x16bf16 r60, r166, r202, r60
	mma_f32_16x16x16bf16 r112, r168, r202, r112
	mma_f32_16x16x16bf16 r116, r170, r202, r116
	mma_f32_16x16x16bf16 r120, r172, r202, r120
	mma_f32_16x16x16bf16 r124, r174, r202, r124
	arrive bsmcnt(3)
	mma_f32_16x16x16bf16 r0, r176, r204, r0
	mma_f32_16x16x16bf16 r4, r178, r204, r4
	mma_f32_16x16x16bf16 r8, r180, r204, r8
	mma_f32_16x16x16bf16 r12, r182, r204, r12
	mma_f32_16x16x16bf16 r64, r184, r204, r64
	mma_f32_16x16x16bf16 r68, r186, r204, r68
	mma_f32_16x16x16bf16 r72, r188, r204, r72
	mma_f32_16x16x16bf16 r76, r190, r204, r76
	arrive bsmcnt(2)
	mma_f32_16x16x16bf16 r16, r176, r206, r16
	mma_f32_16x16x16bf16 r20, r178, r206, r20
	mma_f32_16x16x16bf16 r24, r180, r206, r24
	mma_f32_16x16x16bf16 r28, r182, r206, r28
	mma_f32_16x16x16bf16 r80, r184, r206, r80
	mma_f32_16x16x16bf16 r84, r186, r206, r84
	mma_f32_16x16x16bf16 r88, r188, r206, r88
	mma_f32_16x16x16bf16 r92, r190, r206, r92
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r32, r176, r208, r32
	mma_f32_16x16x16bf16 r36, r178, r208, r36
	mma_f32_16x16x16bf16 r40, r180, r208, r40
	mma_f32_16x16x16bf16 r44, r182, r208, r44
	mma_f32_16x16x16bf16 r96, r184, r208, r96
	mma_f32_16x16x16bf16 r100, r186, r208, r100
	mma_f32_16x16x16bf16 r104, r188, r208, r104
	mma_f32_16x16x16bf16 r108, r190, r208, r108
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r48, r176, r210, r48
	mma_f32_16x16x16bf16 r52, r178, r210, r52
	mma_f32_16x16x16bf16 r56, r180, r210, r56
	mma_f32_16x16x16bf16 r60, r182, r210, r60
	mma_f32_16x16x16bf16 r112, r184, r210, r112
	mma_f32_16x16x16bf16 r116, r186, r210, r116
	mma_f32_16x16x16bf16 r120, r188, r210, r120
	mma_f32_16x16x16bf16 r124, r190, r210, r124
Ldone21:
	arrive 0
	barrier
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz LpvPub
	sts_b64 r243, 0x0, r208
	sts_b64 r243, 0x400, r210
	arrive bsmcnt(0)
	bra LdonePub
LpvPub:
LdonePub:
	and_b32 r132, 63, r255
	and_b32 r133, 15, r132
	and_b32 r134, 0x30, r132
	shl_b32 r135, 3, r133
	shl_add_u32 r135, 5, r134, r135
	add_u32 r135, 0x1a000, r135
	shl_b32 r136, 2, r132
	snop 5
	ldg_b32 r137, s48, r136, 0x0
	shl_add_u32 r138, 8, s4, r136
	shl_b32 r139, 2, r133
	arrive bsmcnt(0)
	barrier
	lds_b64 r144, r135, 0x0
	lds_b64 r146, r135, 0x80
	lds_b64 r148, r135, 0x100
	lds_b64 r150, r135, 0x180
	lds_b64 r152, r135, 0x800
	lds_b64 r154, r135, 0x880
	lds_b64 r156, r135, 0x900
	lds_b64 r158, r135, 0x980
	arrive gvmcnt(0)
	mul_f32 r140, 0x3fb8aa3b, r137
	add_u32 r160, 64, r139
	add_u32 r161, 0x80, r139
	add_u32 r162, 0xc0, r139
	arrive bsmcnt(0)
	add_f32 r144, r144, r146
	max_f32 r145, r145, r147
	add_f32 r148, r148, r150
	max_f32 r149, r149, r151
	add_f32 r152, r152, r154
	max_f32 r153, r153, r155
	add_f32 r156, r156, r158
	max_f32 r157, r157, r159
	add_f32 r144, r144, r148
	max_f32 r145, r145, r149
	add_f32 r152, r152, r156
	max_f32 r153, r153, r157
	add_f32 r144, r144, r152
	max_f32 r145, r145, r153
	mul_f32 r147, s6, r145
	sub_f32 r140, r140, r147
	exp_f32 r141, r140
	snop 6
	add_f32 r146, r141, r144
	rcp_f32 r148, r146
	log_f32 r149, r144
	snop 5
	add_f32 r149, r149, r147
	mul_f32 r150, 0x3f317218, r149
	cmp_gt_u32 s54, 64, r255
	snop 5
	sm_bperm_b32 r164, r139, 0x0, r148
	sm_bperm_b32 r165, r160, 0x0, r148
	sm_bperm_b32 r166, r161, 0x0, r148
	sm_bperm_b32 r167, r162, 0x0, r148
	and_xmsk s56, s54
	snop 1
	bra_xmskz Lrest
	stg_b32 s52, r138, 0x0, r150 devc
Lrest:
	sor_b64 xmsk, xmsk, s56
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz LpvPack
	bra LdonePack
LpvPack:
	arrive bsmcnt(0)
	mov_b32 r168, r164
	mov_b32 r169, r164
	mov_b32 r170, r165
	mov_b32 r171, r165
	mov_b32 r172, r166
	mov_b32 r173, r166
	mov_b32 r174, r167
	mov_b32 r175, r167
	pk_fma_f32 r0, r0, r168, s12
	pk_fma_f32 r2, r2, r168, s12
	pk_fma_f32 r4, r4, r168, s12
	pk_fma_f32 r6, r6, r168, s12
	pk_fma_f32 r8, r8, r168, s12
	pk_fma_f32 r10, r10, r168, s12
	pk_fma_f32 r12, r12, r168, s12
	pk_fma_f32 r14, r14, r168, s12
	pk_fma_f32 r16, r16, r170, s12
	pk_fma_f32 r18, r18, r170, s12
	pk_fma_f32 r20, r20, r170, s12
	pk_fma_f32 r22, r22, r170, s12
	pk_fma_f32 r24, r24, r170, s12
	pk_fma_f32 r26, r26, r170, s12
	pk_fma_f32 r28, r28, r170, s12
	pk_fma_f32 r30, r30, r170, s12
	pk_fma_f32 r32, r32, r172, s12
	pk_fma_f32 r34, r34, r172, s12
	pk_fma_f32 r36, r36, r172, s12
	pk_fma_f32 r38, r38, r172, s12
	pk_fma_f32 r40, r40, r172, s12
	pk_fma_f32 r42, r42, r172, s12
	pk_fma_f32 r44, r44, r172, s12
	pk_fma_f32 r46, r46, r172, s12
	pk_fma_f32 r48, r48, r174, s12
	pk_fma_f32 r50, r50, r174, s12
	pk_fma_f32 r52, r52, r174, s12
	pk_fma_f32 r54, r54, r174, s12
	pk_fma_f32 r56, r56, r174, s12
	pk_fma_f32 r58, r58, r174, s12
	pk_fma_f32 r60, r60, r174, s12
	pk_fma_f32 r62, r62, r174, s12
	add_u32 r0, 0x8000, r0
	add_u32 r1, 0x8000, r1
	add_u32 r2, 0x8000, r2
	add_u32 r3, 0x8000, r3
	add_u32 r4, 0x8000, r4
	add_u32 r5, 0x8000, r5
	add_u32 r6, 0x8000, r6
	add_u32 r7, 0x8000, r7
	add_u32 r8, 0x8000, r8
	add_u32 r9, 0x8000, r9
	add_u32 r10, 0x8000, r10
	add_u32 r11, 0x8000, r11
	add_u32 r12, 0x8000, r12
	add_u32 r13, 0x8000, r13
	add_u32 r14, 0x8000, r14
	add_u32 r15, 0x8000, r15
	add_u32 r16, 0x8000, r16
	add_u32 r17, 0x8000, r17
	add_u32 r18, 0x8000, r18
	add_u32 r19, 0x8000, r19
	add_u32 r20, 0x8000, r20
	add_u32 r21, 0x8000, r21
	add_u32 r22, 0x8000, r22
	add_u32 r23, 0x8000, r23
	add_u32 r24, 0x8000, r24
	add_u32 r25, 0x8000, r25
	add_u32 r26, 0x8000, r26
	add_u32 r27, 0x8000, r27
	add_u32 r28, 0x8000, r28
	add_u32 r29, 0x8000, r29
	add_u32 r30, 0x8000, r30
	add_u32 r31, 0x8000, r31
	add_u32 r32, 0x8000, r32
	add_u32 r33, 0x8000, r33
	add_u32 r34, 0x8000, r34
	add_u32 r35, 0x8000, r35
	add_u32 r36, 0x8000, r36
	add_u32 r37, 0x8000, r37
	add_u32 r38, 0x8000, r38
	add_u32 r39, 0x8000, r39
	add_u32 r40, 0x8000, r40
	add_u32 r41, 0x8000, r41
	add_u32 r42, 0x8000, r42
	add_u32 r43, 0x8000, r43
	add_u32 r44, 0x8000, r44
	add_u32 r45, 0x8000, r45
	add_u32 r46, 0x8000, r46
	add_u32 r47, 0x8000, r47
	add_u32 r48, 0x8000, r48
	add_u32 r49, 0x8000, r49
	add_u32 r50, 0x8000, r50
	add_u32 r51, 0x8000, r51
	add_u32 r52, 0x8000, r52
	add_u32 r53, 0x8000, r53
	add_u32 r54, 0x8000, r54
	add_u32 r55, 0x8000, r55
	add_u32 r56, 0x8000, r56
	add_u32 r57, 0x8000, r57
	add_u32 r58, 0x8000, r58
	add_u32 r59, 0x8000, r59
	add_u32 r60, 0x8000, r60
	add_u32 r61, 0x8000, r61
	add_u32 r62, 0x8000, r62
	add_u32 r63, 0x8000, r63
	perm_b32 r192, r0, r1, s10
	perm_b32 r193, r2, r3, s10
	perm_b32 r194, r4, r5, s10
	perm_b32 r195, r6, r7, s10
	perm_b32 r196, r8, r9, s10
	perm_b32 r197, r10, r11, s10
	perm_b32 r198, r12, r13, s10
	perm_b32 r199, r14, r15, s10
	perm_b32 r200, r16, r17, s10
	perm_b32 r201, r18, r19, s10
	perm_b32 r202, r20, r21, s10
	perm_b32 r203, r22, r23, s10
	perm_b32 r204, r24, r25, s10
	perm_b32 r205, r26, r27, s10
	perm_b32 r206, r28, r29, s10
	perm_b32 r207, r30, r31, s10
	perm_b32 r208, r32, r33, s10
	perm_b32 r209, r34, r35, s10
	perm_b32 r210, r36, r37, s10
	perm_b32 r211, r38, r39, s10
	perm_b32 r212, r40, r41, s10
	perm_b32 r213, r42, r43, s10
	perm_b32 r214, r44, r45, s10
	perm_b32 r215, r46, r47, s10
	perm_b32 r216, r48, r49, s10
	perm_b32 r217, r50, r51, s10
	perm_b32 r218, r52, r53, s10
	perm_b32 r219, r54, r55, s10
	perm_b32 r220, r56, r57, s10
	perm_b32 r221, r58, r59, s10
	perm_b32 r222, r60, r61, s10
	perm_b32 r223, r62, r63, s10
	arrive bsmcnt(0)
	mov_b32 r168, r164
	mov_b32 r169, r164
	mov_b32 r170, r165
	mov_b32 r171, r165
	mov_b32 r172, r166
	mov_b32 r173, r166
	mov_b32 r174, r167
	mov_b32 r175, r167
	pk_fma_f32 r64, r64, r168, s12
	pk_fma_f32 r66, r66, r168, s12
	pk_fma_f32 r68, r68, r168, s12
	pk_fma_f32 r70, r70, r168, s12
	pk_fma_f32 r72, r72, r168, s12
	pk_fma_f32 r74, r74, r168, s12
	pk_fma_f32 r76, r76, r168, s12
	pk_fma_f32 r78, r78, r168, s12
	pk_fma_f32 r80, r80, r170, s12
	pk_fma_f32 r82, r82, r170, s12
	pk_fma_f32 r84, r84, r170, s12
	pk_fma_f32 r86, r86, r170, s12
	pk_fma_f32 r88, r88, r170, s12
	pk_fma_f32 r90, r90, r170, s12
	pk_fma_f32 r92, r92, r170, s12
	pk_fma_f32 r94, r94, r170, s12
	pk_fma_f32 r96, r96, r172, s12
	pk_fma_f32 r98, r98, r172, s12
	pk_fma_f32 r100, r100, r172, s12
	pk_fma_f32 r102, r102, r172, s12
	pk_fma_f32 r104, r104, r172, s12
	pk_fma_f32 r106, r106, r172, s12
	pk_fma_f32 r108, r108, r172, s12
	pk_fma_f32 r110, r110, r172, s12
	pk_fma_f32 r112, r112, r174, s12
	pk_fma_f32 r114, r114, r174, s12
	pk_fma_f32 r116, r116, r174, s12
	pk_fma_f32 r118, r118, r174, s12
	pk_fma_f32 r120, r120, r174, s12
	pk_fma_f32 r122, r122, r174, s12
	pk_fma_f32 r124, r124, r174, s12
	pk_fma_f32 r126, r126, r174, s12
	add_u32 r64, 0x8000, r64
	add_u32 r65, 0x8000, r65
	add_u32 r66, 0x8000, r66
	add_u32 r67, 0x8000, r67
	add_u32 r68, 0x8000, r68
	add_u32 r69, 0x8000, r69
	add_u32 r70, 0x8000, r70
	add_u32 r71, 0x8000, r71
	add_u32 r72, 0x8000, r72
	add_u32 r73, 0x8000, r73
	add_u32 r74, 0x8000, r74
	add_u32 r75, 0x8000, r75
	add_u32 r76, 0x8000, r76
	add_u32 r77, 0x8000, r77
	add_u32 r78, 0x8000, r78
	add_u32 r79, 0x8000, r79
	add_u32 r80, 0x8000, r80
	add_u32 r81, 0x8000, r81
	add_u32 r82, 0x8000, r82
	add_u32 r83, 0x8000, r83
	add_u32 r84, 0x8000, r84
	add_u32 r85, 0x8000, r85
	add_u32 r86, 0x8000, r86
	add_u32 r87, 0x8000, r87
	add_u32 r88, 0x8000, r88
	add_u32 r89, 0x8000, r89
	add_u32 r90, 0x8000, r90
	add_u32 r91, 0x8000, r91
	add_u32 r92, 0x8000, r92
	add_u32 r93, 0x8000, r93
	add_u32 r94, 0x8000, r94
	add_u32 r95, 0x8000, r95
	add_u32 r96, 0x8000, r96
	add_u32 r97, 0x8000, r97
	add_u32 r98, 0x8000, r98
	add_u32 r99, 0x8000, r99
	add_u32 r100, 0x8000, r100
	add_u32 r101, 0x8000, r101
	add_u32 r102, 0x8000, r102
	add_u32 r103, 0x8000, r103
	add_u32 r104, 0x8000, r104
	add_u32 r105, 0x8000, r105
	add_u32 r106, 0x8000, r106
	add_u32 r107, 0x8000, r107
	add_u32 r108, 0x8000, r108
	add_u32 r109, 0x8000, r109
	add_u32 r110, 0x8000, r110
	add_u32 r111, 0x8000, r111
	add_u32 r112, 0x8000, r112
	add_u32 r113, 0x8000, r113
	add_u32 r114, 0x8000, r114
	add_u32 r115, 0x8000, r115
	add_u32 r116, 0x8000, r116
	add_u32 r117, 0x8000, r117
	add_u32 r118, 0x8000, r118
	add_u32 r119, 0x8000, r119
	add_u32 r120, 0x8000, r120
	add_u32 r121, 0x8000, r121
	add_u32 r122, 0x8000, r122
	add_u32 r123, 0x8000, r123
	add_u32 r124, 0x8000, r124
	add_u32 r125, 0x8000, r125
	add_u32 r126, 0x8000, r126
	add_u32 r127, 0x8000, r127
	perm_b32 r0, r64, r65, s10
	perm_b32 r1, r66, r67, s10
	perm_b32 r2, r68, r69, s10
	perm_b32 r3, r70, r71, s10
	perm_b32 r4, r72, r73, s10
	perm_b32 r5, r74, r75, s10
	perm_b32 r6, r76, r77, s10
	perm_b32 r7, r78, r79, s10
	perm_b32 r8, r80, r81, s10
	perm_b32 r9, r82, r83, s10
	perm_b32 r10, r84, r85, s10
	perm_b32 r11, r86, r87, s10
	perm_b32 r12, r88, r89, s10
	perm_b32 r13, r90, r91, s10
	perm_b32 r14, r92, r93, s10
	perm_b32 r15, r94, r95, s10
	perm_b32 r16, r96, r97, s10
	perm_b32 r17, r98, r99, s10
	perm_b32 r18, r100, r101, s10
	perm_b32 r19, r102, r103, s10
	perm_b32 r20, r104, r105, s10
	perm_b32 r21, r106, r107, s10
	perm_b32 r22, r108, r109, s10
	perm_b32 r23, r110, r111, s10
	perm_b32 r24, r112, r113, s10
	perm_b32 r25, r114, r115, s10
	perm_b32 r26, r116, r117, s10
	perm_b32 r27, r118, r119, s10
	perm_b32 r28, r120, r121, s10
	perm_b32 r29, r122, r123, s10
	perm_b32 r30, r124, r125, s10
	perm_b32 r31, r126, r127, s10
	add_u32 r168, 0, r249
	shl_b32 r169, 13, r168
	shl_add_u32 r170, 7, r133, r169
	shr_b32 r171, 4, r132
	and_b32 r173, 1, r171
	shl_add_u32 r171, 1, r171, r173
	and_b32 r172, 7, r133
	shl_b32 r172, 1, r172
	xor_b32 r171, r171, r172
	shl_add_u32 r176, 3, r171, r170
	xor_b32 r177, 8, r176
	xor_b32 r178, 64, r176
	xor_b32 r179, 0x48, r176
	shr_b32 r171, 3, r132
	and_b32 r172, 7, r132
	xor_b32 r173, r171, r172
	shl_add_u32 r169, 7, r171, r169
	shl_add_u32 r174, 4, r173, r169
	shl_b32 r169, 7, r168
	shl_add_u32 r169, 10, r171, r169
	shl_add_u32 r169, 4, r172, r169
	shl_add_u32 r180, 16, s4, r169
	add_u32 r181, 0x2000, r180
	add_u32 r182, 0x4000, r180
	add_u32 r183, 0x6000, r180
	add_u32 r184, 0x8000, r180
	add_u32 r185, 0xa000, r180
	add_u32 r186, 0xc000, r180
	add_u32 r187, 0xe000, r180
	sts_b64 r176, 0x0, r192
	sts_b64 r177, 0x0, r194
	sts_b64 r178, 0x0, r196
	sts_b64 r179, 0x0, r198
	sts_b64 r176, 0x800, r200
	sts_b64 r177, 0x800, r202
	sts_b64 r178, 0x800, r204
	sts_b64 r179, 0x800, r206
	sts_b64 r176, 0x1000, r208
	sts_b64 r177, 0x1000, r210
	sts_b64 r178, 0x1000, r212
	sts_b64 r179, 0x1000, r214
	sts_b64 r176, 0x1800, r216
	sts_b64 r177, 0x1800, r218
	sts_b64 r178, 0x1800, r220
	sts_b64 r179, 0x1800, r222
	add_u32 r168, 1, r249
	shl_b32 r169, 13, r168
	shl_add_u32 r170, 7, r133, r169
	shr_b32 r171, 4, r132
	and_b32 r173, 1, r171
	shl_add_u32 r171, 1, r171, r173
	and_b32 r172, 7, r133
	shl_b32 r172, 1, r172
	xor_b32 r171, r171, r172
	shl_add_u32 r176, 3, r171, r170
	xor_b32 r177, 8, r176
	xor_b32 r178, 64, r176
	xor_b32 r179, 0x48, r176
	shr_b32 r171, 3, r132
	and_b32 r172, 7, r132
	xor_b32 r173, r171, r172
	shl_add_u32 r169, 7, r171, r169
	shl_add_u32 r174, 4, r173, r169
	shl_b32 r169, 7, r168
	shl_add_u32 r169, 10, r171, r169
	shl_add_u32 r169, 4, r172, r169
	shl_add_u32 r180, 16, s4, r169
	add_u32 r181, 0x2000, r180
	add_u32 r182, 0x4000, r180
	add_u32 r183, 0x6000, r180
	add_u32 r184, 0x8000, r180
	add_u32 r185, 0xa000, r180
	add_u32 r186, 0xc000, r180
	add_u32 r187, 0xe000, r180
	sts_b64 r176, 0x0, r0
	sts_b64 r177, 0x0, r2
	sts_b64 r178, 0x0, r4
	sts_b64 r179, 0x0, r6
	sts_b64 r176, 0x800, r8
	sts_b64 r177, 0x800, r10
	sts_b64 r178, 0x800, r12
	sts_b64 r179, 0x800, r14
	sts_b64 r176, 0x1000, r16
	sts_b64 r177, 0x1000, r18
	sts_b64 r178, 0x1000, r20
	sts_b64 r179, 0x1000, r22
	sts_b64 r176, 0x1800, r24
	sts_b64 r177, 0x1800, r26
	sts_b64 r178, 0x1800, r28
	sts_b64 r179, 0x1800, r30
LdonePack:
	arrive 0
	barrier
	scmp_eq_u32 0, s32
	snop 5
	bra_smskz LpvStore
	bra LdoneStore
LpvStore:
	add_u32 r168, 0, r249
	shl_b32 r169, 13, r168
	shl_add_u32 r170, 7, r133, r169
	shr_b32 r171, 4, r132
	and_b32 r173, 1, r171
	shl_add_u32 r171, 1, r171, r173
	and_b32 r172, 7, r133
	shl_b32 r172, 1, r172
	xor_b32 r171, r171, r172
	shl_add_u32 r176, 3, r171, r170
	xor_b32 r177, 8, r176
	xor_b32 r178, 64, r176
	xor_b32 r179, 0x48, r176
	shr_b32 r171, 3, r132
	and_b32 r172, 7, r132
	xor_b32 r173, r171, r172
	shl_add_u32 r169, 7, r171, r169
	shl_add_u32 r174, 4, r173, r169
	shl_b32 r169, 7, r168
	shl_add_u32 r169, 10, r171, r169
	shl_add_u32 r169, 4, r172, r169
	shl_add_u32 r180, 16, s4, r169
	add_u32 r181, 0x2000, r180
	add_u32 r182, 0x4000, r180
	add_u32 r183, 0x6000, r180
	add_u32 r184, 0x8000, r180
	add_u32 r185, 0xa000, r180
	add_u32 r186, 0xc000, r180
	add_u32 r187, 0xe000, r180
	lds_b128 r192, r174, 0x0
	lds_b128 r196, r174, 0x400
	lds_b128 r200, r174, 0x800
	lds_b128 r204, r174, 0xc00
	lds_b128 r208, r174, 0x1000
	lds_b128 r212, r174, 0x1400
	lds_b128 r216, r174, 0x1800
	lds_b128 r220, r174, 0x1c00
	arrive bsmcnt(7)
	stg_b128 s2, r180, 0x0, r192 devc
	arrive bsmcnt(6)
	stg_b128 s2, r181, 0x0, r196 devc
	arrive bsmcnt(5)
	stg_b128 s2, r182, 0x0, r200 devc
	arrive bsmcnt(4)
	stg_b128 s2, r183, 0x0, r204 devc
	arrive bsmcnt(3)
	stg_b128 s2, r184, 0x0, r208 devc
	arrive bsmcnt(2)
	stg_b128 s2, r185, 0x0, r212 devc
	arrive bsmcnt(1)
	stg_b128 s2, r186, 0x0, r216 devc
	arrive bsmcnt(0)
	stg_b128 s2, r187, 0x0, r220 devc
	add_u32 r168, 1, r249
	shl_b32 r169, 13, r168
	shl_add_u32 r170, 7, r133, r169
	shr_b32 r171, 4, r132
	and_b32 r173, 1, r171
	shl_add_u32 r171, 1, r171, r173
	and_b32 r172, 7, r133
	shl_b32 r172, 1, r172
	xor_b32 r171, r171, r172
	shl_add_u32 r176, 3, r171, r170
	xor_b32 r177, 8, r176
	xor_b32 r178, 64, r176
	xor_b32 r179, 0x48, r176
	shr_b32 r171, 3, r132
	and_b32 r172, 7, r132
	xor_b32 r173, r171, r172
	shl_add_u32 r169, 7, r171, r169
	shl_add_u32 r174, 4, r173, r169
	shl_b32 r169, 7, r168
	shl_add_u32 r169, 10, r171, r169
	shl_add_u32 r169, 4, r172, r169
	shl_add_u32 r180, 16, s4, r169
	add_u32 r181, 0x2000, r180
	add_u32 r182, 0x4000, r180
	add_u32 r183, 0x6000, r180
	add_u32 r184, 0x8000, r180
	add_u32 r185, 0xa000, r180
	add_u32 r186, 0xc000, r180
	add_u32 r187, 0xe000, r180
	lds_b128 r0, r174, 0x0
	lds_b128 r4, r174, 0x400
	lds_b128 r8, r174, 0x800
	lds_b128 r12, r174, 0xc00
	lds_b128 r16, r174, 0x1000
	lds_b128 r20, r174, 0x1400
	lds_b128 r24, r174, 0x1800
	lds_b128 r28, r174, 0x1c00
	arrive bsmcnt(7)
	stg_b128 s2, r180, 0x0, r0 devc
	arrive bsmcnt(6)
	stg_b128 s2, r181, 0x0, r4 devc
	arrive bsmcnt(5)
	stg_b128 s2, r182, 0x0, r8 devc
	arrive bsmcnt(4)
	stg_b128 s2, r183, 0x0, r12 devc
	arrive bsmcnt(3)
	stg_b128 s2, r184, 0x0, r16 devc
	arrive bsmcnt(2)
	stg_b128 s2, r185, 0x0, r20 devc
	arrive bsmcnt(1)
	stg_b128 s2, r186, 0x0, r24 devc
	arrive bsmcnt(0)
	stg_b128 s2, r187, 0x0, r28 devc
LdoneStore:
	arrive 0
Ladvance:
	arrive 0
	barrier
	mov_b32 r0, r255
	sadd_co_u32 s4, 1, s4
	sadd_co_i32 s16, -1, s16
	scmp_ne_u32 0, s16
	snop 5
	bra_smsks LcheckRow
Lskip:
	endk
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.macahca_kernel _Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams
		.macahca_mtreg_size 32
		.macahca_streg_size 4
		.macahca_priority 0
		.macahca_float_mode 192
		.macahca_privilege 0
		.macahca_debug_mode 0
		.macahca_ieee_mode 1
		.macahca_bulky_mode 0
		.macahca_fp16_overflow_mode 0
		.macahca_perf_on 0
		.macahca_priv_segm_on 0
		.macahca_user_streg_count 4
		.macahca_user_trap_handler_on 0
		.macahca_streg_block_id_x_on 1
		.macahca_streg_block_id_y_on 0
		.macahca_streg_block_id_z_on 0
		.macahca_streg_block_info_on 0
		.macahca_enable_mtreg_thread_id 0
		.macahca_exception_address_watch_on 0
		.macahca_exception_memory_violation_on 0
		.macahca_bsm_size 0
		.macahca_exception_on 0
		.macahca_streg_kernarg_segm_ptr_on 1
		.macahca_streg_dispatch_ptr_on 0
		.macahca_streg_prvt_init_on 0
		.macahca_streg_prvt_segm_size_on 0
		.macahca_unorder_dispatch_on 0
		.macahca_warps_per_dpc 416
		.macahca_blocks_per_ap 16
	.end_macahca_kernel
	.section	.text._Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams,#alloc,#execinstr
	.text
	.fill 4, 8, 0x2320
	.p2align 8
	.section	.text._Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams,#alloc,#execinstr
.Lfunc_end2:
	.size	_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams, .Lfunc_end2-_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams
                                        ; -- End function
	.section	.MetaXGPU.csdata
; Function info:
; codeLenInByte = 16416
; NumMTRegsForWarps/PEU: 252
; NumSTRegsForWarps/PEU: 62
; MaxWarpsPerPEU: 2
	.section	.text._Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams,#alloc,#execinstr
	.protected	_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams ; -- Begin function _Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams
	.globl	_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams
	.p2align	8
	.type	_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams,@function
_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams: ; @_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams
; %bb.0:
	ldu_b64 s10, s0, 0x4
	ldu_b64 s14, s0, 0x1c
	ldu_b64 s16, s0, 0x48
	ldu_b64 s12, s0, 0x70
	ldu_b64 s8, s0, 0x88
	and_b32 r22, 0x3ff, r0
	arrive slcnt(0)
	sashr_i32 s2, 31, s11
	sshr_b32 s2, 26, s2
	sadd_co_i32 s2, s11, s2
	sashr_i32 s2, 6, s2
	cvt_u32tof32 r1, s2
	rcpi_f32 r1, r1
	ssub_co_i32 s3, 0, s2
	mul_f32 r1, 0x4f7ffffe, r1
	cvt_f32tou32 r1, r1
	mul_u32 r2, s3, r1
	mul_hi_u32 r2, r1, r2
	add_u32 r1, r1, r2
	mul_hi_u32 r1, s4, r1
	mul_u32 r2, r1, s2
	sub_u32 r2, s4, r2
	cmp_ge_u32 s6, r2, s2
	sub_u32 r3, r2, s2
	snop 2
	csel_b32 r2, r3, r2, s6
	cmp_ge_u32 cmsk, r2, s2
	add_u32 r2, r1, 1
	csel_b32 r1, r2, r1, s6
	add_u32 r2, r1, 1
	csel_b32 r32, r2, r1, cmsk
	mul_u32 r1, r32, s2
	sub_u32 r1, s4, r1
	shl_b32 r1, 6, r1
	cmp_le_i32 s2, s11, r1
	snop 3
	sand_b64 cmsk, xmsk, s2
	snop 0
	bra_cmsks LBB3_49
; %bb.1:
	ldu_b64 s2, s0, 0x50
	ldu_b128 s20, s0, 0x58
	ldu_b256 s40, s0, 0x28
	smov_b64 s4, 0
	arrive slcnt(0)
	scmp_ne_u64 s2, 0
	snop 0
	bra_smskz LBB3_44
; %bb.2:
	mov_b32 r33, 0
	shl_b64 r2, 2, r32
	add_co_u32 r2, s2, r2
	mov_b32 r0, s3
	addc_co_u32 r3, r0, r3
	rfl_b32 s2, r2
	rfl_b32 s3, r3
	snop 3
	ldu_b32 s2, s2, 0x0
	ldu_b32 s3, s0, 0x68
	sandn_b64 cmsk, xmsk, s4
	snop 0
	bra_cmsks LBB3_4
LBB3_3:
	arrive slcnt(0)
	ldu_b32 s2, s0, 0x18
	mov_b32 r33, 0
LBB3_4:
	add_co_u32 r6, s46, r32
	mov_b32 r4, s47
	addc_co_u32 r7, r4, r33
	mul_u32 r3, r32, s20
	mul_u32 r0, r1, s21
	ldg_u8 r10, r6, 0x0
	shl_b32 r9, 3, r22
	shr_b32 r2, 3, r22
	add_u32 r3, r0, r3
	and_b32 r0, r9, 56
	mul_u32 r4, s21, r2
	mad_i32 r6, r3, 2, s40
	add_u32 r3, r4, r0
	mad_i32 r4, r3, 2, r6
	cmp_gt_u32 s24, 0x100, r22
	shr_b32 r3, 2, r22
	ldg_b128 r34, r4, 0x0 ret0_en
	ldg_b128 r38, r4, 0x80 ret0_en
	ldg_b128 r42, r4, 0x100 ret0_en
	ldg_b128 r46, r4, 0x180 ret0_en
	ldg_b128 r50, r4, 0x200 ret0_en
	ldg_b128 r54, r4, 0x280 ret0_en
	ldg_b128 r58, r4, 0x300 ret0_en
	ldg_b128 r62, r4, 0x380 ret0_en
	shr_b32 r14, 4, r22
	shl_b32 r11, 6, r22
	shl_b32 r7, 4, r22
	mov_b32 r19, 0x100
	mov_b32 r20, 0xffffff00
	and_b32 r21, 0x1c0, r11
	and_b32 r23, r3, 8
	and_b32 r4, r14, 16
	csel_b32 r20, r19, r20, s24
	and_b32 r8, r22, 4
	shl_b32 r24, 2, r14
	or3_b32 r23, r23, r4, r21
	shr_b32 r21, 3, r21
	smov_b32 s20, 0x200
	and_b32 r25, 0xc00, r7
	shl_b32 r5, 6, r2
	cmp_eq_u32 s18, r8, 0
	and_b32 r8, 0x3c0, r11
	and_b32 r27, r24, 4
	and_or_b32 r11, r11, s20, r25
	arrive slcnt(0)
	sadd_co_i32 s4, s2, 15
	xor_b32 r21, r23, r21
	add_u32 r20, r20, r22
	sashr_i32 s21, 31, s4
	or3_b32 r11, r11, r27, r21
	shr_b32 r21, 23, r20
	and_b32 r17, r22, 8
	and_b32 r26, 0x1c0, r5
	shl_b32 r13, 2, r22
	add_u32 r21, r20, r21
	mul_u32 r12, r32, s3
	or_b32 r28, r26, r0
	smov_b32 s3, 0x3fc
	and_b32 r18, r3, 60
	cmp_eq_u32 s6, r17, 0
	sshr_b32 s21, 28, s21
	and_b32 r24, r24, 12
	shr_b32 r26, 3, r26
	and_b32 r21, 0xffffe00, r21
	smov_b32 s5, 0x1e00
	and_xor_b32 r18, r13, s3, r18
	sadd_co_i32 s3, s4, s21
	or3_b32 r23, r4, r24, r8
	xor_b32 r24, r28, r26
	and_or_b32 r9, r9, s5, r24
	sub_u32 r20, r20, r21
	sashr_i32 s3, 4, s3
	shr_b32 r25, 4, r8
	bfe_u32 r6, r22, 4, 2
	and_b32 r15, r13, 60
	and_b32 r16, 0x7fc, r13
	and_b32 r17, 0xc00, r13
	xor_b32 r19, r23, r25
	sadd_co_i32 s4, s3, -1
	shl_add_u32 r9, 1, r9, 0
	shl_b32 r20, 4, r20
	shl_add_u32 r11, 1, r11, 0
	arrive gvmcnt(8)
	and_b32 r10, 1, r10
	cmp_eq_u32 s26, r10, 1
	arrive gvmcnt(7)
	sts_b128 r9, 0x0, r34
	arrive gvmcnt(6)
	sts_b128 r9, 0x2000, r38
	arrive gvmcnt(5)
	sts_b128 r9, 0x4000, r42
	arrive gvmcnt(4)
	sts_b128 r9, 0x6000, r46
	arrive gvmcnt(3)
	sts_b128 r9, 0x8000, r50
	arrive gvmcnt(2)
	sts_b128 r9, 0xa000, r54
	arrive gvmcnt(1)
	sts_b128 r9, 0xc000, r58
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	mov_b32 r10, 0xffffffc0
	csel_b32 r10, 64, r10, s18
	add_u32 r10, r11, r10
	lds_st_b64x2 r34, r11, 0x0, 0x10
	lds_st_b64x2 r38, r11, 0x20, 0x30
	lds_st_b64x2 r42, r11, 0x40, 0x50
	lds_st_b64x2 r46, r10, 0x0, 0x10
	lds_b64 r60, r10, 0xc000
	lds_b64 r58, r11, 0xc000
	lds_st_b64x2 r54, r10, 0x40, 0x50
	lds_st_b64x2 r50, r10, 0x20, 0x30
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	arrive gvmcnt(0)
	sts_b128 r9, 0x0, r62
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	lds_b64 r62, r11, 0x0
	lds_b64 r64, r10, 0x0
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	sashr_i32 s5, 31, s4
	sshr_b32 s5, 25, s5
	sadd_co_i32 s5, s4, s5
	sshl_b32 s5, 4, s5
	sand_b32 s5, 0xfffff800, s5
	add_u32 r9, s5, r13
	add_u32 r10, r9, 4
	cmp_le_i32 s20, r10, s2
	shl_b32 r21, 9, r6
	smov_b64 s18, 0
                                        ; implicit-def: $mtreg_32bit_24
                                        ; implicit-def: $mtreg_64bits_28
	snop 1
	and_xmsk s30, s20
	sxor_b64 s20, xmsk, s30
	bra_xmskz LBB3_6
; %bb.5:
	mad_i32 r10, r12, 4, s44
	mad_i32 r10, r9, 4, r10
	add_co_u32 r28, r10, 12
	smov_b64 s18, xmsk
	ldg_b96 r24, r10, 0x0
	sandn_b64 s30, 0, xmsk
	sor_b64 s18, s30, s18
	addc_co_u32 r29, r11, 0
LBB3_6:                                 ; %Flow569
	or_xmsk s20, s20
	sxor_b64 xmsk, xmsk, s20
	snop 0
	bra_xmskz LBB3_16
; %bb.7:
	cmp_lt_i32 s36, r9, s2
	arrive gvmcnt(0)
	mov_b32 r24, -1
	smov_b64 s34, s18
	mov_b32 r25, r24
	mov_b32 r26, r24
                                        ; implicit-def: $mtreg_64bits_28
	and_xmsk s30, s36
	snop 0
	bra_xmskz LBB3_15
; %bb.8:
	mad_i32 r24, r12, 4, s44
	mad_i32 r24, r9, 4, r24
	or_b32 r10, r9, 1
	cmp_lt_i32 s36, r10, s2
	ldg_b32 r24, r24, 0x0
	mov_b32 r25, -1
	snop 1
	and_xmsk s34, s36
	snop 0
	bra_xmskz LBB3_10
; %bb.9:
	mad_i32 r26, r12, 4, s44
	mad_i32 r10, r10, 4, r26
	snop 1
	ldg_b32 r25, r10, 0x0
LBB3_10:
	sor_b64 xmsk, xmsk, s34
	or_b32 r10, r9, 2
	cmp_lt_i32 s36, r10, s2
	mov_b32 r26, -1
	snop 2
	and_xmsk s34, s36
	snop 0
	bra_xmskz LBB3_12
; %bb.11:
	mad_i32 r26, r12, 4, s44
	mad_i32 r10, r10, 4, r26
	snop 1
	ldg_b32 r26, r10, 0x0
LBB3_12:
	sor_b64 xmsk, xmsk, s34
	or_b32 r10, r9, 3
	cmp_lt_i32 s38, r10, s2
	smov_b64 s36, s18
                                        ; implicit-def: $mtreg_64bits_28
	snop 2
	and_xmsk s34, s38
	snop 0
	bra_xmskz LBB3_14
; %bb.13:
	mad_i32 r28, r12, 4, s44
	smov_b64 s36, xmsk
	sandn_b64 s38, s18, xmsk
	mad_i32 r28, r10, 4, r28
	sor_b64 s36, s38, s36
LBB3_14:                                ; %Flow572
	sor_b64 xmsk, xmsk, s34
	sandn_b64 s34, s18, xmsk
	sand_b64 s36, s36, xmsk
	sor_b64 s34, s34, s36
LBB3_15:                                ; %Flow571
	sor_b64 xmsk, xmsk, s30
	sandn_b64 s18, s18, xmsk
	sand_b64 s30, s34, xmsk
	sor_b64 s18, s18, s30
LBB3_16:                                ; %Flow570
	sor_b64 xmsk, xmsk, s20
	sshl_b32 s5, 4, s4
	mov_b32 r10, -1
	and_xmsk s20, s18
	snop 0
	bra_xmskz LBB3_18
; %bb.17:
	ldg_b32 r10, r28, 0x0
LBB3_18:
	sor_b64 xmsk, xmsk, s20
	cmp_lt_i32 s18, r9, s2
	arrive gvmcnt(0)
	cmp_lt_i32 s20, r10, s10
	cmp_lt_i32 s30, r26, s10
	cmp_lt_i32 s34, r25, s10
	cmp_lt_i32 s36, r24, s10
	shl_add_u32 r11, 2, r16, 0
	sand_b64 s20, s18, s20
	sand_b64 s30, s18, s30
	sand_b64 s34, s18, s34
	sand_b64 s18, s18, s36
	csel_b32 r24, r24, -1, s18
	csel_b32 r27, r10, -1, s20
	csel_b32 r26, r26, -1, s30
	csel_b32 r25, r25, -1, s34
	snop 1
	sts_b128 r11, 0x8000, r24
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	mov_b32 r86, 0
	mov_b32 r87, 0
	add_u32 r24, s5, r14
	shl_b64 r84, 0, r86
	shl_b64 r82, 0, r86
	shl_b64 r80, 0, r86
	shl_b64 r78, 0, r86
	shl_b64 r76, 0, r86
	shl_b64 r74, 0, r86
	shl_b64 r72, 0, r86
	and_xmsk s18, s24
	snop 0
	bra_xmskz LBB3_20
; %bb.19:
	and_b32 r10, 0x7ff, r24
	shl_add_u32 r10, 2, r10, 0
	shl_b32 r26, 1, r15
	mov_b32 r11, 0
	lds_b32 r10, r10, 0x8000
	mov_b32 r9, s43
	add_co_u32 r26, s42, r26
	addc_co_u32 r27, r9, r11
	arrive bsmcnt(0)
	cmp_lt_i32 s20, r10, s10
	max_i32 r9, r10, 0
	snop 2
	csel_b32 r9, r9, 0, s20
	mul_u32 r9, r9, s22
	mad_i32 r10, r9, 2, r26
	snop 1
	ldg_b64 r72, r10, 0x0
	ldg_b64 r74, r10, 0x80
	ldg_b64 r76, r10, 0x100
	ldg_b64 r78, r10, 0x180
	ldg_b64 r80, r10, 0x200
	ldg_b64 r82, r10, 0x280
	ldg_b64 r84, r10, 0x300
	ldg_b64 r86, r10, 0x380
LBB3_20:
	sor_b64 xmsk, xmsk, s18
	and_b32 r9, r3, 12
	or_b32 r23, s5, r9
	and_b32 r10, 0x7fc, r23
	shl_add_u32 r10, 2, r10, 0
	cmp_eq_u64 s20, s16, 0
	mov_b32 r11, 0
	lds_b128 r28, r10, 0x8000
	snop 1
	sand_b64 cmsk, xmsk, s20
	snop 0
	bra_cmsks LBB3_22
; %bb.21:
	and_b32 r10, r3, 48
	and_b32 r11, r22, 15
	mov_b32 r27, 0
	or3_b32 r26, r10, r11, r1
	shl_b64 r10, 2, r26
	mov_b32 r25, s17
	add_co_u32 r10, s16, r10
	addc_co_u32 r11, r25, r11
	snop 1
	ldg_b32 r11, r10, 0x0
LBB3_22:
	ldu_b128 s16, s0, 0x78
	scmp_gt_i32 s2, 0
	snop 0
	bra_smsks LBB3_24
; %bb.23:                               ; %..loopexit_crit_edge
	and_b32 r10, r22, 15
	smov_b64 s0, 0
	bra LBB3_25
LBB3_24:
	smov_b64 s0, -1
                                        ; implicit-def: $mtreg_32bit_10
LBB3_25:                                ; %Flow566
	mov_b32 r27, 0
	mov_b32 r66, 0
	shl_b64 r88, 0, 0
	shl_b64 r90, 0, 0
	shl_b64 r92, 0, 0
	shl_b64 r94, 0, 0
	shl_b64 r96, 0, 0
	shl_b64 r98, 0, 0
	shl_b64 r100, 0, 0
	shl_b64 r102, 0, 0
	shl_b64 r104, 0, 0
	shl_b64 r106, 0, 0
	shl_b64 r108, 0, 0
	shl_b64 r110, 0, 0
	shl_b64 r112, 0, 0
	shl_b64 r114, 0, 0
	shl_b64 r116, 0, 0
	shl_b64 r118, 0, 0
	shl_b64 r120, 0, 0
	shl_b64 r122, 0, 0
	shl_b64 r124, 0, 0
	shl_b64 r126, 0, 0
	shl_b64 r128, 0, 0
	shl_b64 r130, 0, 0
	shl_b64 r132, 0, 0
	shl_b64 r134, 0, 0
	shl_b64 r136, 0, 0
	shl_b64 r138, 0, 0
	shl_b64 r140, 0, 0
	shl_b64 r142, 0, 0
	shl_b64 r144, 0, 0
	shl_b64 r146, 0, 0
	shl_b64 r68, 0, 0
	sandn_b64 cmsk, xmsk, s0
	shl_b64 r70, 0, 0
	bra_cmsks LBB3_46
; %bb.26:
	sand_b32 s0, 0x7f, s4
	cmp_eq_u32 s30, s4, 0
	cmp_lg_u32 s0, s0, 0
	and_b32 r10, r22, 15
	snop 2
	sor_b64 s0, s30, s0
	sand_b64 cmsk, xmsk, s0
	snop 0
	bra_cmsks LBB3_28
; %bb.27:
	mad_i32 r26, r12, 4, s44
	shl_add_u32 r22, 2, r16, 0
	;;#ASMSTART
	barrier
	;;#ASMEND
	sadd_co_i32 s0, s5, -16
	sashr_i32 s1, 31, s0
	sshr_b32 s1, 21, s1
	sadd_co_i32 s0, s0, s1
	sand_b32 s0, 0xfffff800, s0
	add_u32 r25, s0, r13
	mad_i32 r26, r25, 4, r26
	cmp_lt_i32 s0, r25, s2
	snop 0
	ldg_b128 r66, r26, 0x0
	arrive gvmcnt(0)
	cmp_lt_i32 s4, r66, s10
	cmp_lt_i32 s30, r67, s10
	cmp_lt_i32 s34, r68, s10
	cmp_lt_i32 s36, r69, s10
	snop 0
	sand_b64 s4, s0, s4
	sand_b64 s30, s0, s30
	sand_b64 s34, s0, s34
	sand_b64 s0, s0, s36
	csel_b32 r66, r66, -1, s4
	csel_b32 r67, r67, -1, s30
	csel_b32 r68, r68, -1, s34
	csel_b32 r69, r69, -1, s0
	snop 1
	sts_b128 r22, 0x8000, r66
LBB3_28:
	smov_b32 s30, s15
	smov_b32 s31, s15
	and_xmsk s0, s24
	snop 0
	bra_xmskz LBB3_30
; %bb.29:
	shl_add_u32 r22, 1, r18, 0
	arrive gvmcnt(6)
	snop 0
	sts_st_b64x2 r22, 0x0, 0x4, r72, r74
	arrive gvmcnt(4)
	sts_st_b64x2 r22, 0x8, 0xc, r76, r78
	arrive gvmcnt(2)
	sts_st_b64x2 r22, 0x10, 0x14, r80, r82
	arrive gvmcnt(0)
	sts_st_b64x2 r22, 0x18, 0x1c, r84, r86
LBB3_30:
	sor_b64 xmsk, xmsk, s0
	sadd_co_i32 s1, 0xa000, 0
	mov_b32 r22, s1
	smov_b32 s0, 0
	mov_b32 r66, 0
	shl_add_u32 r25, 1, r19, 0
	add_u32 r26, s1, r20
	shl_add_u32 r27, 2, r16, r22
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	add_u32 r22, r24, -16
	mov_b32 r24, 0xffffffe0
	lds_st_b64x2 r88, r25, 0x0, 0x4
	cmp_gt_i32 s34, r29, -1
	add_u32 r29, r23, -16
	and_b32 r23, 0x7ff, r22
	csel_b32 r22, 32, r24, s6
	shl_add_u32 r24, 1, r22, r25
	mov_b32 r67, r66
	mov_b32 r68, r66
	lds_st_b64x2 r92, r24, 0x0, 0x4
	mov_b32 r69, r66
	sadd_co_i32 s1, 0x8000, 0
	cmp_gt_i32 s36, r30, -1
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r66, r88, r34, r66
	mov_b32 r30, s1
	cmp_gt_i32 s4, r28, -1
	shl_add_u32 r23, 2, r23, r30
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r66, r92, r46, r66
	cmp_gt_i32 s38, r31, -1
	lds_b32 r23, r23, 0x0
	mov_b32 r28, 0xff800000
	mma_f32_16x16x16bf16 r66, r90, r36, r66
	lds_st_b64x2 r88, r25, 0x8, 0xc
	sor_b64 s4, s26, s4
	sor_b64 s6, s26, s34
	mma_f32_16x16x16bf16 r66, r94, r48, r66
	lds_st_b64x2 r92, r24, 0x8, 0xc
	sor_b64 s34, s26, s36
	sor_b64 s36, s26, s38
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r66, r88, r38, r66
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r66, r92, r50, r66
	mma_f32_16x16x16bf16 r66, r90, r40, r66
	lds_st_b64x2 r88, r25, 0x10, 0x14
	mma_f32_16x16x16bf16 r66, r94, r52, r66
	lds_st_b64x2 r92, r24, 0x10, 0x14
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r66, r88, r42, r66
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r66, r92, r54, r66
	mma_f32_16x16x16bf16 r66, r90, r44, r66
	lds_st_b64x2 r88, r25, 0x18, 0x1c
	mma_f32_16x16x16bf16 r66, r94, r56, r66
	lds_st_b64x2 r92, r24, 0x18, 0x1c
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r66, r88, r58, r66
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r66, r92, r60, r66
	mma_f32_16x16x16bf16 r66, r90, r62, r66
	mma_f32_16x16x16bf16 r66, r94, r64, r66
	snop 5
	csel_b32 r66, r66, r28, s4
	csel_b32 r67, r67, r28, s6
	csel_b32 r68, r68, r28, s34
	csel_b32 r69, r69, r28, s36
	snop 1
	sts_b128 r27, 0x0, r66
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	and_b32 r24, 0x7fc, r29
	mbcnt_lo_b32 r25, -1, 0
	lds_b128 r88, r26, 0x0
	shl_add_u32 r24, 2, r24, r30
	mbcnt_hi_b32 r25, -1, r25
	xor_b32 r26, r25, 32
	xor_b32 r28, r25, 16
	lds_b128 r148, r24, 0x0
	xor_b32 r24, r25, 48
	cmp_lt_i32 s4, r24, 64
	cmp_lt_i32 s6, r26, 64
	cmp_lt_i32 s34, r28, 64
	arrive bsmcnt(1)
	add_f32 r67, r67, r89
	add_f32 r66, r66, r88
	csel_b32 r24, r24, r25, s4
	csel_b32 r26, r26, r25, s6
	csel_b32 r25, r28, r25, s34
	add_f32 r68, r68, r90
	max_f32 r28, r66, r67
	add_f32 r69, r69, r91
	max_f32 r28, r28, r68
	shl_b32 r24, 2, r24
	max_f32 r28, r28, r69
	shl_b32 r26, 2, r26
	shl_b32 r25, 2, r25
	sm_bperm_b32 r24, r24, 0x0, r28
	sm_bperm_b32 r26, r26, 0x0, r28
	sm_bperm_b32 r25, r25, 0x0, r28
	arrive bsmcnt(2)
	max_f32 r24, r28, r24
	arrive bsmcnt(1)
	max_f32 r24, r24, r26
	arrive bsmcnt(0)
	max_f32 r30, r24, r25
	cmp_eq_f32 s4, 0xff800000, r30
	mov_b32 r27, 0x80000000
	mul_f32 r24, s15, neg(r30)
	smov_b32 s36, 0x3f800000
	smov_b32 s1, s0
	csel_b32 r24, r27, r24, s4
	mov_b32 r25, r24
	pk_fma_f32 r26, r66, s30, r24
	pk_fma_f32 r24, r68, s30, r24
	mov_b32 r70, 0x3f800000
	mov_b32 r71, 0x3f800000
	exp_f32 r26, r26
	exp_f32 r27, r27
	smov_b32 s37, s36
	exp_f32 r24, r24
	exp_f32 r25, r25
	pk_fma_f32 r28, s0, r70, r26
	pk_fma_f32 r28, r28, s36, r24
	add_f32 r66, r28, r29
	and_xmsk s0, s24
	snop 0
	bra_xmskz LBB3_32
; %bb.31:
	shl_b32 r68, 1, r15
	max_i32 r23, r23, 0
	mov_b32 r29, 0
	mov_b32 r28, s43
	add_co_u32 r68, s42, r68
	mul_u32 r23, r23, s22
	addc_co_u32 r69, r28, r29
	mad_i32 r28, r23, 2, r68
	snop 1
	ldg_b64 r72, r28, 0x0
	ldg_b64 r74, r28, 0x80
	ldg_b64 r76, r28, 0x100
	ldg_b64 r78, r28, 0x180
	ldg_b64 r80, r28, 0x200
	ldg_b64 r82, r28, 0x280
	ldg_b64 r84, r28, 0x300
	ldg_b64 r86, r28, 0x380
LBB3_32:
	sor_b64 xmsk, xmsk, s0
	shl_add_u32 r23, 1, r17, 0
	add_u32 r28, r23, r21
	or_b32 r29, r9, 1
	or_b32 r31, r9, 2
	or_b32 r33, r9, 3
	xor_b32 r23, r9, r10
	add_u32 r67, 0x8000, r26
	add_u32 r88, 0x8000, r24
	xor_b32 r24, r29, r10
	add_u32 r89, 0x8000, r25
	xor_b32 r25, r31, r10
	xor_b32 r26, r33, r10
	shl_add_u32 r90, 3, r23, r28
	add_u32 r27, 0x8000, r27
	smov_b32 s4, 0xffff0000
	shr_b32 r29, 16, r67
	shl_add_u32 r33, 3, r24, r28
	shl_add_u32 r67, 3, r25, r28
	shl_add_u32 r28, 3, r26, r28
	shr_b32 r31, 16, r88
	and_or_b32 r152, r27, s4, r29
	add_u32 r27, 0x80, r33
	add_u32 r29, 0x100, r67
	add_u32 r28, 0x180, r28
	and_or_b32 r153, r89, s4, r31
	lds_st_b64x2 r96, r90, 0x0, 0x8
	lds_st_b64x2 r92, r27, 0x0, 0x8
	lds_st_b64x2 r88, r90, 0x10, 0x18
	lds_st_b64x2 r116, r29, 0x10, 0x18
	smov_b32 s0, 0x5040100
	smov_b32 s1, 0x7060302
	shl_b64 r68, 0, 0
	shl_b64 r70, 0, 0
	arrive bsmcnt(2)
	perm_b32 r120, r93, r97, s0
	lds_st_b64x2 r108, r27, 0x10, 0x18
	lds_st_b64x2 r104, r29, 0x0, 0x8
	lds_st_b64x2 r100, r28, 0x0, 0x8
	lds_st_b64x2 r112, r28, 0x10, 0x18
	perm_b32 r122, r93, r97, s1
	perm_b32 r124, r94, r98, s0
	arrive bsmcnt(3)
	perm_b32 r132, r108, r88, s0
	perm_b32 r28, r92, r96, s0
	perm_b32 r134, r108, r88, s1
	arrive bsmcnt(0)
	perm_b32 r133, r112, r116, s0
	perm_b32 r29, r100, r104, s0
	perm_b32 r136, r109, r89, s0
	perm_b32 r138, r109, r89, s1
	perm_b32 r140, r110, r90, s0
	perm_b32 r144, r110, r90, s1
	perm_b32 r154, r111, r91, s0
	perm_b32 r156, r111, r91, s1
	mma_f32_16x16x16bf16 r88, r28, r152, r68
	perm_b32 r96, r92, r96, s1
	perm_b32 r97, r100, r104, s1
	perm_b32 r126, r94, r98, s1
	perm_b32 r128, r95, r99, s0
	perm_b32 r130, r95, r99, s1
	mma_f32_16x16x16bf16 r92, r96, r152, r68
	perm_b32 r121, r101, r105, s0
	perm_b32 r123, r101, r105, s1
	perm_b32 r125, r102, r106, s0
	mma_f32_16x16x16bf16 r96, r120, r152, r68
	perm_b32 r127, r102, r106, s1
	perm_b32 r129, r103, r107, s0
	perm_b32 r131, r103, r107, s1
	mma_f32_16x16x16bf16 r100, r122, r152, r68
	perm_b32 r135, r112, r116, s1
	perm_b32 r137, r113, r117, s0
	perm_b32 r139, r113, r117, s1
	mma_f32_16x16x16bf16 r104, r124, r152, r68
	perm_b32 r141, r114, r118, s0
	perm_b32 r145, r114, r118, s1
	perm_b32 r155, r115, r119, s0
	mma_f32_16x16x16bf16 r108, r126, r152, r68
	perm_b32 r157, r115, r119, s1
	scmp_lt_i32 s2, 17
	mma_f32_16x16x16bf16 r112, r128, r152, r68
	mma_f32_16x16x16bf16 r116, r130, r152, r68
	mma_f32_16x16x16bf16 r120, r132, r152, r68
	mma_f32_16x16x16bf16 r124, r134, r152, r68
	mma_f32_16x16x16bf16 r128, r136, r152, r68
	mma_f32_16x16x16bf16 r132, r138, r152, r68
	mma_f32_16x16x16bf16 r136, r140, r152, r68
	mma_f32_16x16x16bf16 r140, r144, r152, r68
	mma_f32_16x16x16bf16 r144, r154, r152, r68
	mma_f32_16x16x16bf16 r68, r156, r152, r68
	bra_smsks LBB3_45
; %bb.33:
	smov_b32 s1, 0xffffffd0
	sadd_co_i32 s4, s3, -2
	smov_b32 s0, 1
	sshl4_add_u32 s1, s3, s1
	mov_b32 r28, s4
	smov_b32 s3, s0
	.p2align	5
LBB3_34:                                ; =>This Inner Loop Header: Depth=1
	and_b32 r27, 0x7f, r28
	add_co_u32 r29, r28, -1
	cmp_lg_u32 s6, r27, 0
	snop 2
	smov_b64 s4, cmsk
	scmp_ne_u64 s4, 0
	scsel_b64 s4, 0, -1
	sor_b64 s4, s4, s6
	sand_b64 cmsk, xmsk, s4
	snop 0
	bra_cmsks LBB3_36
; %bb.35:                               ;   in Loop: Header=BB3_34 Depth=1
	mad_i32 r152, r12, 4, s44
	shl_add_u32 r27, 2, r16, 0
	;;#ASMSTART
	barrier
	;;#ASMEND
	sashr_i32 s4, 31, s1
	sshr_b32 s4, 21, s4
	sadd_co_i32 s4, s1, s4
	sand_b32 s4, 0xfffff800, s4
	add_u32 r31, s4, r13
	mad_i32 r152, r31, 4, r152
	cmp_lt_i32 s4, r31, s2
	snop 0
	ldg_b128 r152, r152, 0x0
	arrive gvmcnt(0)
	cmp_lt_i32 s6, r152, s10
	cmp_lt_i32 s34, r153, s10
	cmp_lt_i32 s36, r154, s10
	cmp_lt_i32 s38, r155, s10
	snop 0
	sand_b64 s6, s4, s6
	sand_b64 s34, s4, s34
	sand_b64 s36, s4, s36
	sand_b64 s4, s4, s38
	csel_b32 r152, r152, -1, s6
	csel_b32 r153, r153, -1, s34
	csel_b32 r154, r154, -1, s36
	csel_b32 r155, r155, -1, s4
	snop 1
	sts_b128 r27, 0x8000, r152
LBB3_36:                                ;   in Loop: Header=BB3_34 Depth=1
	and_xmsk s4, s24
	snop 0
	bra_xmskz LBB3_38
; %bb.37:                               ;   in Loop: Header=BB3_34 Depth=1
	sshl_b32 s6, 14, s0
	sadd_co_i32 s6, s6, 0
	mov_b32 r27, s6
	shl_add_u32 r27, 1, r18, r27
	arrive gvmcnt(6)
	snop 0
	sts_st_b64x2 r27, 0x0, 0x4, r72, r74
	arrive gvmcnt(4)
	sts_st_b64x2 r27, 0x8, 0xc, r76, r78
	arrive gvmcnt(2)
	sts_st_b64x2 r27, 0x10, 0x14, r80, r82
	arrive gvmcnt(0)
	sts_st_b64x2 r27, 0x18, 0x1c, r84, r86
LBB3_38:                                ;   in Loop: Header=BB3_34 Depth=1
	sor_b64 xmsk, xmsk, s4
	sadd_co_i32 s4, 0xa000, 0
	mov_b32 r27, s4
	shl_add_u32 r27, 2, r16, r27
	add_u32 r33, s4, r20
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	sadd_co_i32 s23, 0x8000, 0
	sshl_b32 s28, 14, s3
	cmp_gt_i32 s6, r149, -1
	mov_b32 r149, s23
	sadd_co_i32 s23, s28, 0
	cmp_gt_i32 s34, r150, -1
	mov_b32 r150, s23
	shl_add_u32 r150, 1, r19, r150
	cmp_gt_i32 s36, r151, -1
	shl_add_u32 r151, 1, r22, r150
	lds_st_b64x2 r156, r150, 0x0, 0x4
	shl_b64 r152, 0, 0
	lds_st_b64x2 r160, r151, 0x0, 0x4
	shl_b64 r154, 0, 0
	add_u32 r31, r14, s1
	and_b32 r31, 0x7ff, r31
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r152, r156, r34, r152
	cmp_gt_i32 s4, r148, -1
	shl_add_u32 r31, 2, r31, r149
	mov_b32 r67, 0xff800000
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r152, r160, r46, r152
	lds_b32 r31, r31, 0x0
	sor_b64 s4, s26, s4
	sor_b64 s6, s26, s6
	mma_f32_16x16x16bf16 r152, r158, r36, r152
	lds_st_b64x2 r156, r150, 0x8, 0xc
	sor_b64 s34, s26, s34
	sor_b64 s36, s26, s36
	mma_f32_16x16x16bf16 r152, r162, r48, r152
	lds_st_b64x2 r160, r151, 0x8, 0xc
	add_u32 r148, r9, s1
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r152, r156, r38, r152
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r152, r160, r50, r152
	mma_f32_16x16x16bf16 r152, r158, r40, r152
	lds_st_b64x2 r156, r150, 0x10, 0x14
	mma_f32_16x16x16bf16 r152, r162, r52, r152
	lds_st_b64x2 r160, r151, 0x10, 0x14
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r152, r156, r42, r152
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r152, r160, r54, r152
	mma_f32_16x16x16bf16 r152, r158, r44, r152
	lds_st_b64x2 r156, r150, 0x18, 0x1c
	mma_f32_16x16x16bf16 r152, r162, r56, r152
	lds_st_b64x2 r160, r151, 0x18, 0x1c
	arrive bsmcnt(1)
	mma_f32_16x16x16bf16 r152, r156, r58, r152
	arrive bsmcnt(0)
	mma_f32_16x16x16bf16 r152, r160, r60, r152
	mma_f32_16x16x16bf16 r152, r158, r62, r152
	mma_f32_16x16x16bf16 r152, r162, r64, r152
	snop 5
	csel_b32 r152, r152, r67, s4
	csel_b32 r153, r153, r67, s6
	csel_b32 r154, r154, r67, s34
	csel_b32 r155, r155, r67, s36
	snop 1
	sts_b128 r27, 0x0, r152
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	lds_b128 r158, r33, 0x0
	and_b32 r27, 0x7fc, r148
	mbcnt_lo_b32 r67, -1, 0
	shl_add_u32 r27, 2, r27, r149
	mbcnt_hi_b32 r67, -1, r67
	xor_b32 r33, r67, 32
	xor_b32 r156, r67, 16
	lds_b128 r148, r27, 0x0
	xor_b32 r27, r67, 48
	cmp_lt_i32 s4, r27, 64
	cmp_lt_i32 s6, r33, 64
	cmp_lt_i32 s34, r156, 64
	arrive bsmcnt(1)
	add_f32 r152, r152, r158
	add_f32 r153, r153, r159
	max_f32 r157, r30, r152
	add_f32 r154, r154, r160
	max_f32 r157, r157, r153
	csel_b32 r33, r33, r67, s6
	csel_b32 r27, r27, r67, s4
	csel_b32 r67, r156, r67, s34
	add_f32 r155, r155, r161
	max_f32 r156, r157, r154
	shl_b32 r27, 2, r27
	max_f32 r156, r156, r155
	shl_b32 r33, 2, r33
	shl_b32 r67, 2, r67
	sm_bperm_b32 r27, r27, 0x0, r156
	sm_bperm_b32 r33, r33, 0x0, r156
	sm_bperm_b32 r67, r67, 0x0, r156
	arrive bsmcnt(2)
	max_f32 r27, r156, r27
	arrive bsmcnt(1)
	max_f32 r27, r27, r33
	arrive bsmcnt(0)
	max_f32 r27, r27, r67
	cmp_eq_f32 s4, 0xff800000, r27
	smov_b32 s7, 0x3f1a36e2
	smov_b32 s6, 0xeb1c432d
	smov_b32 s36, 0
	snop 0
	csel_b32 r33, 0, r27, s4
	sub_f32 r30, r30, r33
	mul_f32 r30, s15, r30
	exp_f32 r156, r30
	snop 0
	sub_f32 r30, 0x3f800000, r156
	cvt_f32tof64 r158, r30
	cmp_ge_f64 s38, r158, s6
	smov_b32 s6, 0x3f800000
	snop 2
	and_xmsk s34, s38
	snop 0
	bra_xmskz LBB3_40
; %bb.39:                               ;   in Loop: Header=BB3_34 Depth=1
	mov_b32 r157, r156
	smov_b32 s37, s36
	mul_f32 r66, r66, r156
	pk_fma_f32 r88, r88, r156, s36
	pk_fma_f32 r90, r90, r156, s36
	pk_fma_f32 r92, r92, r156, s36
	pk_fma_f32 r94, r94, r156, s36
	pk_fma_f32 r96, r96, r156, s36
	pk_fma_f32 r98, r98, r156, s36
	pk_fma_f32 r100, r100, r156, s36
	pk_fma_f32 r102, r102, r156, s36
	pk_fma_f32 r104, r104, r156, s36
	pk_fma_f32 r106, r106, r156, s36
	pk_fma_f32 r108, r108, r156, s36
	pk_fma_f32 r110, r110, r156, s36
	pk_fma_f32 r112, r112, r156, s36
	pk_fma_f32 r114, r114, r156, s36
	pk_fma_f32 r116, r116, r156, s36
	pk_fma_f32 r118, r118, r156, s36
	pk_fma_f32 r120, r120, r156, s36
	pk_fma_f32 r122, r122, r156, s36
	pk_fma_f32 r124, r124, r156, s36
	pk_fma_f32 r126, r126, r156, s36
	pk_fma_f32 r128, r128, r156, s36
	pk_fma_f32 r130, r130, r156, s36
	pk_fma_f32 r132, r132, r156, s36
	pk_fma_f32 r134, r134, r156, s36
	pk_fma_f32 r136, r136, r156, s36
	pk_fma_f32 r138, r138, r156, s36
	pk_fma_f32 r140, r140, r156, s36
	pk_fma_f32 r142, r142, r156, s36
	pk_fma_f32 r144, r144, r156, s36
	pk_fma_f32 r146, r146, r156, s36
	pk_fma_f32 r68, r68, r156, s36
	pk_fma_f32 r70, r70, r156, s36
LBB3_40:                                ;   in Loop: Header=BB3_34 Depth=1
	sor_b64 xmsk, xmsk, s34
	mul_f32 r30, s15, neg(r27)
	mov_b32 r33, 0x80000000
	csel_b32 r156, r33, r30, s4
	mov_b32 r157, r156
	pk_fma_f32 r152, r152, s30, r156
	pk_fma_f32 r156, r154, s30, r156
	exp_f32 r154, r152
	exp_f32 r155, r153
	mov_b32 r67, 0
	smov_b32 s7, s6
	exp_f32 r152, r156
	exp_f32 r153, r157
	pk_fma_f32 r66, r66, s6, r154
	pk_fma_f32 r66, r66, s6, r152
	add_f32 r66, r66, r67
	and_xmsk s4, s24
	snop 0
	bra_xmskz LBB3_42
; %bb.41:                               ;   in Loop: Header=BB3_34 Depth=1
	arrive gvmcnt(7)
	shl_b32 r72, 1, r15
	max_i32 r31, r31, 0
	mov_b32 r33, 0
	mov_b32 r30, s43
	add_co_u32 r72, s42, r72
	mul_u32 r31, r31, s22
	addc_co_u32 r73, r30, r33
	mad_i32 r30, r31, 2, r72
	snop 1
	ldg_b64 r72, r30, 0x0
	ldg_b64 r74, r30, 0x80
	ldg_b64 r76, r30, 0x100
	ldg_b64 r78, r30, 0x180
	ldg_b64 r80, r30, 0x200
	ldg_b64 r82, r30, 0x280
	ldg_b64 r84, r30, 0x300
	ldg_b64 r86, r30, 0x380
LBB3_42:                                ;   in Loop: Header=BB3_34 Depth=1
	sor_b64 xmsk, xmsk, s4
	shl_add_u32 r30, 1, r17, 0
	sxor_b32 s0, s0, 1
	sshl_b32 s4, 13, s3
	add_u32 r30, r30, r21
	mov_b32 r31, s4
	cmp_gt_i32 s34, r28, 0
	add_u32 r33, 0x8000, r154
	add_u32 r152, 0x8000, r152
	shl_add_u32 r28, 1, r31, r30
	shr_b32 r30, 16, r33
	shr_b32 r31, 16, r152
	shl_add_u32 r33, 3, r23, r28
	add_u32 r67, 0x8000, r155
	smov_b32 s6, 0xffff0000
	add_u32 r153, 0x8000, r153
	shl_add_u32 r152, 3, r24, r28
	shl_add_u32 r154, 3, r25, r28
	shl_add_u32 r28, 3, r26, r28
	and_or_b32 r156, r67, s6, r30
	and_or_b32 r157, r153, s6, r31
	add_u32 r30, 0x80, r152
	add_u32 r31, 0x100, r154
	add_u32 r28, 0x180, r28
	lds_st_b64x2 r158, r33, 0x0, 0x8
	lds_st_b64x2 r152, r30, 0x0, 0x8
	lds_st_b64x2 r166, r31, 0x0, 0x8
	lds_st_b64x2 r162, r28, 0x0, 0x8
	smov_b32 s4, 0x5040100
	smov_b32 s5, 0x7060302
	sxor_b32 s3, s3, 1
	arrive bsmcnt(2)
	perm_b32 r186, r153, r159, s5
	sadd_co_i32 s1, s1, -16
	lds_st_b64x2 r174, r33, 0x10, 0x18
	lds_st_b64x2 r170, r30, 0x10, 0x18
	lds_st_b64x2 r182, r31, 0x10, 0x18
	perm_b32 r30, r152, r158, s4
	arrive bsmcnt(3)
	perm_b32 r31, r162, r166, s4
	perm_b32 r152, r152, r158, s5
	perm_b32 r158, r153, r159, s4
	mma_f32_16x16x16bf16 r88, r30, r156, r88
	perm_b32 r153, r162, r166, s5
	perm_b32 r159, r163, r167, s4
	perm_b32 r187, r163, r167, s5
	mma_f32_16x16x16bf16 r92, r152, r156, r92
	perm_b32 r162, r154, r160, s4
	perm_b32 r163, r164, r168, s4
	perm_b32 r154, r154, r160, s5
	mma_f32_16x16x16bf16 r96, r158, r156, r96
	perm_b32 r160, r155, r161, s4
	perm_b32 r166, r155, r161, s5
	perm_b32 r155, r164, r168, s5
	mma_f32_16x16x16bf16 r100, r186, r156, r100
	perm_b32 r161, r165, r169, s4
	lds_st_b64x2 r178, r28, 0x10, 0x18
	perm_b32 r167, r165, r169, s5
	mma_f32_16x16x16bf16 r104, r162, r156, r104
	arrive bsmcnt(2)
	perm_b32 r164, r170, r174, s4
	perm_b32 r168, r170, r174, s5
	perm_b32 r170, r171, r175, s4
	mma_f32_16x16x16bf16 r108, r154, r156, r108
	arrive bsmcnt(0)
	perm_b32 r165, r178, r182, s4
	perm_b32 r169, r178, r182, s5
	perm_b32 r174, r171, r175, s5
	mma_f32_16x16x16bf16 r112, r160, r156, r112
	perm_b32 r171, r179, r183, s4
	perm_b32 r175, r179, r183, s5
	perm_b32 r178, r172, r176, s4
	mma_f32_16x16x16bf16 r116, r166, r156, r116
	perm_b32 r179, r180, r184, s4
	perm_b32 r172, r172, r176, s5
	perm_b32 r176, r173, r177, s4
	mma_f32_16x16x16bf16 r120, r164, r156, r120
	perm_b32 r182, r173, r177, s5
	perm_b32 r173, r180, r184, s5
	perm_b32 r177, r181, r185, s4
	mma_f32_16x16x16bf16 r124, r168, r156, r124
	perm_b32 r183, r181, r185, s5
	sand_b64 cmsk, xmsk, s34
	mma_f32_16x16x16bf16 r128, r170, r156, r128
	mma_f32_16x16x16bf16 r132, r174, r156, r132
	mma_f32_16x16x16bf16 r136, r178, r156, r136
	mma_f32_16x16x16bf16 r140, r172, r156, r140
	mma_f32_16x16x16bf16 r144, r176, r156, r144
	mma_f32_16x16x16bf16 r68, r182, r156, r68
	bra_cmskz LBB3_46
; %bb.43:                               ;   in Loop: Header=BB3_34 Depth=1
	mov_b32 r28, r29
	mov_b32 r30, r27
	bra LBB3_34
LBB3_44:
                                        ; implicit-def: $streg_32bit_2
	ldu_b32 s3, s0, 0x68
	bra LBB3_3
LBB3_45:
	mov_b32 r27, r30
LBB3_46:                                ; %.loopexit
	mbcnt_lo_b32 r13, -1, 0
	mbcnt_hi_b32 r13, -1, r13
	and_b32 r7, 0x3c00, r7
	shl_add_u32 r16, 1, r7, 0
	xor_b32 r7, r13, 48
	cmp_eq_f32 s0, 0xff800000, r27
	cmp_lt_i32 s6, r7, 64
	xor_b32 r17, r13, 32
	xor_b32 r18, r13, 16
	mul_f32 r12, s14, r27
	cmp_lt_i32 s14, r17, 64
	cmp_lt_i32 s22, r18, 64
	csel_b32 r19, 0, r12, s0
	arrive gvmcnt(0)
	sub_f32 r11, r11, r19
	csel_b32 r7, r7, r13, s6
	mul_f32 r11, 0x3fb8aa3b, r11
	csel_b32 r17, r17, r13, s14
	shl_b32 r7, 2, r7
	csel_b32 r13, r18, r13, s22
	mov_b32 r14, 0x80000000
	sm_bperm_b32 r7, r7, 0x0, r66
	exp_f32 r11, r11
	shl_b32 r17, 2, r17
	shl_b32 r13, 2, r13
	csel_b32 r11, r14, r11, s20
	sm_bperm_b32 r14, r17, 0x0, r66
	sm_bperm_b32 r13, r13, 0x0, r66
	arrive bsmcnt(2)
	add_f32 r7, r66, r7
	arrive bsmcnt(1)
	add_f32 r7, r7, r14
	arrive bsmcnt(0)
	add_f32 r7, r7, r13
	add_f32 r11, r11, r7
	cmp_eq_f32 s0, 0, r11
	shl_b32 r8, 1, r8
	shl_or_b32 r6, 5, r6, r8
	mov_b32 r15, 0x3f800000
	rcp_f32 r8, r11
	smov_b64 s4, 0
	csel_b32 r14, r15, r8, s0
	mov_b32 r15, r14
	pk_fma_f32 r22, r90, r14, s4
	pk_fma_f32 r18, r92, r14, s4
	pk_fma_f32 r20, r96, r14, s4
	pk_fma_f32 r36, r108, r14, s4
	add_u32 r6, r16, r6
	pk_fma_f32 r16, r88, r14, s4
	pk_fma_f32 r24, r94, r14, s4
	pk_fma_f32 r26, r98, r14, s4
	pk_fma_f32 r28, r100, r14, s4
	pk_fma_f32 r30, r102, r14, s4
	pk_fma_f32 r34, r104, r14, s4
	pk_fma_f32 r40, r106, r14, s4
	pk_fma_f32 r42, r110, r14, s4
	pk_fma_f32 r38, r112, r14, s4
	pk_fma_f32 r44, r114, r14, s4
	pk_fma_f32 r46, r116, r14, s4
	pk_fma_f32 r48, r118, r14, s4
	pk_fma_f32 r50, r120, r14, s4
	pk_fma_f32 r56, r122, r14, s4
	pk_fma_f32 r52, r124, r14, s4
	pk_fma_f32 r58, r126, r14, s4
	pk_fma_f32 r54, r128, r14, s4
	pk_fma_f32 r60, r130, r14, s4
	pk_fma_f32 r62, r132, r14, s4
	pk_fma_f32 r64, r134, r14, s4
	pk_fma_f32 r66, r136, r14, s4
	pk_fma_f32 r72, r138, r14, s4
	pk_fma_f32 r74, r140, r14, s4
	pk_fma_f32 r78, r144, r14, s4
	pk_fma_f32 r80, r146, r14, s4
	pk_fma_f32 r68, r68, r14, s4
	add_u32 r8, 0x8000, r16
	pk_fma_f32 r82, r70, r14, s4
	add_u32 r13, 0x8000, r20
	add_u32 r23, 0x8000, r23
	add_u32 r70, 0x8000, r80
	add_u32 r16, 0x8000, r19
	add_u32 r19, 0x8000, r22
	add_u32 r20, 0x8000, r24
	add_u32 r22, 0x8000, r30
	add_u32 r24, 0x8000, r25
	add_u32 r25, 0x8000, r27
	add_u32 r27, 0x8000, r34
	add_u32 r34, 0x8000, r39
	add_u32 r30, 0x8000, r46
	add_u32 r46, 0x8000, r54
	add_u32 r54, 0x8000, r60
	add_u32 r60, 0x8000, r66
	add_u32 r66, 0x8000, r79
	add_u32 r39, 0x8000, r48
	add_u32 r48, 0x8000, r51
	add_u32 r51, 0x8000, r63
	add_u32 r63, 0x8000, r68
	add_u32 r68, 0x8000, r72
	add_u32 r72, 0x8000, r73
	pk_fma_f32 r76, r142, r14, s4
	add_u32 r15, 0x8000, r17
	add_u32 r17, 0x8000, r21
	add_u32 r21, 0x8000, r26
	add_u32 r14, 0x8000, r28
	add_u32 r26, 0x8000, r31
	add_u32 r31, 0x8000, r35
	add_u32 r28, 0x8000, r36
	add_u32 r36, 0x8000, r40
	add_u32 r40, 0x8000, r41
	add_u32 r35, 0x8000, r47
	add_u32 r41, 0x8000, r43
	add_u32 r43, 0x8000, r49
	add_u32 r47, 0x8000, r62
	add_u32 r62, 0x8000, r78
	add_u32 r49, 0x8000, r53
	add_u32 r53, 0x8000, r58
	add_u32 r58, 0x8000, r61
	add_u32 r61, 0x8000, r74
	add_u32 r74, 0x8000, r81
	add_u32 r11, 0x8000, r18
	add_u32 r18, 0x8000, r29
	add_u32 r29, 0x8000, r38
	add_u32 r38, 0x8000, r44
	add_u32 r44, 0x8000, r50
	add_u32 r50, 0x8000, r55
	add_u32 r55, 0x8000, r64
	add_u32 r64, 0x8000, r67
	add_u32 r33, 0x8000, r37
	add_u32 r37, 0x8000, r42
	add_u32 r42, 0x8000, r45
	add_u32 r45, 0x8000, r52
	add_u32 r52, 0x8000, r56
	add_u32 r56, 0x8000, r57
	add_u32 r57, 0x8000, r59
	add_u32 r59, 0x8000, r65
	add_u32 r65, 0x8000, r75
	add_u32 r67, 0x8000, r69
	smov_b32 s2, 0xffff0000
	add_u32 r69, 0x8000, r76
	add_u32 r71, 0x8000, r82
	add_u32 r73, 0x8000, r77
	add_u32 r75, 0x8000, r83
	shr_b32 r13, 16, r13
	shr_b32 r15, 16, r15
	shr_b32 r17, 16, r17
	shr_b32 r19, 16, r19
	shr_b32 r21, 16, r21
	shr_b32 r23, 16, r23
	shr_b32 r25, 16, r25
	shr_b32 r27, 16, r27
	shr_b32 r29, 16, r29
	shr_b32 r31, 16, r31
	shr_b32 r34, 16, r34
	shr_b32 r36, 16, r36
	shr_b32 r38, 16, r38
	shr_b32 r40, 16, r40
	shr_b32 r42, 16, r42
	shr_b32 r44, 16, r44
	shr_b32 r46, 16, r46
	shr_b32 r48, 16, r48
	shr_b32 r50, 16, r50
	shr_b32 r52, 16, r52
	shr_b32 r54, 16, r54
	shr_b32 r56, 16, r56
	shr_b32 r58, 16, r58
	shr_b32 r60, 16, r60
	shr_b32 r62, 16, r62
	shr_b32 r64, 16, r64
	shr_b32 r66, 16, r66
	shr_b32 r68, 16, r68
	shr_b32 r70, 16, r70
	shr_b32 r72, 16, r72
	shr_b32 r74, 16, r74
	shr_b32 r8, 16, r8
	and_or_b32 r77, r14, s2, r13
	and_or_b32 r14, r20, s2, r19
	and_or_b32 r19, r30, s2, r29
	and_or_b32 r78, r16, s2, r15
	and_or_b32 r15, r22, s2, r21
	and_or_b32 r16, r24, s2, r23
	and_or_b32 r21, r35, s2, r34
	and_or_b32 r22, r37, s2, r36
	and_or_b32 r23, r39, s2, r38
	and_or_b32 r24, r41, s2, r40
	and_or_b32 r79, r18, s2, r17
	and_or_b32 r17, r26, s2, r25
	and_or_b32 r18, r28, s2, r27
	and_or_b32 r25, r43, s2, r42
	and_or_b32 r26, r45, s2, r44
	and_or_b32 r20, r33, s2, r31
	and_or_b32 r27, r47, s2, r46
	and_or_b32 r28, r49, s2, r48
	and_or_b32 r29, r51, s2, r50
	and_or_b32 r34, r53, s2, r52
	and_or_b32 r35, r55, s2, r54
	and_or_b32 r36, r57, s2, r56
	and_or_b32 r37, r59, s2, r58
	and_or_b32 r38, r61, s2, r60
	and_or_b32 r39, r63, s2, r62
	and_or_b32 r40, r65, s2, r64
	and_or_b32 r41, r67, s2, r66
	and_or_b32 r42, r69, s2, r68
	and_or_b32 r43, r71, s2, r70
	and_or_b32 r44, r73, s2, r72
	and_or_b32 r45, r75, s2, r74
	and_or_b32 r76, r11, s2, r8
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	sts_b128 r6, 0x10, r14
	sts_b128 r6, 0x0, r76
	sts_b128 r6, 0x4000, r18
	sts_b128 r6, 0x4010, r22
	mul_u32 r8, r32, s12
	mul_u32 r11, s13, r2
	or_b32 r5, r0, r5
	add_u32 r0, r11, r0
	shl_add_u32 r5, 1, r5, 0
	sts_b128 r6, 0x8000, r26
	sts_b128 r6, 0x8010, r34
	sts_b128 r6, 0xc000, r38
	sts_b128 r6, 0xc010, r42
	mul_u32 r6, r1, s13
	add_u32 r2, r6, r8
	arrive bsmcnt(0)
	;;#ASMSTART
	barrier
	;;#ASMEND
	and_or_b32 r6, r3, 48, r10
	or_b32 r3, r4, r9
	sub_u32 r4, s11, r1
	lds_b128 r14, r5, 0x0
	lds_b128 r18, r5, 0x2000
	lds_b128 r22, r5, 0x4000
	lds_b128 r26, r5, 0x6000
	cmp_eq_u32 s0, r3, 0
	cmp_lt_i32 s2, r6, r4
	snop 3
	sand_b64 s2, s0, s2
	lds_b128 r42, r5, 0xe000
	lds_b128 r8, r5, 0xc000
	lds_b128 r38, r5, 0xa000
	lds_b128 r34, r5, 0x8000
	and_xmsk s0, s2
	snop 0
	bra_xmskz LBB3_48
; %bb.47:
	mul_u32 r3, r32, s11
	cmp_eq_f32 s2, 0, r7
	log_f32 r4, r7
	mov_b32 r7, 0
	add_u32 r1, r1, r3
	mul_f32 r3, 0x3f317218, r4
	cvt_f32tof64 r30, r12
	shl_b64 r6, 2, r6
	arrive slcnt(0)
	mad_i32 r32, r1, 4, s18
	add_f32 r3, r12, r3
	mad_i32 r12, r1, 4, s8
	mov_b32 r5, 0x7f800000
	add_co_u32 r4, r12, r6
	smov_b32 s5, 0x3ff71547
	smov_b32 s4, 0x652b82fe
	csel_b32 r3, r5, r3, s2
	addc_co_u32 r5, r13, r7
	add_co_u32 r6, r32, r6
	mul_f64 r30, r30, s4
	cvt_f64tof32 r1, r30
	addc_co_u32 r7, r33, r7
	snop 1
	stg_b32 r6, 0x0, r1 devc
	stg_b32 r4, 0x0, r3 devc
LBB3_48:
	sor_b64 xmsk, xmsk, s0
	cmp_eq_u32 s0, 1, 1
	arrive slcnt(0)
	mad_i32 r2, r2, 2, s16
	mad_i32 r0, r0, 2, r2
	arrive bsmcnt(7)
	snop 0
	stg_b128 r0, 0x0, r14 devc pred_reg:s0
	arrive bsmcnt(6)
	stg_b128 r0, 0x80, r18 devc pred_reg:s0
	arrive bsmcnt(5)
	stg_b128 r0, 0x100, r22 devc pred_reg:s0
	arrive bsmcnt(4)
	stg_b128 r0, 0x180, r26 devc pred_reg:s0
	arrive bsmcnt(0)
	stg_b128 r0, 0x200, r34 devc pred_reg:s0
	stg_b128 r0, 0x280, r38 devc pred_reg:s0
	stg_b128 r0, 0x300, r8 devc pred_reg:s0
	stg_b128 r0, 0x380, r42 devc pred_reg:s0
LBB3_49:
	endk
	.section	.rodata,#alloc
	.p2align	6, 0x0
	.macahca_kernel _Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams
		.macahca_mtreg_size 24
		.macahca_streg_size 4
		.macahca_priority 0
		.macahca_float_mode 192
		.macahca_privilege 0
		.macahca_debug_mode 0
		.macahca_ieee_mode 1
		.macahca_bulky_mode 0
		.macahca_fp16_overflow_mode 0
		.macahca_perf_on 0
		.macahca_priv_segm_on 0
		.macahca_user_streg_count 4
		.macahca_user_trap_handler_on 0
		.macahca_streg_block_id_x_on 1
		.macahca_streg_block_id_y_on 0
		.macahca_streg_block_id_z_on 0
		.macahca_streg_block_info_on 0
		.macahca_enable_mtreg_thread_id 0
		.macahca_exception_address_watch_on 0
		.macahca_exception_memory_violation_on 0
		.macahca_bsm_size 0
		.macahca_exception_on 0
		.macahca_streg_kernarg_segm_ptr_on 1
		.macahca_streg_dispatch_ptr_on 0
		.macahca_streg_prvt_init_on 0
		.macahca_streg_prvt_segm_size_on 0
		.macahca_unorder_dispatch_on 0
		.macahca_warps_per_dpc 416
		.macahca_blocks_per_ap 16
	.end_macahca_kernel
	.section	.text._Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams,#alloc,#execinstr
	.text
	.fill 4, 8, 0x2320
	.p2align 8
	.section	.text._Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams,#alloc,#execinstr
.Lfunc_end3:
	.size	_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams, .Lfunc_end3-_Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams
                                        ; -- End function
	.section	.MetaXGPU.csdata
; Function info:
; codeLenInByte = 10632
; NumMTRegsForWarps/PEU: 188
; NumSTRegsForWarps/PEU: 52
; MaxWarpsPerPEU: 2
	.protected	_ZN5flash5smem_E
	.protected	mcDeviceMemoryInfo      ; @mcDeviceMemoryInfo
	.type	mcDeviceMemoryInfo,@object
	.section	.bss,#alloc,#write
	.weak	mcDeviceMemoryInfo
	.p2align	3, 0x0
mcDeviceMemoryInfo:
	.zero	16
	.size	mcDeviceMemoryInfo, 16

	.section	".note.GNU-stack"
	.metaxgpu_metadata
---
macahca.kernels:
  - .args:
      - .arg_name:       v0
        .arg_offset_bytes: 0
        .arg_param_pass: by_value
        .arg_size_bytes: 152
      - .arg_offset_bytes: 152
        .arg_param_pass: hidden_global_offset_x
        .arg_size_bytes: 8
      - .arg_offset_bytes: 160
        .arg_param_pass: hidden_global_offset_y
        .arg_size_bytes: 8
      - .arg_offset_bytes: 168
        .arg_param_pass: hidden_global_offset_z
        .arg_size_bytes: 8
      - .arg_offset_bytes: 176
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 184
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 192
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 200
        .arg_param_pass: hidden_multigrid_sync_arg
        .arg_size_bytes: 8
      - .arg_offset_bytes: 208
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 216
        .arg_param_pass: hidden_gridsync
        .arg_size_bytes: 8
      - .arg_offset_bytes: 224
        .arg_param_pass: hidden_device_runtime_info_addr
        .arg_size_bytes: 8
      - .arg_offset_bytes: 232
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 240
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 248
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 256
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 264
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
    .dcompcapab:     8
    .kd_symbol:      _Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams.kd
    .kernarg_align_bytes: 8
    .kernarg_size_bytes: 232
    .max_block_size: 512
    .mtreg_count:    256
    .name:           _Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb1EEv19SparsePrefillParams
    .private_memory_size: 0
    .share_memory_size: 0
    .streg_count:    64
  - .args:
      - .arg_offset_bytes: 0
        .arg_param_pass: by_value
        .arg_size_bytes: 152
      - .arg_offset_bytes: 152
        .arg_param_pass: hidden_global_offset_x
        .arg_size_bytes: 8
      - .arg_offset_bytes: 160
        .arg_param_pass: hidden_global_offset_y
        .arg_size_bytes: 8
      - .arg_offset_bytes: 168
        .arg_param_pass: hidden_global_offset_z
        .arg_size_bytes: 8
      - .arg_offset_bytes: 176
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 184
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 192
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 200
        .arg_param_pass: hidden_multigrid_sync_arg
        .arg_size_bytes: 8
      - .arg_offset_bytes: 208
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 216
        .arg_param_pass: hidden_gridsync
        .arg_size_bytes: 8
      - .arg_offset_bytes: 224
        .arg_param_pass: hidden_device_runtime_info_addr
        .arg_size_bytes: 8
      - .arg_offset_bytes: 232
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 240
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 248
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 256
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
      - .arg_offset_bytes: 264
        .arg_param_pass: hidden_none
        .arg_size_bytes: 8
    .dcompcapab:     8
    .kd_symbol:      _Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams.kd
    .kernarg_align_bytes: 8
    .kernarg_size_bytes: 232
    .max_block_size: 512
    .mtreg_count:    188
    .name:           _Z29sparse_attn_global_fwd_kernelI23Flash_fwd_kernel_traitsILi512ELi64ELi16ELi8ELb1ELb1EN7mctlass10bfloat16_tELb1ELi512ELi2ELb0EELb0ELb0EEv19SparsePrefillParams
    .private_memory_size: 0
    .share_memory_size: 0
    .streg_count:    52
macahca.version:
  - 1
  - 0
...

	.end_metaxgpu_metadata
