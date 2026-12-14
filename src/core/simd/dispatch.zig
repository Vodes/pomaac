//! Runtime CPU feature detection and SIMD kernel dispatch table.
//!
//! Portable Zig `@Vector` kernels provide the baseline across x86-64 and AArch64.
//! Architecture-specific specializations are added to `KernelTable` only when
//! justified by `zig build bench -Doptimize=ReleaseFast` and assembly inspection.

const std = @import("std");
const builtin = @import("builtin");
const ops = @import("ops.zig");

pub const CpuTier = enum {
    scalar_portable,
    x86_sse2,
    x86_avx2_fma,
    x86_avx512f,
    aarch64_neon,

    pub fn name(self: CpuTier) []const u8 {
        return switch (self) {
            .scalar_portable => "portable-simd",
            .x86_sse2 => "x86_64-sse2",
            .x86_avx2_fma => "x86_64-avx2+fma",
            .x86_avx512f => "x86_64-avx512f",
            .aarch64_neon => "aarch64-neon",
        };
    }
};

pub const CpuFeatures = struct {
    tier: CpuTier,
    sse2: bool = false,
    avx2: bool = false,
    fma: bool = false,
    avx512f: bool = false,
    neon: bool = false,
};

pub const KernelTable = struct {
    features: CpuFeatures,
    mulWindow: *const fn (dst: []f32, src: []const f32, window: []const f32) void,
    dotProduct: *const fn (a: []const f32, b: []const f32) f32,
    complexPower: *const fn (dst_power: []f32, re: []const f32, im: []const f32) void,

    pub fn detect() KernelTable {
        const features = detectCpuFeatures();
        return forFeatures(features);
    }

    pub fn forFeatures(features: CpuFeatures) KernelTable {
        // Portable @Vector kernels compile directly to SSE2/AVX2/NEON depending
        // on target CPU flags; dispatch slots allow dropping in specialized
        // target-feature kernels later without changing callers.
        return .{
            .features = features,
            .mulWindow = &ops.mulWindowVector,
            .dotProduct = &ops.dotProductVector,
            .complexPower = &ops.complexPowerVector,
        };
    }
};

pub fn detectCpuFeatures() CpuFeatures {
    return switch (builtin.cpu.arch) {
        .x86_64 => detectX86_64(),
        .aarch64 => .{
            .tier = .aarch64_neon,
            .neon = true,
        },
        else => .{
            .tier = .scalar_portable,
        },
    };
}

fn detectX86_64() CpuFeatures {
    if (builtin.cpu.arch != .x86_64) unreachable;

    // Query leaf 1 (OSXSAVE + AVX + FMA) and leaf 7 (AVX2 + AVX-512F),
    // verifying OS XCR0 state via XGETBV before claiming AVX/AVX-512 usability.
    const leaf0 = cpuid(0, 0);
    const max_leaf = leaf0.eax;
    if (max_leaf < 1) {
        return .{ .tier = .x86_sse2, .sse2 = true };
    }

    const leaf1 = cpuid(1, 0);
    const has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
    const has_avx = (leaf1.ecx & (1 << 28)) != 0;
    const has_fma = (leaf1.ecx & (1 << 12)) != 0;

    var os_avx = false;
    var os_avx512 = false;
    if (has_osxsave) {
        const xcr0 = xgetbv0();
        os_avx = (xcr0 & 0x6) == 0x6;
        os_avx512 = (xcr0 & 0xE6) == 0xE6;
    }

    var has_avx2 = false;
    var has_avx512f = false;
    if (max_leaf >= 7) {
        const leaf7 = cpuid(7, 0);
        has_avx2 = os_avx and has_avx and ((leaf7.ebx & (1 << 5)) != 0);
        has_avx512f = os_avx512 and has_avx2 and ((leaf7.ebx & (1 << 16)) != 0);
    }

    const usable_fma = os_avx and has_avx and has_fma;
    const tier: CpuTier = if (has_avx512f)
        .x86_avx512f
    else if (has_avx2 and usable_fma)
        .x86_avx2_fma
    else
        .x86_sse2;

    return .{
        .tier = tier,
        .sse2 = true,
        .avx2 = has_avx2,
        .fma = usable_fma,
        .avx512f = has_avx512f,
    };
}

const CpuidResult = struct {
    eax: u32,
    ebx: u32,
    ecx: u32,
    edx: u32,
};

fn cpuid(leaf: u32, subleaf: u32) CpuidResult {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (subleaf),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx, .edx = edx };
}

fn xgetbv0() u64 {
    var eax: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("xgetbv"
        : [eax] "={eax}" (eax),
          [edx] "={edx}" (edx),
        : [xcr] "{ecx}" (@as(u32, 0)),
    );
    return (@as(u64, edx) << 32) | @as(u64, eax);
}

test "runtime CPU detection produces a valid KernelTable" {
    const kernels = KernelTable.detect();
    try std.testing.expect(kernels.features.tier.name().len > 0);
}
