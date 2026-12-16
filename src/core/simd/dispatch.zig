//! Runtime CPU feature detection for diagnostic reporting and SIMD tier selection.

const std = @import("std");
const builtin = @import("builtin");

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
    x86_64_v3: bool = false,
    neon: bool = false,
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

    // Query leaf 1 (CMOV/SSE/SSE2/SSE3..SSE4.2/FMA/CX16/MOVBE/POPCNT/XSAVE/OSXSAVE/AVX/F16C),
    // leaf 7 (BMI1/AVX2/BMI2/AVX-512F), and extended leaf 0x80000001 (LAHF_LM/LZCNT),
    // verifying OS XCR0 state via XGETBV before claiming AVX/AVX-512 usability.
    const leaf0 = cpuid(0, 0);
    const max_leaf = leaf0.eax;
    if (max_leaf < 1) {
        return .{ .tier = .x86_sse2, .sse2 = true };
    }

    const leaf1 = cpuid(1, 0);
    const has_sse3 = (leaf1.ecx & (1 << 0)) != 0;
    const has_ssse3 = (leaf1.ecx & (1 << 9)) != 0;
    const has_fma = (leaf1.ecx & (1 << 12)) != 0;
    const has_cx16 = (leaf1.ecx & (1 << 13)) != 0;
    const has_sse41 = (leaf1.ecx & (1 << 19)) != 0;
    const has_sse42 = (leaf1.ecx & (1 << 20)) != 0;
    const has_movbe = (leaf1.ecx & (1 << 22)) != 0;
    const has_popcnt = (leaf1.ecx & (1 << 23)) != 0;
    const has_xsave = (leaf1.ecx & (1 << 26)) != 0;
    const has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
    const has_avx = (leaf1.ecx & (1 << 28)) != 0;
    const has_f16c = (leaf1.ecx & (1 << 29)) != 0;
    const has_cmov_sse2 = (leaf1.edx & ((1 << 15) | (1 << 25) | (1 << 26))) == ((1 << 15) | (1 << 25) | (1 << 26));

    var os_avx = false;
    var os_avx512 = false;
    if (has_xsave and has_osxsave) {
        const xcr0 = xgetbv0();
        os_avx = (xcr0 & 0x6) == 0x6;
        os_avx512 = (xcr0 & 0xE6) == 0xE6;
    }

    var has_bmi1 = false;
    var has_avx2 = false;
    var has_bmi2 = false;
    var has_avx512f = false;
    if (max_leaf >= 7) {
        const leaf7 = cpuid(7, 0);
        has_bmi1 = (leaf7.ebx & (1 << 3)) != 0;
        has_avx2 = os_avx and has_avx and ((leaf7.ebx & (1 << 5)) != 0);
        has_bmi2 = (leaf7.ebx & (1 << 8)) != 0;
        has_avx512f = os_avx512 and has_avx2 and ((leaf7.ebx & (1 << 16)) != 0);
    }

    const ext_max = cpuid(0x8000_0000, 0).eax;
    var has_lahf_lm = false;
    var has_lzcnt = false;
    if (ext_max >= 0x8000_0001) {
        const ext1 = cpuid(0x8000_0001, 0);
        has_lahf_lm = (ext1.ecx & (1 << 0)) != 0;
        has_lzcnt = (ext1.ecx & (1 << 5)) != 0;
    }

    const usable_fma = os_avx and has_avx and has_fma;
    const has_v3 = has_cmov_sse2 and has_sse3 and has_ssse3 and has_cx16 and
        has_sse41 and has_sse42 and has_popcnt and has_movbe and has_xsave and
        has_f16c and has_bmi1 and has_bmi2 and has_lahf_lm and has_lzcnt and
        has_avx2 and usable_fma;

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
        .x86_64_v3 = has_v3,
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

test "runtime CPU detection produces valid features" {
    const features = detectCpuFeatures();
    try std.testing.expect(features.tier.name().len > 0);
}
