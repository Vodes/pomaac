const std = @import("std");

pub fn build(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
) ?*std.Build.Step.Compile {
    const dep = b.lazyDependency("flac", .{}) orelse return null;

    const os = target.result.os.tag;
    const arch = target.result.cpu.arch;
    const is_big_endian = target.result.cpu.arch.endian() == .big;
    const is_x86 = arch == .x86 or arch == .x86_64;
    const is_arm64 = arch == .aarch64 or arch == .aarch64_be;
    const is_windows = os == .windows;
    const is_64bit = target.result.ptrBitWidth() == 64;

    const config_h = b.addConfigHeader(.{
        .style = .{ .cmake = dep.path("config.cmake.h.in") },
        .include_path = "config.h",
    }, .{
        .AC_APPLE_UNIVERSAL_BUILD = null,
        .CPU_IS_BIG_ENDIAN = @as(i64, if (is_big_endian) 1 else 0),
        .FLAC__CPU_ARM64 = if (is_arm64) @as(i64, 1) else null,
        .ENABLE_64_BIT_WORDS = @as(i64, if (is_64bit) 1 else 0),
        .FLAC__ALIGN_MALLOC_DATA = @as(i64, 1),
        .FLAC__HAS_DOCBOOK_TO_MAN = null,
        .OGG_FOUND = @as(i64, 0),
        .FLAC__HAS_X86INTRIN = @as(i64, if (is_x86) 1 else 0),
        .FLAC__HAS_NEONINTRIN = @as(i64, if (is_arm64) 1 else 0),
        .FLAC__HAS_A64NEONINTRIN = @as(i64, if (is_arm64) 1 else 0),
        .FLAC__SYS_DARWIN = if (os == .macos) @as(i64, 1) else null,
        .FLAC__SYS_LINUX = if (os == .linux) @as(i64, 1) else null,
        .WITH_AVX = if (is_x86) @as(i64, 1) else null,
        .GIT_COMMIT_DATE = null,
        .GIT_COMMIT_HASH = null,
        .GIT_COMMIT_TAG = null,
        .HAVE_BSWAP16 = @as(i64, 1),
        .HAVE_BSWAP32 = @as(i64, 1),
        .HAVE_BYTESWAP_H = if (os == .linux) @as(i64, 1) else null,
        .HAVE_CLOCK_GETTIME = if (!is_windows) @as(i64, 1) else null,
        .HAVE_CPUID_H = if (is_x86) @as(i64, 1) else null,
        .HAVE_FSEEKO = if (!is_windows) @as(i64, 1) else null,
        .HAVE_GETOPT_LONG = null,
        .HAVE_ICONV = null,
        .HAVE_INTTYPES_H = @as(i64, 1),
        .HAVE_LANGINFO_CODESET = null,
        .HAVE_LROUND = @as(i64, 1),
        .HAVE_MEMORY_H = @as(i64, 1),
        .HAVE_PTHREAD = null,
        .HAVE_STDINT_H = @as(i64, 1),
        .HAVE_STDLIB_H = @as(i64, 1),
        .HAVE_STRING_H = @as(i64, 1),
        .HAVE_SYS_IOCTL_H = null,
        .HAVE_SYS_PARAM_H = if (!is_windows) @as(i64, 1) else null,
        .HAVE_SYS_STAT_H = @as(i64, 1),
        .HAVE_SYS_TIME_H = if (!is_windows) @as(i64, 1) else null,
        .HAVE_SYS_TYPES_H = @as(i64, 1),
        .HAVE_TERMIOS_H = null,
        .HAVE_TYPEOF = @as(i64, 1),
        .HAVE_UNISTD_H = if (!is_windows) @as(i64, 1) else null,
        .HAVE_X86INTRIN_H = if (is_x86) @as(i64, 1) else null,
        .ICONV_CONST = null,
        .NDEBUG = if (optimize != .debug) @as(i64, 1) else null,
        .PACKAGE = "flac",
        .PACKAGE_BUGREPORT = "",
        .PACKAGE_NAME = "flac",
        .PACKAGE_STRING = "flac 1.5.0",
        .PACKAGE_TARNAME = "flac",
        .PACKAGE_URL = "",
        .PROJECT_VERSION = "1.5.0",
        .SIZEOF_OFF_T = @as(i64, 8),
        .SIZEOF_VOIDP = @as(i64, target.result.ptrBitWidth() / 8),
        .DODEFINE_XOPEN_SOURCE = null,
        .DODEFINE_EXTENSIONS = null,
        ._LARGE_FILES = null,
        ._MINIX = null,
        ._POSIX_1_SOURCE = null,
        ._POSIX_SOURCE = null,
        .typeof = null,
    });

    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    mod.addConfigHeader(config_h);
    mod.addIncludePath(dep.path("include"));
    mod.addIncludePath(dep.path("src/libFLAC/include"));

    const flags: []const []const u8 = &.{
        "-std=c99",
        "-DHAVE_CONFIG_H",
        "-DFLAC__NO_DLL",
        "-D_USE_MATH_DEFINES",
    };

    // Only BSD-3-Clause libFLAC library sources (never GPL CLI tools).
    mod.addCSourceFiles(.{
        .root = dep.path("src/libFLAC"),
        .files = &.{
            "bitmath.c",
            "bitreader.c",
            "bitwriter.c",
            "cpu.c",
            "crc.c",
            "fixed.c",
            "float.c",
            "format.c",
            "lpc.c",
            "md5.c",
            "memory.c",
            "metadata_iterators.c",
            "metadata_object.c",
            "stream_decoder.c",
            "window.c",
        },
        .flags = flags,
    });

    if (is_x86) {
        mod.addCSourceFiles(.{
            .root = dep.path("src/libFLAC"),
            .files = &.{
                "fixed_intrin_sse2.c",
                "fixed_intrin_ssse3.c",
                "fixed_intrin_sse42.c",
                "fixed_intrin_avx2.c",
                "lpc_intrin_sse2.c",
                "lpc_intrin_sse41.c",
                "lpc_intrin_avx2.c",
                "lpc_intrin_fma.c",
            },
            .flags = flags,
        });
    } else if (is_arm64) {
        mod.addCSourceFiles(.{
            .root = dep.path("src/libFLAC"),
            .files = &.{
                "lpc_intrin_neon.c",
            },
            .flags = flags,
        });
    }

    if (is_windows) {
        mod.addCSourceFiles(.{
            .root = dep.path("src/share/win_utf8_io"),
            .files = &.{"win_utf8_io.c"},
            .flags = flags,
        });
    }

    if (os == .linux) {
        mod.linkSystemLibrary("m", .{});
    }

    return b.addLibrary(.{
        .linkage = .static,
        .name = "FLAC",
        .root_module = mod,
    });
}
