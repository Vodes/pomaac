const std = @import("std");
const builtin = @import("builtin");
const deps = @import("build/deps.zig");
const compat_build = @import("build/compat.zig");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const strip = b.option(
        bool,
        "strip",
        "Strip debug symbols from compiled libraries and executables",
    );
    const build_compat = b.option(
        bool,
        "compat",
        "Build slim CoreFoundation/CoreAudioToolbox compatibility DLLs for qaac (default: true on Windows)",
    ) orelse (target.result.os.tag == .windows);

    // On x86_64 builds without compile-time AVX2+FMA (e.g. portable `-Dcpu=baseline`),
    // optionally bundle a separately compiled `x86_64_v3` encoder object and dispatch
    // at runtime via CPUID + XGETBV.
    const can_dispatch_v3 = target.result.cpu.arch == .x86_64 and
        !(std.Target.x86.featureSetHas(target.result.cpu.features, .avx2) and
            std.Target.x86.featureSetHas(target.result.cpu.features, .fma));
    const runtime_dispatch = b.option(
        bool,
        "runtime-dispatch",
        "Bundle runtime-dispatched x86_64_v3 (AVX2+FMA) encoder backend on non-AVX2 x86_64 targets (default: true)",
    ) orelse true;
    const enable_v3_dispatch = runtime_dispatch and can_dispatch_v3;

    // -------------------------------------------------------------------------
    // 1. Core library: libpomaac (Zig module + C ABI static/shared libraries)
    // -------------------------------------------------------------------------
    const pffft_lib = deps.pffft.build(b, target, optimize);
    const core_options = b.addOptions();
    core_options.addOption(bool, "v3_dispatch", enable_v3_dispatch);
    core_options.addOption(bool, "v3_export", false);

    const v3_obj: ?*std.Build.Step.Compile = if (enable_v3_dispatch) blk: {
        var v3_query = target.query;
        v3_query.cpu_arch = .x86_64;
        v3_query.cpu_model = .{ .explicit = &std.Target.x86.cpu.x86_64_v3 };
        v3_query.cpu_features_add = .empty;
        v3_query.cpu_features_sub = .empty;
        const v3_target = b.resolveTargetQuery(v3_query);

        const v3_options = b.addOptions();
        v3_options.addOption(bool, "v3_dispatch", false);
        v3_options.addOption(bool, "v3_export", true);

        const v3_mod = b.createModule(.{
            .root_source_file = b.path("src/core/dispatch.zig"),
            .target = v3_target,
            .optimize = optimize,
            .strip = strip,
            .link_libc = true,
            .pic = if (target.result.os.tag != .windows) true else null,
        });
        v3_mod.addOptions("build_options", v3_options);
        break :blk b.addObject(.{
            .name = "pomaac_v3",
            .root_module = v3_mod,
        });
    } else null;

    const libpomaac_mod = b.addModule("libpomaac", .{
        .root_source_file = b.path("src/core/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });
    libpomaac_mod.addOptions("build_options", core_options);
    libpomaac_mod.linkLibrary(pffft_lib);
    if (v3_obj) |obj| libpomaac_mod.addObject(obj);

    const c_api_static_mod = b.createModule(.{
        .root_source_file = b.path("src/core/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "libpomaac", .module = libpomaac_mod },
        },
    });

    const libpomaac_static = b.addLibrary(.{
        .linkage = .static,
        .name = "pomaac",
        .root_module = c_api_static_mod,
    });
    libpomaac_static.bundle_compiler_rt = true;

    const c_api_shared_mod = b.createModule(.{
        .root_source_file = b.path("src/core/c_api.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "libpomaac", .module = libpomaac_mod },
        },
    });

    // Setting `.version` on POSIX shared libraries causes Zig to create soname
    // symlinks (`.so` -> `.so.0` -> `.so.0.1.0`), which fails without Developer
    // Mode when cross-compiling from a Windows host.
    const shared_version: ?std.SemanticVersion = if (builtin.os.tag == .windows and target.result.os.tag != .windows)
        null
    else
        .{ .major = 0, .minor = 1, .patch = 0 };

    const libpomaac_shared = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "pomaac",
        .version = shared_version,
        .root_module = c_api_shared_mod,
    });

    const install_lib_static = b.addInstallArtifact(libpomaac_static, .{});
    const install_lib_shared = b.addInstallArtifact(libpomaac_shared, .{});
    const install_header = b.addInstallHeaderFile(b.path("include/pomaac.h"), "pomaac.h");

    const lib_step = b.step("lib", "Build libpomaac static & shared C ABI libraries and install pomaac.h");
    lib_step.dependOn(&install_lib_static.step);
    lib_step.dependOn(&install_lib_shared.step);
    lib_step.dependOn(&install_header.step);

    b.getInstallStep().dependOn(&install_lib_static.step);
    b.getInstallStep().dependOn(&install_header.step);

    // -------------------------------------------------------------------------
    // 2. Media layer & native `pomaac` CLI (lazy dependencies)
    // -------------------------------------------------------------------------
    const cli_step = b.step("cli", "Build self-contained static pomaac CLI executable");
    const test_step = b.step("test", "Run unit, dependency, C ABI, and compat tests");

    const core_tests = b.addTest(.{
        .name = "libpomaac-tests",
        .root_module = libpomaac_mod,
    });
    test_step.dependOn(&b.addRunArtifact(core_tests).step);

    const c_api_tests = b.addTest(.{
        .name = "pomaac-c-api-tests",
        .root_module = c_api_static_mod,
    });
    test_step.dependOn(&b.addRunArtifact(c_api_tests).step);

    // Standalone C99 ABI smoke test compiling & linking include/pomaac.h
    const c_abi_smoke_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    c_abi_smoke_mod.addIncludePath(b.path("include"));
    c_abi_smoke_mod.addCSourceFile(.{
        .file = b.path("tests/c_abi_smoke.c"),
        .flags = &.{ "-std=c99", "-Wall", "-Wextra", "-Werror" },
    });
    c_abi_smoke_mod.linkLibrary(libpomaac_static);
    const c_abi_smoke_exe = b.addExecutable(.{
        .name = "c_abi_smoke",
        .root_module = c_abi_smoke_mod,
    });
    test_step.dependOn(&b.addRunArtifact(c_abi_smoke_exe).step);

    const maybe_resample_mod: ?*std.Build.Module = if (deps.r8brain.build(b, target, optimize)) |r8brain_lib| blk: {
        const mod = b.createModule(.{
            .root_source_file = b.path("src/resample/resampler.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
        });
        mod.linkLibrary(r8brain_lib);
        break :blk mod;
    } else null;

    if (maybe_resample_mod) |resample_mod| {
        const resample_tests = b.addTest(.{ .name = "resample-tests", .root_module = resample_mod });
        test_step.dependOn(&b.addRunArtifact(resample_tests).step);

        if (deps.buildMedia(b, target, optimize)) |media| {
            const meta_mod = b.createModule(.{
                .root_source_file = b.path("src/meta/tags.zig"),
                .target = target,
                .optimize = optimize,
            });

            const io_mod = b.createModule(.{
                .root_source_file = b.path("src/io/root.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "meta", .module = meta_mod },
                    .{ .name = "c_dr_wav", .module = media.c_dr_wav },
                    .{ .name = "c_flac", .module = media.c_flac },
                },
            });

            const mux_mod = b.createModule(.{
                .root_source_file = b.path("src/mux/root.zig"),
                .target = target,
                .optimize = optimize,
                .link_libc = true,
                .imports = &.{
                    .{ .name = "libpomaac", .module = libpomaac_mod },
                    .{ .name = "meta", .module = meta_mod },
                    .{ .name = "c_lsmash", .module = media.c_lsmash },
                },
            });

            const clap_dep = b.lazyDependency("clap", .{
                .target = target,
                .optimize = optimize,
            });

            if (clap_dep) |clap| {
                const cli_mod = b.createModule(.{
                    .root_source_file = b.path("src/cli/main.zig"),
                    .target = target,
                    .optimize = optimize,
                    .strip = strip,
                    .link_libc = true,
                    .imports = &.{
                        .{ .name = "clap", .module = clap.module("clap") },
                        .{ .name = "libpomaac", .module = libpomaac_mod },
                        .{ .name = "io", .module = io_mod },
                        .{ .name = "resample", .module = resample_mod },
                        .{ .name = "mux", .module = mux_mod },
                        .{ .name = "meta", .module = meta_mod },
                    },
                });

                const cli_linkage: std.builtin.LinkMode = if ((target.result.os.tag == .linux and target.result.abi.isGnu()) or
                    target.result.os.tag.isDarwin())
                    .dynamic
                else
                    .static;
                const cli_exe = b.addExecutable(.{
                    .name = "pomaac",
                    .linkage = cli_linkage,
                    .root_module = cli_mod,
                });
                const install_cli = b.addInstallArtifact(cli_exe, .{});
                cli_step.dependOn(&install_cli.step);
                b.getInstallStep().dependOn(&install_cli.step);

                const run_cli = b.addRunArtifact(cli_exe);
                run_cli.step.dependOn(&install_cli.step);
                run_cli.addPassthruArgs();
                const run_step = b.step("run", "Run the pomaac CLI");
                run_step.dependOn(&run_cli.step);

                const cli_tests = b.addTest(.{ .name = "cli-tests", .root_module = cli_mod });
                test_step.dependOn(&b.addRunArtifact(cli_tests).step);
            }

            // Media unit tests
            const meta_tests = b.addTest(.{ .name = "meta-tests", .root_module = meta_mod });
            const io_tests = b.addTest(.{ .name = "io-tests", .root_module = io_mod });
            const mux_tests = b.addTest(.{ .name = "mux-tests", .root_module = mux_mod });

            test_step.dependOn(&b.addRunArtifact(meta_tests).step);
            test_step.dependOn(&b.addRunArtifact(io_tests).step);
            test_step.dependOn(&b.addRunArtifact(mux_tests).step);
        }
    }

    // -------------------------------------------------------------------------
    // 3. Slim CoreFoundation / CoreAudioToolbox compatibility DLLs for qaac
    // -------------------------------------------------------------------------
    const compat_step = b.step("compat", "Build slim CoreFoundation & CoreAudioToolbox shared libraries");
    if (maybe_resample_mod) |resample_mod| {
        const compat = compat_build.build(b, target, optimize, strip, libpomaac_mod, resample_mod);
        const install_cf = b.addInstallArtifact(compat.cf_dll, .{});
        const install_at = b.addInstallArtifact(compat.at_dll, .{});
        compat_step.dependOn(&install_cf.step);
        compat_step.dependOn(&install_at.step);

        if (build_compat) {
            b.getInstallStep().dependOn(&install_cf.step);
            b.getInstallStep().dependOn(&install_at.step);
        }

        const cf_tests = b.addTest(.{ .name = "compat-cf-tests", .root_module = compat.cf_mod });
        const at_tests = b.addTest(.{ .name = "compat-at-tests", .root_module = compat.at_mod });
        test_step.dependOn(&b.addRunArtifact(cf_tests).step);
        test_step.dependOn(&b.addRunArtifact(at_tests).step);
    }

    // -------------------------------------------------------------------------
    // 4. Benchmarks
    // -------------------------------------------------------------------------
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("bench/main.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "libpomaac", .module = libpomaac_mod },
        },
    });
    const bench_exe = b.addExecutable(.{
        .name = "pomaac-bench",
        .root_module = bench_mod,
    });
    const run_bench = b.addRunArtifact(bench_exe);
    run_bench.addPassthruArgs();
    const bench_step = b.step("bench", "Build and run DSP microbenchmarks");
    bench_step.dependOn(&run_bench.step);

    // -------------------------------------------------------------------------
    // 5. Formatting check (`zig fmt --check`)
    // -------------------------------------------------------------------------
    const fmt_paths: []const std.Build.LazyPath = &.{
        b.path("build.zig"),
        b.path("build.zig.zon"),
        b.path("build"),
        b.path("src"),
        b.path("bench"),
    };
    const fmt_check = b.addFmt(.{
        .paths = fmt_paths,
        .check = true,
    });
    const fmt_check_step = b.step("fmt-check", "Verify Zig source formatting with zig fmt --check");
    fmt_check_step.dependOn(&fmt_check.step);

    const fmt_fix = b.addFmt(.{
        .paths = fmt_paths,
        .check = false,
    });
    const fmt_step = b.step("fmt", "Format Zig source files in place with zig fmt");
    fmt_step.dependOn(&fmt_fix.step);
}
