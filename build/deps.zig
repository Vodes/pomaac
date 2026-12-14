const std = @import("std");

pub const pffft = @import("pffft.zig");
pub const dr_wav = @import("dr_wav.zig");
pub const flac = @import("flac.zig");
pub const r8brain = @import("r8brain.zig");
pub const lsmash = @import("lsmash.zig");

pub const MediaDeps = struct {
    dr_wav_lib: *std.Build.Step.Compile,
    flac_lib: *std.Build.Step.Compile,
    r8brain_lib: *std.Build.Step.Compile,
    lsmash_lib: *std.Build.Step.Compile,
    c_dr_wav: *std.Build.Module,
    c_flac: *std.Build.Module,
    c_lsmash: *std.Build.Module,
};

pub fn buildMedia(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
) ?MediaDeps {
    const dr_libs_dep = b.lazyDependency("dr_libs", .{}) orelse return null;
    const flac_dep = b.lazyDependency("flac", .{}) orelse return null;
    const lsmash_dep = b.lazyDependency("lsmash", .{}) orelse return null;

    const dr_wav_lib = dr_wav.build(b, target, optimize) orelse return null;
    const flac_lib = flac.build(b, target, optimize) orelse return null;
    const r8brain_lib = r8brain.build(b, target, optimize) orelse return null;
    const lsmash_lib = lsmash.build(b, target, optimize) orelse return null;

    const tc_dr_wav = b.addTranslateC(.{
        .root_source_file = dr_libs_dep.path("dr_wav.h"),
        .target = target,
        .optimize = optimize,
    });
    const c_dr_wav = tc_dr_wav.createModule();
    c_dr_wav.linkLibrary(dr_wav_lib);

    const tc_flac = b.addTranslateC(.{
        .root_source_file = b.path("src/io/flac_headers.h"),
        .target = target,
        .optimize = optimize,
    });
    tc_flac.addIncludePath(flac_dep.path("include"));
    tc_flac.defineCMacro("FLAC__NO_DLL", "1");
    const c_flac = tc_flac.createModule();
    c_flac.linkLibrary(flac_lib);

    const tc_lsmash = b.addTranslateC(.{
        .root_source_file = lsmash_dep.path("lsmash.h"),
        .target = target,
        .optimize = optimize,
    });
    tc_lsmash.addIncludePath(lsmash_dep.path(""));
    const c_lsmash = tc_lsmash.createModule();
    c_lsmash.linkLibrary(lsmash_lib);

    return .{
        .dr_wav_lib = dr_wav_lib,
        .flac_lib = flac_lib,
        .r8brain_lib = r8brain_lib,
        .lsmash_lib = lsmash_lib,
        .c_dr_wav = c_dr_wav,
        .c_flac = c_flac,
        .c_lsmash = c_lsmash,
    };
}
