const std = @import("std");

pub fn build(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
) *std.Build.Step.Compile {
    const dep = b.dependency("pffft", .{});

    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .pic = true,
    });

    mod.addIncludePath(dep.path("include"));
    mod.addIncludePath(dep.path("include/pffft"));
    mod.addIncludePath(dep.path("src"));

    const flags: []const []const u8 = &.{
        "-std=c99",
        "-D_USE_MATH_DEFINES",
        "-DPFFFT_STATIC_DEFINE",
        "-DPFFFT_COMMON_NO_DOUBLE",
        "-DPFFFT_SCALVEC_ENABLED=1",
    };

    mod.addCSourceFiles(.{
        .root = dep.path("src"),
        .files = &.{
            "pffft.c",
            "pffft_common.c",
        },
        .flags = flags,
    });

    if (target.result.os.tag == .linux) {
        mod.linkSystemLibrary("m", .{});
    }

    const lib = b.addLibrary(.{
        .linkage = .static,
        .name = "pffft",
        .root_module = mod,
    });
    lib.root_module.addIncludePath(dep.path("include"));
    return lib;
}
