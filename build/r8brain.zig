const std = @import("std");

pub fn build(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
) ?*std.Build.Step.Compile {
    const dep = b.lazyDependency("r8brain", .{}) orelse return null;

    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .link_libcpp = true,
    });

    mod.addIncludePath(dep.path(""));
    mod.addIncludePath(b.path("src/resample"));

    mod.addCSourceFile(.{
        .file = b.path("src/resample/r8brain_shim.cpp"),
        .flags = &.{
            "-std=c++17",
            "-fno-exceptions",
            "-fno-rtti",
        },
    });

    if (target.result.os.tag == .linux) {
        mod.linkSystemLibrary("m", .{});
    }

    return b.addLibrary(.{
        .linkage = .static,
        .name = "pomaac_r8brain",
        .root_module = mod,
    });
}
