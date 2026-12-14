const std = @import("std");

pub fn build(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
) ?*std.Build.Step.Compile {
    const dep = b.lazyDependency("dr_libs", .{}) orelse return null;

    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    mod.addIncludePath(dep.path(""));
    mod.addCSourceFile(.{
        .file = b.path("src/io/dr_wav_impl.c"),
        .flags = &.{"-std=c99"},
    });

    return b.addLibrary(.{
        .linkage = .static,
        .name = "dr_wav",
        .root_module = mod,
    });
}
