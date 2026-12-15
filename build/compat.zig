const std = @import("std");

pub const CompatArtifacts = struct {
    cf_dll: *std.Build.Step.Compile,
    at_dll: *std.Build.Step.Compile,
    cf_mod: *std.Build.Module,
    at_mod: *std.Build.Module,
};

pub fn build(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    strip: ?bool,
    libpomaac_mod: *std.Build.Module,
    resample_mod: *std.Build.Module,
) CompatArtifacts {
    const is_windows = target.result.os.tag == .windows;

    const cf_mod = b.createModule(.{
        .root_source_file = b.path("src/compat/cf/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
    });

    const cf_dll = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "CoreFoundation",
        .root_module = cf_mod,
        .win32_module_definition = if (is_windows) b.path("src/compat/cf/CoreFoundation.def") else null,
    });

    const at_mod = b.createModule(.{
        .root_source_file = b.path("src/compat/at/root.zig"),
        .target = target,
        .optimize = optimize,
        .strip = strip,
        .link_libc = true,
        .imports = &.{
            .{ .name = "libpomaac", .module = libpomaac_mod },
            .{ .name = "resample", .module = resample_mod },
        },
    });
    at_mod.linkLibrary(cf_dll);

    if (is_windows) {
        at_mod.addWin32ResourceFile(.{
            .file = b.path("res/CoreAudioToolbox.rc"),
        });
    }

    const at_dll = b.addLibrary(.{
        .linkage = .dynamic,
        .name = "CoreAudioToolbox",
        .root_module = at_mod,
        .win32_module_definition = if (is_windows) b.path("src/compat/at/CoreAudioToolbox.def") else null,
    });

    return .{
        .cf_dll = cf_dll,
        .at_dll = at_dll,
        .cf_mod = cf_mod,
        .at_mod = at_mod,
    };
}
