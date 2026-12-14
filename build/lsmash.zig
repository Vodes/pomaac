const std = @import("std");

pub fn build(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
) ?*std.Build.Step.Compile {
    const dep = b.lazyDependency("lsmash", .{}) orelse return null;
    const obu_dep = b.lazyDependency("obuparse", .{}) orelse return null;

    const config_h = b.addConfigHeader(.{
        .style = .blank,
        .include_path = "config.h",
    }, .{
        .LSMASH_REV = "2.14.5",
        .LSMASH_GIT_HASH = "ea3a59b7e0",
    });

    const mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    mod.addConfigHeader(config_h);
    mod.addIncludePath(dep.path(""));
    mod.addIncludePath(dep.path("common"));
    mod.addIncludePath(dep.path("core"));
    mod.addIncludePath(dep.path("codecs"));
    mod.addIncludePath(dep.path("importer"));
    mod.addIncludePath(obu_dep.path(""));

    const flags: []const []const u8 = &.{
        "-std=c99",
        "-D_FILE_OFFSET_BITS=64",
        "-D_GNU_SOURCE",
        "-Wno-deprecated-non-prototype",
    };

    mod.addCSourceFiles(.{
        .root = dep.path(""),
        .files = &.{
            // common
            "common/alloc.c",
            "common/bits.c",
            "common/bytes.c",
            "common/list.c",
            "common/multibuf.c",
            "common/osdep.c",
            "common/utils.c",
            // core ISOBMFF/MP4
            "core/box.c",
            "core/box_default.c",
            "core/box_type.c",
            "core/chapter.c",
            "core/file.c",
            "core/fragment.c",
            "core/isom.c",
            "core/meta.c",
            "core/print.c",
            "core/read.c",
            "core/summary.c",
            "core/timeline.c",
            "core/write.c",
            // codecs
            "codecs/a52.c",
            "codecs/alac.c",
            "codecs/av1.c",
            "codecs/av1_obu.c",
            "codecs/description.c",
            "codecs/dts.c",
            "codecs/h264.c",
            "codecs/hevc.c",
            "codecs/id.c",
            "codecs/mp4a.c",
            "codecs/mp4sys.c",
            "codecs/mp4v.c",
            "codecs/nalu.c",
            "codecs/opus.c",
            "codecs/qt_wfex.c",
            "codecs/vc1.c",
            "codecs/wma.c",
            // importers
            "importer/a52_imp.c",
            "importer/adts_imp.c",
            "importer/als_imp.c",
            "importer/amr_imp.c",
            "importer/dts_imp.c",
            "importer/importer.c",
            "importer/isobm_imp.c",
            "importer/ivf_imp.c",
            "importer/mp3_imp.c",
            "importer/nalu_imp.c",
            "importer/vc1_imp.c",
            "importer/wave_imp.c",
        },
        .flags = flags,
    });

    mod.addCSourceFile(.{
        .file = obu_dep.path("obuparse.c"),
        .flags = &.{ "-std=c99", "-Wno-deprecated-non-prototype" },
    });

    if (target.result.os.tag == .linux) {
        mod.linkSystemLibrary("m", .{});
    }

    return b.addLibrary(.{
        .linkage = .static,
        .name = "lsmash",
        .root_module = mod,
    });
}
