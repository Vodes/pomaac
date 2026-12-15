//! Unified allocator-owned audio metadata, chapter, and artwork model
//! shared across audio decoders (`src/io/`) and container muxers (`src/mux/`).
//! Designed so optional TagLib support can populate the same `TagSet` later.

const std = @import("std");

pub const ArtworkFormat = enum {
    jpeg,
    png,
    unknown,
};

pub const Artwork = struct {
    format: ArtworkFormat = .unknown,
    mime_type: []u8 = &.{},
    data: []u8 = &.{},

    pub fn deinit(self: *Artwork, allocator: std.mem.Allocator) void {
        if (self.mime_type.len > 0) allocator.free(self.mime_type);
        if (self.data.len > 0) allocator.free(self.data);
        self.* = .{};
    }
};

pub const Chapter = struct {
    start_ms: u64 = 0,
    title: []u8 = &.{},

    pub fn deinit(self: *Chapter, allocator: std.mem.Allocator) void {
        if (self.title.len > 0) allocator.free(self.title);
        self.* = .{};
    }
};

pub const TagSet = struct {
    title: ?[]u8 = null,
    artist: ?[]u8 = null,
    album: ?[]u8 = null,
    album_artist: ?[]u8 = null,
    genre: ?[]u8 = null,
    date: ?[]u8 = null,
    comment: ?[]u8 = null,
    encoder: ?[]u8 = null,
    track_number: ?u16 = null,
    track_total: ?u16 = null,
    disc_number: ?u16 = null,
    disc_total: ?u16 = null,
    artworks: std.ArrayList(Artwork) = .empty,
    chapters: std.ArrayList(Chapter) = .empty,

    pub fn deinit(self: *TagSet, allocator: std.mem.Allocator) void {
        freeOpt(allocator, self.title);
        freeOpt(allocator, self.artist);
        freeOpt(allocator, self.album);
        freeOpt(allocator, self.album_artist);
        freeOpt(allocator, self.genre);
        freeOpt(allocator, self.date);
        freeOpt(allocator, self.comment);
        freeOpt(allocator, self.encoder);
        for (self.artworks.items) |*art| art.deinit(allocator);
        self.artworks.deinit(allocator);
        for (self.chapters.items) |*ch| ch.deinit(allocator);
        self.chapters.deinit(allocator);
        self.* = .{};
    }

    pub fn setField(self: *TagSet, allocator: std.mem.Allocator, comptime field_name: []const u8, value: []const u8) !void {
        const dst = &@field(self, field_name);
        const duped = try allocator.dupe(u8, value);
        freeOpt(allocator, dst.*);
        dst.* = duped;
    }

    pub fn addChapter(self: *TagSet, allocator: std.mem.Allocator, start_ms: u64, title: []const u8) !void {
        const duped = try allocator.dupe(u8, title);
        errdefer allocator.free(duped);
        try self.chapters.append(allocator, .{ .start_ms = start_ms, .title = duped });
    }

    pub fn addArtwork(self: *TagSet, allocator: std.mem.Allocator, format: ArtworkFormat, mime: []const u8, bytes: []const u8) !void {
        const mime_copy = try allocator.dupe(u8, mime);
        errdefer allocator.free(mime_copy);
        const data_copy = try allocator.dupe(u8, bytes);
        errdefer allocator.free(data_copy);
        try self.artworks.append(allocator, .{
            .format = format,
            .mime_type = mime_copy,
            .data = data_copy,
        });
    }

    fn freeOpt(allocator: std.mem.Allocator, opt: ?[]u8) void {
        if (opt) |slice| allocator.free(slice);
    }
};

test "TagSet manages owned strings, chapters, and artwork without leaks" {
    const gpa = std.testing.allocator;
    var tags: TagSet = .{};
    defer tags.deinit(gpa);

    try tags.setField(gpa, "title", "Test Track");
    try tags.setField(gpa, "artist", "Test Artist");
    try tags.setField(gpa, "title", "Updated Track");
    try tags.addChapter(gpa, 0, "Intro");
    try tags.addArtwork(gpa, .png, "image/png", &.{ 0x89, 'P', 'N', 'G' });

    try std.testing.expectEqualStrings("Updated Track", tags.title.?);
    try std.testing.expectEqual(@as(usize, 1), tags.chapters.items.len);
    try std.testing.expectEqual(@as(usize, 1), tags.artworks.items.len);
}

test "TagSet.setField preserves previous value and avoids double-free on OOM" {
    const gpa = std.testing.allocator;
    var tags: TagSet = .{};
    defer tags.deinit(gpa);

    try tags.setField(gpa, "title", "Original Title");

    var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    try std.testing.expectError(
        error.OutOfMemory,
        tags.setField(failing.allocator(), "title", "Replacement Title"),
    );
    try std.testing.expectEqualStrings("Original Title", tags.title.?);
}
