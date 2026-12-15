//! Slim CoreFoundation compatibility runtime for `qaac` (`CoreFoundation.dll`).
//! Implements only the minimal CF object types and symbols exchanged between
//! `qaac64.exe` and `pomaac`'s `CoreAudioToolbox.dll` compatibility facade.

const std = @import("std");

const alloc = std.heap.c_allocator;

// Win64 LLP64 CoreFoundation ABI: `unsigned long` / `signed long` are 32-bit,
// so `CFRange` is 8 bytes and passed by value in a 64-bit register on Win64.
pub const CFTypeID = u32;
pub const CFIndex = i32;
pub const CFStringEncoding = u32;
pub const Boolean = u8;
pub const CFTypeRef = ?*const anyopaque;
pub const CFAllocatorRef = ?*const anyopaque;
pub const CFStringRef = ?*const anyopaque;
pub const CFBooleanRef = ?*const anyopaque;
pub const CFNumberRef = ?*const anyopaque;
pub const CFDataRef = ?*const anyopaque;
pub const CFArrayRef = ?*const anyopaque;
pub const CFDictionaryRef = ?*const anyopaque;

pub const CFRange = extern struct {
    location: CFIndex,
    length: CFIndex,
};

comptime {
    std.debug.assert(@sizeOf(CFTypeID) == 4);
    std.debug.assert(@sizeOf(CFIndex) == 4);
    std.debug.assert(@sizeOf(CFRange) == 8);
}

pub const kCFStringEncodingMacRoman: CFStringEncoding = 0;
pub const kCFStringEncodingISOLatin1: CFStringEncoding = 0x0201;
pub const kCFStringEncodingASCII: CFStringEncoding = 0x0600;
pub const kCFStringEncodingUTF8: CFStringEncoding = 0x0800_0100;

pub const TypeTag = enum(CFTypeID) {
    string = 1,
    boolean = 2,
    number = 3,
    data = 4,
    array = 5,
    dictionary = 6,
};

const ObjectHeader = struct {
    tag: TypeTag,
    refcount: std.atomic.Value(usize),
    immortal: bool = false,
};

const CfString = struct {
    header: ObjectHeader,
    utf16: []u16,
};

const CfBoolean = struct {
    header: ObjectHeader,
    value: bool,
};

const CfData = struct {
    header: ObjectHeader,
    bytes: []u8,
};

const SpinLock = struct {
    locked: std.atomic.Value(bool) = .init(false),

    fn lock(self: *SpinLock) void {
        while (self.locked.swap(true, .acquire)) {
            while (self.locked.load(.monotonic)) {
                std.atomic.spinLoopHint();
            }
        }
    }

    fn unlock(self: *SpinLock) void {
        self.locked.store(false, .release);
    }
};

const InternedConstantString = struct {
    key_bytes: []u8,
    str_obj: CfString,
    next: ?*InternedConstantString,
};

var constant_string_lock: SpinLock = .{};
var constant_string_head: ?*InternedConstantString = null;

var true_singleton: CfBoolean = .{
    .header = .{ .tag = .boolean, .refcount = .init(1), .immortal = true },
    .value = true,
};

var false_singleton: CfBoolean = .{
    .header = .{ .tag = .boolean, .refcount = .init(1), .immortal = true },
    .value = false,
};

pub export const kCFBooleanTrue: CFBooleanRef = @ptrCast(&true_singleton.header);
pub export const kCFBooleanFalse: CFBooleanRef = @ptrCast(&false_singleton.header);

fn headerOf(ref: CFTypeRef) ?*ObjectHeader {
    const p = ref orelse return null;
    return @ptrCast(@alignCast(@constCast(p)));
}

fn clampCFIndex(val: usize) CFIndex {
    return @intCast(@min(val, @as(usize, std.math.maxInt(CFIndex))));
}

fn decodeBytesToUtf16(bytes: []const u8, encoding: CFStringEncoding) ?[]u16 {
    return switch (encoding) {
        kCFStringEncodingASCII => blk: {
            for (bytes) |b| {
                if (b >= 0x80) return null;
            }
            const out = alloc.alloc(u16, bytes.len) catch return null;
            for (bytes, 0..) |b, i| out[i] = b;
            break :blk out;
        },
        kCFStringEncodingISOLatin1 => blk: {
            const out = alloc.alloc(u16, bytes.len) catch return null;
            for (bytes, 0..) |b, i| out[i] = b;
            break :blk out;
        },
        kCFStringEncodingMacRoman => blk: {
            // Preserve ASCII verbatim; map high bytes to ISO-Latin-1 code points rather than failing UTF-8 decode.
            const out = alloc.alloc(u16, bytes.len) catch return null;
            for (bytes, 0..) |b, i| out[i] = b;
            break :blk out;
        },
        kCFStringEncodingUTF8 => std.unicode.utf8ToUtf16LeAlloc(alloc, bytes) catch null,
        else => std.unicode.utf8ToUtf16LeAlloc(alloc, bytes) catch null,
    };
}

pub export fn CFGetTypeID(cf: CFTypeRef) CFTypeID {
    const hdr = headerOf(cf) orelse return 0;
    return @backingInt(hdr.tag);
}

pub export fn CFStringGetTypeID() CFTypeID {
    return @backingInt(TypeTag.string);
}

pub export fn CFBooleanGetTypeID() CFTypeID {
    return @backingInt(TypeTag.boolean);
}

pub export fn CFNumberGetTypeID() CFTypeID {
    return @backingInt(TypeTag.number);
}

pub export fn CFDataGetTypeID() CFTypeID {
    return @backingInt(TypeTag.data);
}

pub export fn CFArrayGetTypeID() CFTypeID {
    return @backingInt(TypeTag.array);
}

pub export fn CFDictionaryGetTypeID() CFTypeID {
    return @backingInt(TypeTag.dictionary);
}

pub export fn CFRetain(cf: CFTypeRef) CFTypeRef {
    const hdr = headerOf(cf) orelse return null;
    if (!hdr.immortal) {
        var current = hdr.refcount.load(.monotonic);
        while (current != 0 and current != std.math.maxInt(usize)) {
            if (hdr.refcount.cmpxchgWeak(current, current + 1, .monotonic, .monotonic)) |actual| {
                current = actual;
            } else {
                break;
            }
        }
    }
    return cf;
}

pub export fn CFRelease(cf: CFTypeRef) void {
    const hdr = headerOf(cf) orelse return;
    if (hdr.immortal) return;

    var current = hdr.refcount.load(.monotonic);
    while (true) {
        if (current == 0) return;
        if (hdr.refcount.cmpxchgWeak(current, current - 1, .acq_rel, .monotonic)) |actual| {
            current = actual;
        } else {
            break;
        }
    }

    if (current == 1) {
        switch (hdr.tag) {
            .string => {
                const s: *CfString = @fieldParentPtr("header", hdr);
                alloc.free(s.utf16);
                alloc.destroy(s);
            },
            .data => {
                const d: *CfData = @fieldParentPtr("header", hdr);
                alloc.free(d.bytes);
                alloc.destroy(d);
            },
            else => {},
        }
    }
}

pub export fn CFGetRetainCount(cf: CFTypeRef) CFIndex {
    const hdr = headerOf(cf) orelse return 0;
    return clampCFIndex(hdr.refcount.load(.monotonic));
}

pub export fn CFBooleanGetValue(boolean: CFBooleanRef) Boolean {
    const hdr = headerOf(boolean) orelse return 0;
    if (hdr.tag != .boolean) return 0;
    const b: *CfBoolean = @fieldParentPtr("header", hdr);
    return if (b.value) 1 else 0;
}

pub export fn CFStringCreateWithCString(_: CFAllocatorRef, c_str: ?[*:0]const u8, encoding: CFStringEncoding) CFStringRef {
    const ptr = c_str orelse return null;
    const slice = std.mem.span(ptr);
    const utf16 = decodeBytesToUtf16(slice, encoding) orelse return null;
    const obj = alloc.create(CfString) catch {
        alloc.free(utf16);
        return null;
    };
    obj.* = .{
        .header = .{ .tag = .string, .refcount = .init(1) },
        .utf16 = utf16,
    };
    return @ptrCast(&obj.header);
}

pub export fn CFStringCreateWithCharacters(_: CFAllocatorRef, chars: ?[*]const u16, num_chars: CFIndex) CFStringRef {
    if (num_chars < 0) return null;
    const len: usize = @intCast(num_chars);
    const utf16 = alloc.alloc(u16, len) catch return null;
    if (len > 0) {
        const src = chars orelse {
            alloc.free(utf16);
            return null;
        };
        @memcpy(utf16, src[0..len]);
    }
    const obj = alloc.create(CfString) catch {
        alloc.free(utf16);
        return null;
    };
    obj.* = .{
        .header = .{ .tag = .string, .refcount = .init(1) },
        .utf16 = utf16,
    };
    return @ptrCast(&obj.header);
}

pub export fn __CFStringMakeConstantString(c_str: ?[*:0]const u8) CFStringRef {
    const ptr = c_str orelse return null;
    const bytes = std.mem.span(ptr);

    constant_string_lock.lock();
    defer constant_string_lock.unlock();

    var cur = constant_string_head;
    while (cur) |node| : (cur = node.next) {
        if (std.mem.eql(u8, node.key_bytes, bytes)) {
            return @ptrCast(&node.str_obj.header);
        }
    }

    const utf16 = decodeBytesToUtf16(bytes, kCFStringEncodingUTF8) orelse
        decodeBytesToUtf16(bytes, kCFStringEncodingISOLatin1) orelse
        return null;

    const key_copy = alloc.dupe(u8, bytes) catch {
        alloc.free(utf16);
        return null;
    };

    const node = alloc.create(InternedConstantString) catch {
        alloc.free(key_copy);
        alloc.free(utf16);
        return null;
    };
    node.* = .{
        .key_bytes = key_copy,
        .str_obj = .{
            .header = .{ .tag = .string, .refcount = .init(1), .immortal = true },
            .utf16 = utf16,
        },
        .next = constant_string_head,
    };
    constant_string_head = node;
    return @ptrCast(&node.str_obj.header);
}

pub export fn CFStringGetLength(the_string: CFStringRef) CFIndex {
    const hdr = headerOf(the_string) orelse return 0;
    if (hdr.tag != .string) return 0;
    const s: *CfString = @fieldParentPtr("header", hdr);
    return clampCFIndex(s.utf16.len);
}

pub export fn CFStringGetCharacters(the_string: CFStringRef, range: CFRange, buffer: ?[*]u16) void {
    const hdr = headerOf(the_string) orelse return;
    if (hdr.tag != .string) return;
    const dst = buffer orelse return;
    if (range.location < 0 or range.length <= 0) return;

    const s: *CfString = @fieldParentPtr("header", hdr);
    const start: usize = @intCast(range.location);
    if (start >= s.utf16.len) return;

    const req_len: usize = @intCast(range.length);
    const count = @min(req_len, s.utf16.len - start);
    @memcpy(dst[0..count], s.utf16[start .. start + count]);
}

pub export fn CFStringGetCString(
    the_string: CFStringRef,
    buffer: ?[*]u8,
    buffer_size: CFIndex,
    encoding: CFStringEncoding,
) Boolean {
    const hdr = headerOf(the_string) orelse return 0;
    if (hdr.tag != .string) return 0;
    const dst = buffer orelse return 0;
    if (buffer_size <= 0) return 0;

    const s: *CfString = @fieldParentPtr("header", hdr);
    const cap: usize = @intCast(buffer_size);

    switch (encoding) {
        kCFStringEncodingASCII => {
            if (s.utf16.len + 1 > cap) {
                dst[0] = 0;
                return 0;
            }
            for (s.utf16, 0..) |cu, i| {
                if (cu > 0x7F) {
                    dst[0] = 0;
                    return 0;
                }
                dst[i] = @intCast(cu);
            }
            dst[s.utf16.len] = 0;
            return 1;
        },
        kCFStringEncodingISOLatin1 => {
            if (s.utf16.len + 1 > cap) {
                dst[0] = 0;
                return 0;
            }
            for (s.utf16, 0..) |cu, i| {
                if (cu > 0xFF) {
                    dst[0] = 0;
                    return 0;
                }
                dst[i] = @intCast(cu);
            }
            dst[s.utf16.len] = 0;
            return 1;
        },
        else => {
            const utf8 = std.unicode.utf16LeToUtf8Alloc(alloc, s.utf16) catch {
                dst[0] = 0;
                return 0;
            };
            defer alloc.free(utf8);
            if (utf8.len + 1 > cap) {
                dst[0] = 0;
                return 0;
            }
            @memcpy(dst[0..utf8.len], utf8);
            dst[utf8.len] = 0;
            return 1;
        },
    }
}

pub export fn CFDataCreate(_: CFAllocatorRef, bytes: ?[*]const u8, length: CFIndex) CFDataRef {
    if (length < 0) return null;
    const len: usize = @intCast(length);
    const copy = alloc.alloc(u8, len) catch return null;
    if (len > 0) {
        const src = bytes orelse {
            alloc.free(copy);
            return null;
        };
        @memcpy(copy, src[0..len]);
    }
    const obj = alloc.create(CfData) catch {
        alloc.free(copy);
        return null;
    };
    obj.* = .{
        .header = .{ .tag = .data, .refcount = .init(1) },
        .bytes = copy,
    };
    return @ptrCast(&obj.header);
}

pub export fn CFDataGetLength(the_data: CFDataRef) CFIndex {
    const hdr = headerOf(the_data) orelse return 0;
    if (hdr.tag != .data) return 0;
    const d: *CfData = @fieldParentPtr("header", hdr);
    return clampCFIndex(d.bytes.len);
}

pub export fn CFDataGetBytePtr(the_data: CFDataRef) ?[*]const u8 {
    const hdr = headerOf(the_data) orelse return null;
    if (hdr.tag != .data) return null;
    const d: *CfData = @fieldParentPtr("header", hdr);
    return d.bytes.ptr;
}

pub export fn CFDictionaryApplyFunction(
    the_dict: CFDictionaryRef,
    applier: ?*const fn (?*const anyopaque, ?*const anyopaque, ?*anyopaque) callconv(.c) void,
    context: ?*anyopaque,
) void {
    _ = the_dict;
    _ = applier;
    _ = context;
}

test "Win64 LLP64 CoreFoundation ABI sizes" {
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(CFTypeID));
    try std.testing.expectEqual(@as(usize, 4), @sizeOf(CFIndex));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(CFRange));
}

test "slim CoreFoundation string, data, boolean, and refcount lifecycle" {
    try std.testing.expectEqual(@as(Boolean, 1), CFBooleanGetValue(kCFBooleanTrue));
    try std.testing.expectEqual(@as(Boolean, 0), CFBooleanGetValue(kCFBooleanFalse));

    const s = CFStringCreateWithCString(null, "pomaac-compat", kCFStringEncodingUTF8) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(CFStringGetTypeID(), CFGetTypeID(s));
    try std.testing.expectEqual(@as(CFIndex, 13), CFStringGetLength(s));
    try std.testing.expectEqual(@as(CFIndex, 1), CFGetRetainCount(s));

    _ = CFRetain(s);
    try std.testing.expectEqual(@as(CFIndex, 2), CFGetRetainCount(s));

    var buf: [32]u8 = undefined;
    try std.testing.expectEqual(@as(Boolean, 1), CFStringGetCString(s, &buf, buf.len, kCFStringEncodingUTF8));
    try std.testing.expectEqualStrings("pomaac-compat", std.mem.sliceTo(&buf, 0));

    CFRelease(s);
    CFRelease(s);
}

test "CFStringCreateWithCharacters, CFStringGetCharacters, and encodings" {
    const utf16_in = [_]u16{ 'p', 'o', 'm', 'a', 'a', 'c', 0x00E9 };
    const s = CFStringCreateWithCharacters(null, &utf16_in, utf16_in.len) orelse return error.TestUnexpectedResult;
    defer CFRelease(s);

    try std.testing.expectEqual(@as(CFIndex, 7), CFStringGetLength(s));

    var out_u16: [7]u16 = @splat(0);
    CFStringGetCharacters(s, .{ .location = 0, .length = 7 }, &out_u16);
    try std.testing.expectEqualSlices(u16, &utf16_in, &out_u16);

    // Subrange + out-of-bounds clamping.
    var sub_u16: [4]u16 = @splat(0);
    CFStringGetCharacters(s, .{ .location = 5, .length = 10 }, &sub_u16);
    try std.testing.expectEqualSlices(u16, &.{ 'c', 0x00E9 }, sub_u16[0..2]);

    // ASCII rejects U+00E9, Latin-1 encodes it as 0xE9, UTF-8 encodes as 0xC3 0xA9.
    var c_buf: [32]u8 = undefined;
    try std.testing.expectEqual(@as(Boolean, 0), CFStringGetCString(s, &c_buf, c_buf.len, kCFStringEncodingASCII));
    try std.testing.expectEqual(@as(Boolean, 1), CFStringGetCString(s, &c_buf, c_buf.len, kCFStringEncodingISOLatin1));
    try std.testing.expectEqualSlices(u8, &.{ 'p', 'o', 'm', 'a', 'a', 'c', 0xE9 }, std.mem.sliceTo(&c_buf, 0));
    try std.testing.expectEqual(@as(Boolean, 1), CFStringGetCString(s, &c_buf, c_buf.len, kCFStringEncodingUTF8));
    try std.testing.expectEqualStrings("pomaac\xC3\xA9", std.mem.sliceTo(&c_buf, 0));

    // CFStringCreateWithCString respects ASCII vs Latin-1.
    const latin1_bytes: [:0]const u8 = "caf\xE9";
    try std.testing.expectEqual(@as(CFStringRef, null), CFStringCreateWithCString(null, latin1_bytes.ptr, kCFStringEncodingASCII));
    const s_l1 = CFStringCreateWithCString(null, latin1_bytes.ptr, kCFStringEncodingISOLatin1) orelse return error.TestUnexpectedResult;
    defer CFRelease(s_l1);
    try std.testing.expectEqual(@as(CFIndex, 4), CFStringGetLength(s_l1));
    try std.testing.expectEqual(@as(Boolean, 1), CFStringGetCString(s_l1, &c_buf, c_buf.len, kCFStringEncodingUTF8));
    try std.testing.expectEqualStrings("caf\xC3\xA9", std.mem.sliceTo(&c_buf, 0));
}

test "interned __CFStringMakeConstantString, CFRelease underflow guard, and CFDictionaryApplyFunction" {
    var k1: [15:0]u8 = undefined;
    var k2: [15:0]u8 = undefined;
    @memcpy(&k1, "aac-lc-constant");
    k1[15] = 0;
    @memcpy(&k2, "aac-lc-constant");
    k2[15] = 0;
    const c1 = __CFStringMakeConstantString(&k1) orelse return error.TestUnexpectedResult;
    const c2 = __CFStringMakeConstantString(&k2) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(c1, c2);
    try std.testing.expectEqual(@as(CFIndex, 15), CFStringGetLength(c1));

    // Immortal constant strings survive CFRelease safely.
    CFRelease(c1);
    CFRelease(c1);
    try std.testing.expectEqual(@as(CFIndex, 1), CFGetRetainCount(c1));

    const c3 = __CFStringMakeConstantString("other-constant") orelse return error.TestUnexpectedResult;
    try std.testing.expect(c3 != c1);

    // Zero-refcount guard prevents integer underflow on spurious CFRelease.
    var fake_hdr: ObjectHeader = .{ .tag = .number, .refcount = .init(1), .immortal = false };
    fake_hdr.refcount.store(0, .monotonic);
    CFRelease(@ptrCast(&fake_hdr));
    try std.testing.expectEqual(@as(usize, 0), fake_hdr.refcount.load(.monotonic));

    // Safe no-op on null dictionary.
    CFDictionaryApplyFunction(null, null, null);
}
