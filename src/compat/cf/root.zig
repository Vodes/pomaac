//! Slim CoreFoundation compatibility runtime for `qaac` (`CoreFoundation.dll`).
//! Implements only the minimal CF object types and symbols exchanged between
//! `qaac64.exe` and `pomaac`'s `CoreAudioToolbox.dll` compatibility facade.

const std = @import("std");

const alloc = std.heap.c_allocator;

pub const CFTypeID = usize;
pub const CFIndex = isize;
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

var true_singleton: CfBoolean = .{
    .header = .{ .tag = .boolean, .refcount = .init(1), .immortal = true },
    .value = true,
};

var false_singleton: CfBoolean = .{
    .header = .{ .tag = .boolean, .refcount = .init(1), .immortal = true },
    .value = false,
};

pub export const kCFBooleanTrue: CFBooleanRef = @ptrCast(&true_singleton);
pub export const kCFBooleanFalse: CFBooleanRef = @ptrCast(&false_singleton);

fn headerOf(ref: CFTypeRef) ?*ObjectHeader {
    const p = ref orelse return null;
    return @ptrCast(@alignCast(@constCast(p)));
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
        _ = hdr.refcount.fetchAdd(1, .monotonic);
    }
    return cf;
}

pub export fn CFRelease(cf: CFTypeRef) void {
    const hdr = headerOf(cf) orelse return;
    if (hdr.immortal) return;
    if (hdr.refcount.fetchSub(1, .acq_rel) == 1) {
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
    return @intCast(hdr.refcount.load(.monotonic));
}

pub export fn CFBooleanGetValue(boolean: CFBooleanRef) Boolean {
    const hdr = headerOf(boolean) orelse return 0;
    if (hdr.tag != .boolean) return 0;
    const b: *CfBoolean = @fieldParentPtr("header", hdr);
    return if (b.value) 1 else 0;
}

pub export fn CFStringCreateWithCString(_: CFAllocatorRef, c_str: ?[*:0]const u8, _: CFStringEncoding) CFStringRef {
    const ptr = c_str orelse return null;
    const slice = std.mem.span(ptr);
    const utf16 = std.unicode.utf8ToUtf16LeAlloc(alloc, slice) catch return null;
    const obj = alloc.create(CfString) catch {
        alloc.free(utf16);
        return null;
    };
    obj.* = .{
        .header = .{ .tag = .string, .refcount = .init(1) },
        .utf16 = utf16,
    };
    return @ptrCast(obj);
}

pub export fn __CFStringMakeConstantString(c_str: ?[*:0]const u8) CFStringRef {
    // Returned object is marked immortal so callers need not release constant strings.
    const ref = CFStringCreateWithCString(null, c_str, kCFStringEncodingUTF8) orelse return null;
    if (headerOf(ref)) |hdr| hdr.immortal = true;
    return ref;
}

pub export fn CFStringGetLength(the_string: CFStringRef) CFIndex {
    const hdr = headerOf(the_string) orelse return 0;
    if (hdr.tag != .string) return 0;
    const s: *CfString = @fieldParentPtr("header", hdr);
    return @intCast(s.utf16.len);
}

pub export fn CFStringGetCString(
    the_string: CFStringRef,
    buffer: ?[*]u8,
    buffer_size: CFIndex,
    _: CFStringEncoding,
) Boolean {
    const hdr = headerOf(the_string) orelse return 0;
    if (hdr.tag != .string) return 0;
    const dst = buffer orelse return 0;
    if (buffer_size <= 0) return 0;

    const s: *CfString = @fieldParentPtr("header", hdr);
    const utf8 = std.unicode.utf16LeToUtf8Alloc(alloc, s.utf16) catch return 0;
    defer alloc.free(utf8);

    const cap: usize = @intCast(buffer_size);
    if (utf8.len + 1 > cap) {
        dst[0] = 0;
        return 0;
    }
    @memcpy(dst[0..utf8.len], utf8);
    dst[utf8.len] = 0;
    return 1;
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
    return @ptrCast(obj);
}

pub export fn CFDataGetLength(the_data: CFDataRef) CFIndex {
    const hdr = headerOf(the_data) orelse return 0;
    if (hdr.tag != .data) return 0;
    const d: *CfData = @fieldParentPtr("header", hdr);
    return @intCast(d.bytes.len);
}

pub export fn CFDataGetBytePtr(the_data: CFDataRef) ?[*]const u8 {
    const hdr = headerOf(the_data) orelse return null;
    if (hdr.tag != .data) return null;
    const d: *CfData = @fieldParentPtr("header", hdr);
    return d.bytes.ptr;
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
