//! ISO/IEC 14496-3 MPEG-4 AAC Huffman codebooks (HCB 1..11 + scalefactor HCB)
//! with zero-allocation bit-counting and bitstream-emission helpers.

const std = @import("std");
const bit_writer = @import("../bitstream/writer.zig");
const simd = @import("../simd/ops.zig");

pub const max_quantized_magnitude: i32 = 8191;

pub const CodebookMeta = struct {
    dimension: u8,
    largest_abs_value: u8,
    alphabet: u8,
    unsigned_values: bool,
    has_escape: bool,
};

pub const codebook_meta = [12]CodebookMeta{
    .{ .dimension = 4, .largest_abs_value = 0, .alphabet = 1, .unsigned_values = true, .has_escape = false },
    .{ .dimension = 4, .largest_abs_value = 1, .alphabet = 3, .unsigned_values = false, .has_escape = false },
    .{ .dimension = 4, .largest_abs_value = 1, .alphabet = 3, .unsigned_values = false, .has_escape = false },
    .{ .dimension = 4, .largest_abs_value = 2, .alphabet = 3, .unsigned_values = true, .has_escape = false },
    .{ .dimension = 4, .largest_abs_value = 2, .alphabet = 3, .unsigned_values = true, .has_escape = false },
    .{ .dimension = 2, .largest_abs_value = 4, .alphabet = 9, .unsigned_values = false, .has_escape = false },
    .{ .dimension = 2, .largest_abs_value = 4, .alphabet = 9, .unsigned_values = false, .has_escape = false },
    .{ .dimension = 2, .largest_abs_value = 7, .alphabet = 8, .unsigned_values = true, .has_escape = false },
    .{ .dimension = 2, .largest_abs_value = 7, .alphabet = 8, .unsigned_values = true, .has_escape = false },
    .{ .dimension = 2, .largest_abs_value = 12, .alphabet = 13, .unsigned_values = true, .has_escape = false },
    .{ .dimension = 2, .largest_abs_value = 12, .alphabet = 13, .unsigned_values = true, .has_escape = false },
    .{ .dimension = 2, .largest_abs_value = 16, .alphabet = 17, .unsigned_values = true, .has_escape = true },
};

pub const HuffmanTable = struct {
    codes: []const u32,
    lengths: []const u8,
};

// ISO/IEC 14496-3 Table A.2: Codebook 1 (81 entries, 4-tuple signed, LAV=1).
const codes_1 = [_]u32{
    2040, 497, 2045, 1013, 104, 1008, 2039, 492, 2037, 1009, 114, 1012,
    116,  17,  118,  491,  108, 1014, 2044, 481, 2033, 496,  97,  502,
    2034, 490, 2043, 498,  105, 493,  119,  23,  111,  486,  100, 485,
    103,  21,  98,   18,   0,   20,   101,  22,  109,  489,  99,  484,
    107,  19,  113,  483,  112, 499,  2046, 487, 2035, 495,  96,  494,
    2032, 482, 2042, 1011, 106, 488,  117,  16,  115,  500,  110, 1015,
    2038, 480, 2041, 1010, 102, 501,  2047, 503, 2036,
};
const lengths_1 = [_]u8{
    11, 9, 11, 10, 7, 10, 11, 9, 11, 10, 7, 10, 7,  5, 7,  9,  7, 10, 11, 9, 11,
    9,  7, 9,  11, 9, 11, 9,  7, 9,  7,  5, 7,  9,  7, 9,  7,  5, 7,  5,  1, 5,
    7,  5, 7,  9,  7, 9,  7,  5, 7,  9,  7, 9,  11, 9, 11, 9,  7, 9,  11, 9, 11,
    10, 7, 9,  7,  5, 7,  9,  7, 10, 11, 9, 11, 10, 7, 9,  11, 9, 11,
};

// Codebook 2 (81 entries, 4-tuple signed, LAV=1).
const codes_2 = [_]u32{
    499, 111, 509, 235, 35,  234, 503, 232, 506, 242, 45,  112, 32,  6,
    43,  110, 40,  233, 505, 102, 248, 231, 27,  241, 500, 107, 501, 236,
    42,  108, 44,  10,  39,  103, 26,  245, 36,  8,   31,  9,   0,   7,
    29,  11,  48,  239, 28,  100, 30,  12,  41,  243, 47,  240, 508, 113,
    498, 244, 33,  230, 247, 104, 504, 238, 34,  101, 49,  2,   38,  237,
    37,  106, 507, 114, 510, 105, 46,  246, 511, 109, 502,
};
const lengths_2 = [_]u8{
    9, 7, 9, 8, 6, 8, 9, 8, 9, 8, 6, 7, 6, 5, 6, 7, 6, 8, 9, 7, 8,
    8, 6, 8, 9, 7, 9, 8, 6, 7, 6, 5, 6, 7, 6, 8, 6, 5, 6, 5, 3, 5,
    6, 5, 6, 8, 6, 7, 6, 5, 6, 8, 6, 8, 9, 7, 9, 8, 6, 8, 8, 7, 9,
    8, 6, 7, 6, 4, 6, 8, 6, 7, 9, 7, 9, 7, 6, 8, 9, 7, 9,
};

// Codebook 3 (81 entries, 4-tuple unsigned, LAV=2).
const codes_3 = [_]u32{
    0,    9,     239,   11,   25,   240,   491,  486,  1010,  10,   53,   495,
    52,   55,    489,   493,  487,  1011,  494,  1005, 8186,  492,  498,  2041,
    2040, 1016,  4088,  8,    56,   1014,  54,   117,  1009,  1003, 1004, 4084,
    24,   118,   2036,  57,   116,  1007,  499,  500,  2038,  488,  1002, 8188,
    242,  497,   4091,  1013, 2035, 4092,  238,  1015, 32766, 496,  2037, 32765,
    8187, 16378, 65535, 241,  1008, 16380, 490,  1006, 16379, 4086, 4090, 32764,
    2034, 4085,  65534, 1012, 2039, 32763, 4087, 4089, 32762,
};
const lengths_3 = [_]u8{
    1,  4,  8,  4,  5,  8,  9,  9,  10, 4,  6,  9,  6,  6,  9,  9,  9,
    10, 9,  10, 13, 9,  9,  11, 11, 10, 12, 4,  6,  10, 6,  7,  10, 10,
    10, 12, 5,  7,  11, 6,  7,  10, 9,  9,  11, 9,  10, 13, 8,  9,  12,
    10, 11, 12, 8,  10, 15, 9,  11, 15, 13, 14, 16, 8,  10, 14, 9,  10,
    14, 12, 12, 15, 11, 12, 16, 10, 11, 15, 12, 12, 15,
};

// Codebook 4 (81 entries, 4-tuple unsigned, LAV=2).
const codes_4 = [_]u32{
    7,    22,   246,  24,   8,   239,  495,  243,  2040, 25,   23,  237,
    21,   1,    226,  240,  112, 1008, 494,  241,  2042, 238,  228, 1010,
    2038, 1007, 2045, 5,    20,  242,  9,    4,    229,  244,  232, 1012,
    6,    2,    231,  3,    0,   107,  227,  105,  499,  235,  230, 1014,
    110,  106,  500,  1004, 496, 1017, 245,  236,  2043, 234,  111, 1015,
    2041, 1011, 4095, 233,  109, 1016, 108,  104,  501,  1006, 498, 2036,
    2039, 1009, 4094, 1005, 497, 2037, 2046, 1013, 2044,
};
const lengths_4 = [_]u8{
    4,  5,  8,  5,  4,  8,  9,  8,  11, 5,  5,  8,  5,  4,  8,  8, 7,
    10, 9,  8,  11, 8,  8,  10, 11, 10, 11, 4,  5,  8,  4,  4,  8, 8,
    8,  10, 4,  4,  8,  4,  4,  7,  8,  7,  9,  8,  8,  10, 7,  7, 9,
    10, 9,  10, 8,  8,  11, 8,  7,  10, 11, 10, 12, 8,  7,  10, 7, 7,
    9,  10, 9,  11, 11, 10, 12, 10, 9,  11, 11, 10, 11,
};

// Codebook 5 (81 entries, 2-tuple signed, LAV=4).
const codes_5 = [_]u32{
    8191, 4087, 2036, 2024, 1009, 2030, 2041, 4088, 8189, 4093, 2033, 1000,
    488,  240,  492,  1006, 2034, 4090, 4084, 1007, 498,  232,  112,  236,
    496,  1002, 2035, 2027, 491,  234,  26,   8,    25,   238,  495,  2029,
    1008, 242,  115,  11,   0,    10,   113,  243,  2025, 2031, 494,  239,
    24,   9,    27,   235,  489,  2028, 2038, 1003, 499,  237,  114,  233,
    497,  1005, 2039, 4086, 2032, 1001, 493,  241,  490,  1004, 2040, 4089,
    8188, 4092, 4085, 2026, 1011, 1010, 2037, 4091, 8190,
};
const lengths_5 = [_]u8{
    13, 12, 11, 11, 10, 11, 11, 12, 13, 12, 11, 10, 9,  8,  9,  10, 11,
    12, 12, 10, 9,  8,  7,  8,  9,  10, 11, 11, 9,  8,  5,  4,  5,  8,
    9,  11, 10, 8,  7,  4,  1,  4,  7,  8,  11, 11, 9,  8,  5,  4,  5,
    8,  9,  11, 11, 10, 9,  8,  7,  8,  9,  10, 11, 12, 11, 10, 9,  8,
    9,  10, 11, 12, 13, 12, 12, 11, 10, 10, 11, 12, 13,
};

// Codebook 6 (81 entries, 2-tuple signed, LAV=4).
const codes_6 = [_]u32{
    2046, 1021, 497,  491,  500, 490, 496, 1020, 2045, 1014, 485,  234, 108, 113,
    104,  240,  486,  1015, 499, 239, 50,  39,   40,   38,   49,   235, 503, 488,
    111,  46,   8,    4,    6,   41,  107, 494,  495,  114,  45,   2,   0,   3,
    47,   115,  506,  487,  110, 43,  7,   1,    5,    44,   109,  492, 505, 238,
    48,   36,   42,   37,   51,  236, 498, 1016, 484,  237,  106,  112, 105, 116,
    241,  1018, 2047, 1017, 502, 493, 504, 489,  501,  1019, 2044,
};
const lengths_6 = [_]u8{
    11, 10, 9, 9, 9, 9, 9, 10, 11, 10, 9,  8, 7, 7, 7, 8, 9,  10, 9, 8, 6,
    6,  6,  6, 6, 8, 9, 9, 7,  6,  4,  4,  4, 6, 7, 9, 9, 7,  6,  4, 4, 4,
    6,  7,  9, 9, 7, 6, 4, 4,  4,  6,  7,  9, 9, 8, 6, 6, 6,  6,  6, 8, 9,
    10, 9,  8, 7, 7, 7, 7, 8,  10, 11, 10, 9, 9, 9, 9, 9, 10, 11,
};

// Codebook 7 (64 entries, 2-tuple unsigned, LAV=7).
const codes_7 = [_]u32{
    0,    5,    55,   116,  242,  491,  1005, 2039, 4,    12,   53,
    113,  236,  238,  494,  501,  54,   52,   114,  234,  241,  489,
    499,  1013, 115,  112,  235,  240,  497,  496,  1004, 1018, 243,
    237,  488,  495,  1007, 1009, 1017, 2043, 493,  239,  490,  498,
    1011, 1016, 2041, 2044, 1006, 492,  500,  1012, 1015, 2040, 4093,
    4094, 2038, 1008, 1010, 1014, 2042, 2045, 4092, 4095,
};
const lengths_7 = [_]u8{
    1,  3, 6, 7,  8,  9,  10, 11, 3,  4,  6,  7,  8,  8,  9,  9,
    6,  6, 7, 8,  8,  9,  9,  10, 7,  7,  8,  8,  9,  9,  10, 10,
    8,  8, 9, 9,  10, 10, 10, 11, 9,  8,  9,  9,  10, 10, 11, 11,
    10, 9, 9, 10, 10, 11, 12, 12, 11, 10, 10, 10, 11, 11, 12, 12,
};

// Codebook 8 (64 entries, 2-tuple unsigned, LAV=7).
const codes_8 = [_]u32{
    14,  5,   16,  48,  111,  241, 506, 1022, 3,    0,   4,   18,   44,
    106, 117, 248, 15,  2,    6,   20,  46,   105,  114, 245, 47,   17,
    19,  42,  50,  108, 236,  250, 113, 43,   45,   49,  109, 112,  242,
    505, 239, 104, 51,  107,  110, 238, 249,  1020, 504, 116, 115,  237,
    240, 246, 502, 509, 1021, 243, 244, 247,  503,  507, 508, 1023,
};
const lengths_8 = [_]u8{
    5, 4, 5, 6,  7, 8, 9, 10, 4, 3, 4, 5, 6,  7, 7, 8, 5, 4, 4, 5,  6, 7,
    7, 8, 6, 5,  5, 6, 6, 7,  8, 8, 7, 6, 6,  6, 7, 7, 8, 9, 8, 7,  6, 7,
    7, 8, 8, 10, 9, 7, 7, 8,  8, 8, 9, 9, 10, 8, 8, 8, 9, 9, 9, 10,
};

// Codebook 9 (169 entries, 2-tuple unsigned, LAV=12).
const codes_9 = [_]u32{
    0,     5,     55,    231,   478,   974,  985,   1992,  1997,  4040,  4061,
    8164,  8172,  4,     12,    53,    114,  234,   237,   482,   977,   979,
    992,   2008,  4047,  4053,  54,    52,   113,   232,   236,   481,   975,
    989,   987,   2000,  4039,  4052,  4068, 230,   112,   233,   477,   483,
    978,   988,   1996,  1994,  2014,  4056, 4074,  8155,  479,   235,   476,
    486,   981,   990,   1995,  2013,  2012, 4045,  4066,  4071,  8161,  976,
    480,   484,   982,   1989,  2001,  2011, 4050,  2016,  4057,  4075,  8163,
    8169,  1988,  485,   983,   1990,  1999, 2010,  4043,  4058,  4067,  4073,
    8166,  8179,  8183,  2003,  984,   993,  2004,  2009,  4051,  4062,  8157,
    8153,  8162,  8170,  8177,  8182,  2002, 980,   986,   1991,  2007,  2018,
    4046,  4059,  8152,  8174,  16368, 8180, 16370, 2017,  991,   1993,  2006,
    4042,  4048,  4069,  4070,  8171,  8175, 16371, 16372, 16373, 4064,  1998,
    2005,  4038,  4049,  4065,  8160,  8168, 8176,  16369, 16376, 16374, 32764,
    4072,  2015,  4041,  4055,  4060,  8156, 8159,  8173,  8181,  16377, 16379,
    32765, 32766, 8167,  4044,  4054,  4063, 8158,  8154,  8165,  8178,  16378,
    16375, 16380, 16381, 32767,
};
const lengths_9 = [_]u8{
    1,  3,  6,  8,  9,  10, 10, 11, 11, 12, 12, 13, 13, 3,  4,  6,  7,  8,  8,
    9,  10, 10, 10, 11, 12, 12, 6,  6,  7,  8,  8,  9,  10, 10, 10, 11, 12, 12,
    12, 8,  7,  8,  9,  9,  10, 10, 11, 11, 11, 12, 12, 13, 9,  8,  9,  9,  10,
    10, 11, 11, 11, 12, 12, 12, 13, 10, 9,  9,  10, 11, 11, 11, 12, 11, 12, 12,
    13, 13, 11, 9,  10, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 11, 10, 10, 11,
    11, 12, 12, 13, 13, 13, 13, 13, 13, 11, 10, 10, 11, 11, 11, 12, 12, 13, 13,
    14, 13, 14, 11, 10, 11, 11, 12, 12, 12, 12, 13, 13, 14, 14, 14, 12, 11, 11,
    12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 12, 11, 12, 12, 12, 13, 13, 13, 13,
    14, 14, 15, 15, 13, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15,
};

// Codebook 10 (169 entries, 2-tuple unsigned, LAV=12).
const codes_10 = [_]u32{
    34,   8,    29,  38,  95,  211, 463,  976,  983,  1005, 2032, 2038, 4093,
    7,    0,    1,   9,   32,  84,  96,   213,  220,  468,  973,  990,  2023,
    28,   2,    6,   12,  30,  40,  91,   205,  217,  462,  476,  985,  1009,
    37,   11,   10,  13,  36,  87,  97,   204,  221,  460,  478,  979,  999,
    93,   33,   31,  35,  39,  89,  100,  216,  223,  466,  482,  989,  1006,
    209,  85,   41,  86,  88,  98,  206,  224,  226,  474,  980,  995,  2027,
    457,  94,   90,  92,  99,  202, 218,  455,  458,  480,  987,  1000, 2028,
    483,  210,  203, 208, 215, 219, 454,  469,  472,  970,  986,  2026, 2033,
    481,  212,  207, 214, 222, 225, 464,  470,  977,  981,  1010, 2030, 2043,
    1001, 461,  456, 459, 465, 471, 479,  975,  992,  1007, 2022, 2040, 4090,
    1003, 477,  467, 473, 475, 978, 972,  988,  1002, 2029, 2035, 2041, 4089,
    2034, 974,  484, 971, 984, 982, 994,  997,  2024, 2036, 2037, 2039, 4091,
    2042, 1004, 991, 993, 996, 998, 1008, 2025, 2031, 4088, 4094, 4092, 4095,
};
const lengths_10 = [_]u8{
    6,  5,  6,  6,  7,  8,  9,  10, 10, 10, 11, 11, 12, 5,  4,  4,  5,  6,  7,
    7,  8,  8,  9,  10, 10, 11, 6,  4,  5,  5,  6,  6,  7,  8,  8,  9,  9,  10,
    10, 6,  5,  5,  5,  6,  7,  7,  8,  8,  9,  9,  10, 10, 7,  6,  6,  6,  6,
    7,  7,  8,  8,  9,  9,  10, 10, 8,  7,  6,  7,  7,  7,  8,  8,  8,  9,  10,
    10, 11, 9,  7,  7,  7,  7,  8,  8,  9,  9,  9,  10, 10, 11, 9,  8,  8,  8,
    8,  8,  9,  9,  9,  10, 10, 11, 11, 9,  8,  8,  8,  8,  8,  9,  9,  10, 10,
    10, 11, 11, 10, 9,  9,  9,  9,  9,  9,  10, 10, 10, 11, 11, 12, 10, 9,  9,
    9,  9,  10, 10, 10, 10, 11, 11, 11, 12, 11, 10, 9,  10, 10, 10, 10, 10, 11,
    11, 11, 11, 12, 11, 10, 10, 10, 10, 10, 10, 11, 11, 12, 12, 12, 12,
};

// Codebook 11 (289 entries, 2-tuple unsigned with escape, LAV=16).
const codes_11 = [_]u32{
    0,    6,    25,   61,   156,  198,  423,  912,  962,  991,  2022, 2035,
    4091, 2028, 4090, 4094, 910,  5,    1,    8,    20,   55,   66,   146,
    175,  401,  421,  437,  926,  960,  930,  973,  2006, 174,  23,   7,
    9,    24,   57,   64,   142,  163,  184,  409,  428,  449,  945,  918,
    958,  970,  157,  60,   21,   22,   26,   59,   68,   145,  165,  190,
    406,  430,  441,  929,  913,  933,  981,  148,  154,  54,   56,   58,
    65,   140,  155,  176,  195,  414,  427,  444,  927,  911,  937,  975,
    147,  191,  62,   63,   67,   69,   158,  167,  185,  404,  418,  442,
    451,  934,  935,  955,  980,  159,  416,  143,  141,  144,  152,  166,
    182,  196,  415,  431,  447,  921,  959,  948,  969,  999,  168,  438,
    171,  164,  170,  178,  194,  197,  408,  420,  440,  908,  932,  964,
    966,  989,  1000, 173,  943,  402,  189,  188,  398,  407,  410,  419,
    433,  909,  920,  951,  979,  977,  987,  2013, 180,  990,  425,  411,
    412,  417,  426,  429,  435,  907,  946,  952,  974,  993,  992,  2002,
    2021, 183,  2019, 443,  424,  422,  432,  434,  439,  923,  922,  954,
    949,  982,  2007, 996,  2008, 2026, 186,  2024, 928,  445,  436,  906,
    452,  914,  938,  944,  956,  983,  2004, 2012, 2011, 2005, 2032, 193,
    2043, 968,  931,  917,  925,  940,  942,  965,  984,  994,  998,  2020,
    2023, 2016, 2025, 2039, 400,  2034, 915,  446,  448,  916,  919,  941,
    963,  961,  978,  2010, 2009, 2015, 2027, 2036, 2042, 405,  2040, 957,
    924,  939,  936,  947,  953,  976,  995,  997,  2018, 2014, 2029, 2033,
    2041, 2044, 403,  4093, 988,  950,  967,  972,  971,  985,  986,  2003,
    2017, 2030, 2031, 2037, 2038, 4092, 4095, 413,  450,  181,  161,  150,
    151,  149,  153,  160,  162,  172,  169,  177,  179,  187,  192,  399,
    4,
};
const lengths_11 = [_]u8{
    4,  5,  6,  7,  8,  8,  9,  10, 10, 10, 11, 11, 12, 11, 12, 12, 10, 5,  4,
    5,  6,  7,  7,  8,  8,  9,  9,  9,  10, 10, 10, 10, 11, 8,  6,  5,  5,  6,
    7,  7,  8,  8,  8,  9,  9,  9,  10, 10, 10, 10, 8,  7,  6,  6,  6,  7,  7,
    8,  8,  8,  9,  9,  9,  10, 10, 10, 10, 8,  8,  7,  7,  7,  7,  8,  8,  8,
    8,  9,  9,  9,  10, 10, 10, 10, 8,  8,  7,  7,  7,  7,  8,  8,  8,  9,  9,
    9,  9,  10, 10, 10, 10, 8,  9,  8,  8,  8,  8,  8,  8,  8,  9,  9,  9,  10,
    10, 10, 10, 10, 8,  9,  8,  8,  8,  8,  8,  8,  9,  9,  9,  10, 10, 10, 10,
    10, 10, 8,  10, 9,  8,  8,  9,  9,  9,  9,  9,  10, 10, 10, 10, 10, 10, 11,
    8,  10, 9,  9,  9,  9,  9,  9,  9,  10, 10, 10, 10, 10, 10, 11, 11, 8,  11,
    9,  9,  9,  9,  9,  9,  10, 10, 10, 10, 10, 11, 10, 11, 11, 8,  11, 10, 9,
    9,  10, 9,  10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 8,  11, 10, 10, 10, 10,
    10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 9,  11, 10, 9,  9,  10, 10, 10,
    10, 10, 10, 11, 11, 11, 11, 11, 11, 9,  11, 10, 10, 10, 10, 10, 10, 10, 10,
    10, 11, 11, 11, 11, 11, 11, 9,  12, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11,
    11, 11, 11, 12, 12, 9,  9,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,
    8,  8,  9,  5,
};

// Scalefactor differential Huffman codebook (121 entries, index = delta + 60).
pub const scalefactor_codes = [_]u32{
    262120, 262118, 262119, 262117, 524277, 524273, 524269, 524278, 524270,
    524271, 524272, 524284, 524285, 524287, 524286, 524279, 524280, 524283,
    524281, 262116, 524282, 262115, 131055, 131056, 65525,  131054, 65522,
    65523,  65524,  65521,  32758,  32759,  16377,  16373,  16375,  16371,
    16374,  16370,  8183,   8181,   4089,   4087,   4086,   2041,   4084,
    2040,   1017,   1015,   1013,   504,    503,    250,    248,    246,
    121,    58,     56,     26,     11,     4,      0,      10,     12,
    27,     57,     59,     120,    122,    247,    249,    502,    505,
    1012,   1014,   1016,   2037,   2036,   2038,   2039,   4085,   4088,
    8180,   8182,   8184,   16376,  16372,  65520,  32756,  65526,  32757,
    262114, 524249, 524250, 524251, 524252, 524253, 524254, 524248, 524242,
    524243, 524244, 524245, 524246, 524274, 524255, 524263, 524264, 524265,
    524266, 524267, 524262, 524256, 524257, 524258, 524259, 524260, 524261,
    524247, 524268, 524276, 524275,
};
pub const scalefactor_lengths = [_]u8{
    18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 18, 19, 18, 17, 17, 16, 17, 16, 16, 16, 16, 15, 15, 14, 14, 14, 14,
    14, 14, 13, 13, 12, 12, 12, 11, 12, 11, 10, 10, 10, 9,  9,  8,  8,  8,
    7,  6,  6,  5,  4,  3,  1,  4,  4,  5,  6,  6,  7,  7,  8,  8,  9,  9,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 13, 13, 13, 14, 14, 16, 15, 16, 15,
    18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
};

pub const spectral_tables = [11]HuffmanTable{
    .{ .codes = &codes_1, .lengths = &lengths_1 },
    .{ .codes = &codes_2, .lengths = &lengths_2 },
    .{ .codes = &codes_3, .lengths = &lengths_3 },
    .{ .codes = &codes_4, .lengths = &lengths_4 },
    .{ .codes = &codes_5, .lengths = &lengths_5 },
    .{ .codes = &codes_6, .lengths = &lengths_6 },
    .{ .codes = &codes_7, .lengths = &lengths_7 },
    .{ .codes = &codes_8, .lengths = &lengths_8 },
    .{ .codes = &codes_9, .lengths = &lengths_9 },
    .{ .codes = &codes_10, .lengths = &lengths_10 },
    .{ .codes = &codes_11, .lengths = &lengths_11 },
};

/// Bit length of the all-zero tuple codeword for each spectral codebook `0..11`.
pub const zero_codeword_len: [12]u8 = blk: {
    var tbl: [12]u8 = @splat(0);
    for (1..12) |cb| {
        const meta = codebook_meta[cb];
        var sym: usize = 0;
        if (!meta.unsigned_values) {
            for (0..meta.dimension) |_| {
                sym = sym * meta.alphabet + meta.largest_abs_value;
            }
        }
        tbl[cb] = spectral_tables[cb - 1].lengths[sym];
    }
    break :blk tbl;
};

/// Exact bit cost of encoding `line_count` all-zero coefficients with `codebook` (`0..11`).
pub inline fn zeroBandBits(codebook: u4, line_count: usize) u32 {
    if (codebook == 0) return 0;
    const tuples: u32 = @intCast(if (codebook <= 4) line_count >> 2 else line_count >> 1);
    return tuples * zero_codeword_len[codebook];
}

pub fn scalefactorDeltaBits(delta: i32) u32 {
    std.debug.assert(delta >= -60 and delta <= 60);
    return scalefactor_lengths[@intCast(delta + 60)];
}

pub fn writeScalefactorDelta(bw: *bit_writer.BitWriter, delta: i32) bit_writer.Error!void {
    std.debug.assert(delta >= -60 and delta <= 60);
    const idx: usize = @intCast(delta + 60);
    try bw.writeBits(scalefactor_codes[idx], @intCast(scalefactor_lengths[idx]));
}

inline fn escapePrefix(magnitude: u32) u5 {
    std.debug.assert(magnitude >= 16 and magnitude <= max_quantized_magnitude);
    return @intCast((31 - @as(u32, @clz(magnitude))) - 4);
}

/// Bit count for a codebook-11 escape sequence encoding `magnitude >= 16`.
pub inline fn escapeBits(magnitude: u32) u32 {
    const prefix: u32 = escapePrefix(magnitude);
    // `prefix` ones + 1 zero separator + `(prefix + 4)` remainder bits.
    return 2 * prefix + 5;
}

pub inline fn writeEscape(bw: *bit_writer.BitWriter, magnitude: u32) bit_writer.Error!void {
    const prefix = escapePrefix(magnitude);
    const width: u5 = prefix + 4;
    const base: u32 = @as(u32, 1) << width;
    const ones: u32 = (@as(u32, 1) << prefix) - 1;
    // Pack `prefix` ones + 1 zero bit + `width` remainder bits (total <= 21 bits).
    const packed_esc: u32 = (ones << (width + 1)) | (magnitude - base);
    const total_bits: u6 = @as(u6, prefix) * 2 + 5;
    try bw.writeBits(packed_esc, total_bits);
}

const lengths_3_with_signs = blk: {
    var tbl: [81]u8 = undefined;
    for (0..3) |a0| {
        for (0..3) |a1| {
            for (0..3) |a2| {
                for (0..3) |a3| {
                    const sym = ((a0 * 3 + a1) * 3 + a2) * 3 + a3;
                    const signs: u8 = @as(u8, @intFromBool(a0 != 0)) + @as(u8, @intFromBool(a1 != 0)) +
                        @as(u8, @intFromBool(a2 != 0)) + @as(u8, @intFromBool(a3 != 0));
                    tbl[sym] = lengths_3[sym] + signs;
                }
            }
        }
    }
    break :blk tbl;
};

const lengths_4_with_signs = blk: {
    var tbl: [81]u8 = undefined;
    for (0..3) |a0| {
        for (0..3) |a1| {
            for (0..3) |a2| {
                for (0..3) |a3| {
                    const sym = ((a0 * 3 + a1) * 3 + a2) * 3 + a3;
                    const signs: u8 = @as(u8, @intFromBool(a0 != 0)) + @as(u8, @intFromBool(a1 != 0)) +
                        @as(u8, @intFromBool(a2 != 0)) + @as(u8, @intFromBool(a3 != 0));
                    tbl[sym] = lengths_4[sym] + signs;
                }
            }
        }
    }
    break :blk tbl;
};

const lengths_7_with_signs = blk: {
    var tbl: [64]u8 = undefined;
    for (0..8) |a0| {
        for (0..8) |a1| {
            const sym = (a0 << 3) | a1;
            tbl[sym] = lengths_7[sym] + @as(u8, @intFromBool(a0 != 0)) + @as(u8, @intFromBool(a1 != 0));
        }
    }
    break :blk tbl;
};

const lengths_8_with_signs = blk: {
    var tbl: [64]u8 = undefined;
    for (0..8) |a0| {
        for (0..8) |a1| {
            const sym = (a0 << 3) | a1;
            tbl[sym] = lengths_8[sym] + @as(u8, @intFromBool(a0 != 0)) + @as(u8, @intFromBool(a1 != 0));
        }
    }
    break :blk tbl;
};

const lengths_9_with_signs = blk: {
    var tbl: [169]u8 = undefined;
    for (0..13) |a0| {
        for (0..13) |a1| {
            const sym = a0 * 13 + a1;
            tbl[sym] = lengths_9[sym] + @as(u8, @intFromBool(a0 != 0)) + @as(u8, @intFromBool(a1 != 0));
        }
    }
    break :blk tbl;
};

const lengths_10_with_signs = blk: {
    var tbl: [169]u8 = undefined;
    for (0..13) |a0| {
        for (0..13) |a1| {
            const sym = a0 * 13 + a1;
            tbl[sym] = lengths_10[sym] + @as(u8, @intFromBool(a0 != 0)) + @as(u8, @intFromBool(a1 != 0));
        }
    }
    break :blk tbl;
};

const lengths_11_with_signs = blk: {
    var tbl: [289]u8 = undefined;
    for (0..17) |a0| {
        for (0..17) |a1| {
            const sym = a0 * 17 + a1;
            tbl[sym] = lengths_11[sym] + @as(u8, @intFromBool(a0 != 0)) + @as(u8, @intFromBool(a1 != 0));
        }
    }
    break :blk tbl;
};

fn spectralBandBitsSingle(comptime cb: u4, values: []const i16) u32 {
    switch (cb) {
        1, 2 => {
            const lens = if (cb == 1) &lengths_1 else &lengths_2;
            var bits: u32 = 0;
            var at: usize = 0;
            while (at < values.len) : (at += 4) {
                const d0: usize = @intCast(@as(i32, values[at]) + 1);
                const d1: usize = @intCast(@as(i32, values[at + 1]) + 1);
                const d2: usize = @intCast(@as(i32, values[at + 2]) + 1);
                const d3: usize = @intCast(@as(i32, values[at + 3]) + 1);
                bits += lens[((d0 * 3 + d1) * 3 + d2) * 3 + d3];
            }
            return bits;
        },
        3, 4 => {
            const lens = if (cb == 3) &lengths_3_with_signs else &lengths_4_with_signs;
            var bits: u32 = 0;
            var at: usize = 0;
            while (at < values.len) : (at += 4) {
                const a0: usize = @abs(values[at]);
                const a1: usize = @abs(values[at + 1]);
                const a2: usize = @abs(values[at + 2]);
                const a3: usize = @abs(values[at + 3]);
                bits += lens[((a0 * 3 + a1) * 3 + a2) * 3 + a3];
            }
            return bits;
        },
        5, 6 => {
            const lens = if (cb == 5) &lengths_5 else &lengths_6;
            var bits: u32 = 0;
            var at: usize = 0;
            while (at < values.len) : (at += 2) {
                const d0: usize = @intCast(@as(i32, values[at]) + 4);
                const d1: usize = @intCast(@as(i32, values[at + 1]) + 4);
                bits += lens[d0 * 9 + d1];
            }
            return bits;
        },
        7, 8 => {
            const lens = if (cb == 7) &lengths_7_with_signs else &lengths_8_with_signs;
            var bits: u32 = 0;
            var at: usize = 0;
            while (at < values.len) : (at += 2) {
                const a0: usize = @abs(values[at]);
                const a1: usize = @abs(values[at + 1]);
                bits += lens[(a0 << 3) | a1];
            }
            return bits;
        },
        9, 10 => {
            const lens = if (cb == 9) &lengths_9_with_signs else &lengths_10_with_signs;
            var bits: u32 = 0;
            var at: usize = 0;
            while (at < values.len) : (at += 2) {
                const a0: usize = @abs(values[at]);
                const a1: usize = @abs(values[at + 1]);
                bits += lens[a0 * 13 + a1];
            }
            return bits;
        },
        11 => {
            var bits: u32 = 0;
            var at: usize = 0;
            while (at < values.len) : (at += 2) {
                const a0: u32 = @abs(values[at]);
                const a1: u32 = @abs(values[at + 1]);
                const s0: usize = @min(a0, 16);
                const s1: usize = @min(a1, 16);
                bits += lengths_11_with_signs[s0 * 17 + s1];
                if (a0 >= 16) bits += escapeBits(a0);
                if (a1 >= 16) bits += escapeBits(a1);
            }
            return bits;
        },
        else => unreachable,
    }
}

/// Fast bit count for signed codebook 1 given pre-offset symbols `d[i] = q[i] + 1` in `0..2`.
pub fn spectralBandBitsSigned1Offset(d: []const u8) u32 {
    std.debug.assert(d.len % 4 == 0);
    var bits: u32 = 0;
    var at: usize = 0;
    while (at < d.len) : (at += 4) {
        const d0: usize = d[at];
        const d1: usize = d[at + 1];
        const d2: usize = d[at + 2];
        const d3: usize = d[at + 3];
        bits += lengths_1[((d0 * 3 + d1) * 3 + d2) * 3 + d3];
    }
    return bits;
}

/// Fast bit count for unsigned codebook 3 (including sign bits) given magnitudes `m[i] = |q[i]|` in `0..2`.
pub fn spectralBandBitsUnsigned3Mag(m: []const u8) u32 {
    std.debug.assert(m.len % 4 == 0);
    var bits: u32 = 0;
    var at: usize = 0;
    while (at < m.len) : (at += 4) {
        const a0: usize = m[at];
        const a1: usize = m[at + 1];
        const a2: usize = m[at + 2];
        const a3: usize = m[at + 3];
        bits += lengths_3_with_signs[((a0 * 3 + a1) * 3 + a2) * 3 + a3];
    }
    return bits;
}

/// Fast bit count for signed codebook 5 given pre-offset symbols `d[i] = q[i] + 4` in `0..8`.
pub fn spectralBandBitsSigned5Offset(d: []const u8) u32 {
    std.debug.assert(d.len % 2 == 0);
    var bits: u32 = 0;
    var at: usize = 0;
    while (at < d.len) : (at += 2) {
        const d0: usize = d[at];
        const d1: usize = d[at + 1];
        bits += lengths_5[d0 * 9 + d1];
    }
    return bits;
}

/// Exact bit cost of a single 4-tuple `(v0, v1, v2, v3)` under codebook `cb` (`1..4`).
pub inline fn quadBits(cb: u4, v0: i16, v1: i16, v2: i16, v3: i16) u32 {
    return switch (cb) {
        1, 2 => blk: {
            std.debug.assert(@abs(v0) <= 1 and @abs(v1) <= 1 and @abs(v2) <= 1 and @abs(v3) <= 1);
            const lens = if (cb == 1) &lengths_1 else &lengths_2;
            const d0: usize = @intCast(@as(i32, v0) + 1);
            const d1: usize = @intCast(@as(i32, v1) + 1);
            const d2: usize = @intCast(@as(i32, v2) + 1);
            const d3: usize = @intCast(@as(i32, v3) + 1);
            break :blk lens[((d0 * 3 + d1) * 3 + d2) * 3 + d3];
        },
        3, 4 => blk: {
            const lens = if (cb == 3) &lengths_3_with_signs else &lengths_4_with_signs;
            const a0: usize = @abs(v0);
            const a1: usize = @abs(v1);
            const a2: usize = @abs(v2);
            const a3: usize = @abs(v3);
            std.debug.assert(a0 <= 2 and a1 <= 2 and a2 <= 2 and a3 <= 2);
            break :blk lens[((a0 * 3 + a1) * 3 + a2) * 3 + a3];
        },
        else => unreachable,
    };
}

/// Exact bit cost of a single 2-tuple `(v0, v1)` under codebook `cb` (`5..11`),
/// including sign bits and codebook-11 escape words.
pub inline fn pairBits(cb: u4, v0: i16, v1: i16) u32 {
    return switch (cb) {
        5, 6 => blk: {
            std.debug.assert(@abs(v0) <= 4 and @abs(v1) <= 4);
            const lens = if (cb == 5) &lengths_5 else &lengths_6;
            const d0: usize = @intCast(@as(i32, v0) + 4);
            const d1: usize = @intCast(@as(i32, v1) + 4);
            break :blk lens[d0 * 9 + d1];
        },
        7, 8 => blk: {
            const lens = if (cb == 7) &lengths_7_with_signs else &lengths_8_with_signs;
            const a0: usize = @abs(v0);
            const a1: usize = @abs(v1);
            std.debug.assert(a0 <= 7 and a1 <= 7);
            break :blk lens[(a0 << 3) | a1];
        },
        9, 10 => blk: {
            const lens = if (cb == 9) &lengths_9_with_signs else &lengths_10_with_signs;
            const a0: usize = @abs(v0);
            const a1: usize = @abs(v1);
            std.debug.assert(a0 <= 12 and a1 <= 12);
            break :blk lens[a0 * 13 + a1];
        },
        11 => blk: {
            const a0: u32 = @abs(v0);
            const a1: u32 = @abs(v1);
            std.debug.assert(a0 <= max_quantized_magnitude and a1 <= max_quantized_magnitude);
            const s0: usize = @min(a0, 16);
            const s1: usize = @min(a1, 16);
            var bits: u32 = lengths_11_with_signs[s0 * 17 + s1];
            if (a0 >= 16) bits += escapeBits(a0);
            if (a1 >= 16) bits += escapeBits(a1);
            break :blk bits;
        },
        else => unreachable,
    };
}

/// Returns the exact bit cost of encoding `values` with spectral `codebook` (0..11).
/// Returns `null` if any coefficient exceeds the codebook's representable range.
pub fn spectralBandBits(codebook: u4, values: []const i16) ?u32 {
    if (codebook > 11) return null;

    const max_abs: u32 = simd.absMaxI16(values);

    if (codebook == 0) return if (max_abs == 0) 0 else null;
    if (codebook == 11) {
        if (max_abs > max_quantized_magnitude) return null;
    } else if (max_abs > codebook_meta[codebook].largest_abs_value) {
        return null;
    }

    std.debug.assert(values.len % codebook_meta[codebook].dimension == 0);
    if (max_abs == 0) return zeroBandBits(codebook, values.len);

    return switch (codebook) {
        1 => spectralBandBitsSingle(1, values),
        2 => spectralBandBitsSingle(2, values),
        3 => spectralBandBitsSingle(3, values),
        4 => spectralBandBitsSingle(4, values),
        5 => spectralBandBitsSingle(5, values),
        6 => spectralBandBitsSingle(6, values),
        7 => spectralBandBitsSingle(7, values),
        8 => spectralBandBitsSingle(8, values),
        9 => spectralBandBitsSingle(9, values),
        10 => spectralBandBitsSingle(10, values),
        11 => spectralBandBitsSingle(11, values),
        else => unreachable,
    };
}

/// Accumulates exact spectral bit costs into `out_costs[min_cb .. max_cb]` for `values`
/// (with known `max_abs > 0` and `values.len % 4 == 0`), using pre-baked `lengths_*_with_signs`
/// tables to fuse paired codebooks without runtime sign counting.
inline fn accumulatePairs(
    comptime min_cb: u4,
    comptime max_cb: u4,
    values: []const i16,
    out_costs: *[12]u32,
) void {
    var c5: u32 = 0;
    var c6: u32 = 0;
    var c7: u32 = 0;
    var c8: u32 = 0;
    var c9: u32 = 0;
    var c10: u32 = 0;
    var c11: u32 = 0;
    var at: usize = 0;
    while (at < values.len) : (at += 2) {
        const v0: i32 = values[at];
        const v1: i32 = values[at + 1];
        if (min_cb <= 5 and max_cb >= 5) {
            const sym56: usize = @as(usize, @intCast(v0 + 4)) * 9 + @as(usize, @intCast(v1 + 4));
            c5 += lengths_5[sym56];
            if (max_cb >= 6) c6 += lengths_6[sym56];
        }
        if (max_cb >= 7) {
            const a0: usize = @abs(v0);
            const a1: usize = @abs(v1);
            if (min_cb <= 7) {
                const sym78 = (a0 << 3) | a1;
                c7 += lengths_7_with_signs[sym78];
                if (max_cb >= 8) c8 += lengths_8_with_signs[sym78];
            }
            if (min_cb <= 9 and max_cb >= 9) {
                const sym910 = a0 * 13 + a1;
                c9 += lengths_9_with_signs[sym910];
                if (max_cb >= 10) c10 += lengths_10_with_signs[sym910];
            }
            if (max_cb >= 11) {
                c11 += lengths_11_with_signs[a0 * 17 + a1];
            }
        }
    }
    if (min_cb <= 5 and max_cb >= 5) out_costs[5] += c5;
    if (min_cb <= 6 and max_cb >= 6) out_costs[6] += c6;
    if (min_cb <= 7 and max_cb >= 7) out_costs[7] += c7;
    if (min_cb <= 8 and max_cb >= 8) out_costs[8] += c8;
    if (min_cb <= 9 and max_cb >= 9) out_costs[9] += c9;
    if (min_cb <= 10 and max_cb >= 10) out_costs[10] += c10;
    if (max_cb >= 11) out_costs[11] += c11;
}

/// When `fast == true`, accumulates only the nearest 3 legal codebooks (`min_cb .. min(11, min_cb + 2)`);
/// when `fast == false`, accumulates all legal codebooks (`min_cb .. 11`).
pub fn accumulateSpectralBandBits(
    comptime fast: bool,
    values: []const i16,
    max_abs: u32,
    out_costs: *[12]u32,
) void {
    std.debug.assert(max_abs > 0 and max_abs <= max_quantized_magnitude);
    std.debug.assert(values.len % 4 == 0);

    if (max_abs <= 1) {
        var c1: u32 = 0;
        var c2: u32 = 0;
        var c3: u32 = 0;
        var c4: u32 = 0;
        var at: usize = 0;
        while (at < values.len) : (at += 4) {
            const v0: i32 = values[at];
            const v1: i32 = values[at + 1];
            const v2: i32 = values[at + 2];
            const v3: i32 = values[at + 3];
            const d0: usize = @intCast(v0 + 1);
            const d1: usize = @intCast(v1 + 1);
            const d2: usize = @intCast(v2 + 1);
            const d3: usize = @intCast(v3 + 1);
            const sym_s = ((d0 * 3 + d1) * 3 + d2) * 3 + d3;
            c1 += lengths_1[sym_s];
            c2 += lengths_2[sym_s];

            const a0: usize = @abs(v0);
            const a1: usize = @abs(v1);
            const a2: usize = @abs(v2);
            const a3: usize = @abs(v3);
            const sym_u = ((a0 * 3 + a1) * 3 + a2) * 3 + a3;
            c3 += lengths_3_with_signs[sym_u];
            if (!fast) c4 += lengths_4_with_signs[sym_u];
        }
        out_costs[1] += c1;
        out_costs[2] += c2;
        out_costs[3] += c3;
        if (fast) return;
        out_costs[4] += c4;
        accumulatePairs(5, 11, values, out_costs);
        return;
    }

    if (max_abs <= 2) {
        var c3: u32 = 0;
        var c4: u32 = 0;
        var at: usize = 0;
        while (at < values.len) : (at += 4) {
            const a0: usize = @abs(values[at]);
            const a1: usize = @abs(values[at + 1]);
            const a2: usize = @abs(values[at + 2]);
            const a3: usize = @abs(values[at + 3]);
            const sym_u = ((a0 * 3 + a1) * 3 + a2) * 3 + a3;
            c3 += lengths_3_with_signs[sym_u];
            c4 += lengths_4_with_signs[sym_u];
        }
        out_costs[3] += c3;
        out_costs[4] += c4;
        if (fast) {
            out_costs[5] += spectralBandBitsSingle(5, values);
            return;
        }
        accumulatePairs(5, 11, values, out_costs);
        return;
    }

    if (max_abs <= 4) {
        accumulatePairs(5, if (fast) 7 else 11, values, out_costs);
        return;
    }
    if (max_abs <= 7) {
        accumulatePairs(7, if (fast) 9 else 11, values, out_costs);
        return;
    }
    if (max_abs <= 12) {
        accumulatePairs(9, 11, values, out_costs);
        return;
    }
    if (max_abs <= 15) {
        accumulatePairs(11, 11, values, out_costs);
        return;
    }

    out_costs[11] += spectralBandBitsSingle(11, values);
}

/// Returns the minimum spectral bit cost across `min_cb` (when `fast_cb == true`)
/// or across `min_cb .. min(11, min_cb + 2)` (when `fast_cb == false`) in a fused pass.
pub fn bestSpectralBandBitsNear(
    comptime fast_cb: bool,
    values: []const i16,
    max_abs: u32,
) u32 {
    if (max_abs == 0) return 0;
    const min_cb = minCodebookForMaxAbs(max_abs);
    if (fast_cb) {
        return switch (min_cb) {
            1 => spectralBandBitsSingle(1, values),
            3 => spectralBandBitsSingle(3, values),
            5 => spectralBandBitsSingle(5, values),
            7 => spectralBandBitsSingle(7, values),
            9 => spectralBandBitsSingle(9, values),
            11 => spectralBandBitsSingle(11, values),
            else => unreachable,
        };
    }

    var costs: [12]u32 = @splat(0);
    accumulateSpectralBandBits(true, values, max_abs, &costs);
    const max_try: u4 = @min(@as(u4, 11), min_cb + 2);
    var best: u32 = costs[min_cb];
    var cb: u4 = min_cb + 1;
    while (cb <= max_try) : (cb += 1) {
        if (costs[cb] < best) best = costs[cb];
        if (cb == 11) break;
    }
    return best;
}

fn writeSigned4(bw: *bit_writer.BitWriter, codes: []const u32, lens: []const u8, values: []const i16) bit_writer.Error!void {
    var at: usize = 0;
    while (at < values.len) : (at += 4) {
        const d0: usize = @intCast(@as(i32, values[at]) + 1);
        const d1: usize = @intCast(@as(i32, values[at + 1]) + 1);
        const d2: usize = @intCast(@as(i32, values[at + 2]) + 1);
        const d3: usize = @intCast(@as(i32, values[at + 3]) + 1);
        const sym = ((d0 * 3 + d1) * 3 + d2) * 3 + d3;
        try bw.writeBits(codes[sym], @intCast(lens[sym]));
    }
}

fn writeUnsigned4(bw: *bit_writer.BitWriter, codes: []const u32, lens: []const u8, values: []const i16) bit_writer.Error!void {
    var at: usize = 0;
    while (at < values.len) : (at += 4) {
        const v0 = values[at];
        const v1 = values[at + 1];
        const v2 = values[at + 2];
        const v3 = values[at + 3];
        const sym = ((@as(usize, @abs(v0)) * 3 + @as(usize, @abs(v1))) * 3 + @as(usize, @abs(v2))) * 3 + @as(usize, @abs(v3));
        var word: u32 = codes[sym];
        var nbits: u6 = @intCast(lens[sym]);
        if (v0 != 0) {
            word = (word << 1) | @intFromBool(v0 < 0);
            nbits += 1;
        }
        if (v1 != 0) {
            word = (word << 1) | @intFromBool(v1 < 0);
            nbits += 1;
        }
        if (v2 != 0) {
            word = (word << 1) | @intFromBool(v2 < 0);
            nbits += 1;
        }
        if (v3 != 0) {
            word = (word << 1) | @intFromBool(v3 < 0);
            nbits += 1;
        }
        try bw.writeBits(word, nbits);
    }
}

fn writeSigned2(bw: *bit_writer.BitWriter, codes: []const u32, lens: []const u8, values: []const i16) bit_writer.Error!void {
    var at: usize = 0;
    while (at < values.len) : (at += 2) {
        const d0: usize = @intCast(@as(i32, values[at]) + 4);
        const d1: usize = @intCast(@as(i32, values[at + 1]) + 4);
        const sym = d0 * 9 + d1;
        try bw.writeBits(codes[sym], @intCast(lens[sym]));
    }
}

fn writeUnsigned2(
    comptime alphabet: usize,
    bw: *bit_writer.BitWriter,
    codes: []const u32,
    lens: []const u8,
    values: []const i16,
) bit_writer.Error!void {
    var at: usize = 0;
    while (at < values.len) : (at += 2) {
        const v0 = values[at];
        const v1 = values[at + 1];
        const a0: usize = @abs(v0);
        const a1: usize = @abs(v1);
        const sym = if (alphabet == 8) (a0 << 3) | a1 else a0 * alphabet + a1;
        var word: u32 = codes[sym];
        var nbits: u6 = @intCast(lens[sym]);
        if (v0 != 0) {
            word = (word << 1) | @intFromBool(v0 < 0);
            nbits += 1;
        }
        if (v1 != 0) {
            word = (word << 1) | @intFromBool(v1 < 0);
            nbits += 1;
        }
        try bw.writeBits(word, nbits);
    }
}

/// Emits the Huffman codewords, sign bits, and escape codes for `values` using `codebook` (1..11).
pub fn writeSpectralBand(
    bw: *bit_writer.BitWriter,
    codebook: u4,
    values: []const i16,
) bit_writer.Error!void {
    if (codebook == 0 or codebook == 14 or codebook == 15) return;
    std.debug.assert(codebook >= 1 and codebook <= 11);
    std.debug.assert(values.len % codebook_meta[codebook].dimension == 0);

    switch (codebook) {
        1 => try writeSigned4(bw, &codes_1, &lengths_1, values),
        2 => try writeSigned4(bw, &codes_2, &lengths_2, values),
        3 => try writeUnsigned4(bw, &codes_3, &lengths_3, values),
        4 => try writeUnsigned4(bw, &codes_4, &lengths_4, values),
        5 => try writeSigned2(bw, &codes_5, &lengths_5, values),
        6 => try writeSigned2(bw, &codes_6, &lengths_6, values),
        7 => try writeUnsigned2(8, bw, &codes_7, &lengths_7, values),
        8 => try writeUnsigned2(8, bw, &codes_8, &lengths_8, values),
        9 => try writeUnsigned2(13, bw, &codes_9, &lengths_9, values),
        10 => try writeUnsigned2(13, bw, &codes_10, &lengths_10, values),
        11 => {
            var at: usize = 0;
            while (at < values.len) : (at += 2) {
                const v0 = values[at];
                const v1 = values[at + 1];
                const a0: u32 = @abs(v0);
                const a1: u32 = @abs(v1);
                const s0: usize = @min(a0, 16);
                const s1: usize = @min(a1, 16);
                const sym = s0 * 17 + s1;
                var word: u32 = codes_11[sym];
                var nbits: u6 = @intCast(lengths_11[sym]);
                if (v0 != 0) {
                    word = (word << 1) | @intFromBool(v0 < 0);
                    nbits += 1;
                }
                if (v1 != 0) {
                    word = (word << 1) | @intFromBool(v1 < 0);
                    nbits += 1;
                }
                try bw.writeBits(word, nbits);
                if (a0 >= 16) try writeEscape(bw, a0);
                if (a1 >= 16) try writeEscape(bw, a1);
            }
        },
        else => unreachable,
    }
}

/// Returns the minimum valid spectral codebook (0..11) for a band with given `max_abs`.
pub fn minCodebookForMaxAbs(max_abs: u32) u4 {
    if (max_abs == 0) return 0;
    if (max_abs <= 1) return 1;
    if (max_abs <= 2) return 3;
    if (max_abs <= 4) return 5;
    if (max_abs <= 7) return 7;
    if (max_abs <= 12) return 9;
    return 11;
}

test "all ISO AAC Huffman codebooks satisfy the exact Kraft completeness identity" {
    const checkKraft = struct {
        fn check(lengths: []const u8) !void {
            var max_len: u6 = 0;
            for (lengths) |l| {
                try std.testing.expect(l >= 1 and l <= 20);
                if (l > max_len) max_len = @intCast(l);
            }
            var sum: u64 = 0;
            for (lengths) |l| {
                sum += @as(u64, 1) << @intCast(max_len - l);
            }
            try std.testing.expectEqual(@as(u64, 1) << max_len, sum);
        }
    }.check;

    for (spectral_tables) |tbl| {
        try std.testing.expectEqual(tbl.codes.len, tbl.lengths.len);
        try checkKraft(tbl.lengths);
    }
    try std.testing.expectEqual(scalefactor_codes.len, scalefactor_lengths.len);
    try checkKraft(&scalefactor_lengths);
}

test "spectralBandBits matches exact BitWriter emitted bit count across all codebooks" {
    const cases = [_]struct { cb: u4, vals: [8]i16 }{
        .{ .cb = 1, .vals = .{ 0, 1, -1, 0, -1, 0, 1, -1 } },
        .{ .cb = 2, .vals = .{ 1, -1, 1, 0, 0, 0, -1, 1 } },
        .{ .cb = 3, .vals = .{ 0, 2, -2, 1, -1, 0, 2, -2 } },
        .{ .cb = 4, .vals = .{ 2, -2, 1, -1, 2, 0, -1, 2 } },
        .{ .cb = 5, .vals = .{ 0, 4, -4, 3, -2, 1, 0, -3 } },
        .{ .cb = 6, .vals = .{ -4, 4, 2, -2, 3, -1, 1, 0 } },
        .{ .cb = 7, .vals = .{ 0, 7, -6, 5, -3, 2, 1, -7 } },
        .{ .cb = 8, .vals = .{ 7, -7, 4, -5, 6, -1, 0, 3 } },
        .{ .cb = 9, .vals = .{ 0, 12, -11, 8, -9, 3, -1, 12 } },
        .{ .cb = 10, .vals = .{ 12, -12, 7, -6, 10, -2, 0, 9 } },
        .{ .cb = 11, .vals = .{ 0, 16, -17, 31, -32, 255, -1024, 8191 } },
    };

    var buf: [256]u8 = undefined;
    for (cases) |tc| {
        const expected = spectralBandBits(tc.cb, &tc.vals).?;
        var bw = bit_writer.BitWriter.init(&buf);
        try writeSpectralBand(&bw, tc.cb, &tc.vals);
        try std.testing.expectEqual(@as(usize, expected), bw.totalBitsWritten());

        // Verify per-tuple helpers match `spectralBandBits` exactly.
        var tuple_sum: u32 = 0;
        if (tc.cb <= 4) {
            tuple_sum += quadBits(tc.cb, tc.vals[0], tc.vals[1], tc.vals[2], tc.vals[3]);
            tuple_sum += quadBits(tc.cb, tc.vals[4], tc.vals[5], tc.vals[6], tc.vals[7]);
        } else {
            var i: usize = 0;
            while (i < tc.vals.len) : (i += 2) {
                tuple_sum += pairBits(tc.cb, tc.vals[i], tc.vals[i + 1]);
            }
        }
        try std.testing.expectEqual(expected, tuple_sum);
    }

    // Verify range rejection for out-of-range codebooks.
    const big = [_]i16{ 0, 0, 0, 5 };
    try std.testing.expect(spectralBandBits(1, &big) == null);
    try std.testing.expect(spectralBandBits(3, &big) == null);
    try std.testing.expect(spectralBandBits(5, &big) == null);
    try std.testing.expect(spectralBandBits(7, &big) != null);
}

test "fused accumulateSpectralBandBits, bestSpectralBandBitsNear, and zeroBandBits match spectralBandBits" {
    // 1. All-zero band across all codebooks 0..11.
    const zeros: [16]i16 = @splat(0);
    for (0..12) |cb_i| {
        const cb: u4 = @intCast(cb_i);
        try std.testing.expectEqual(spectralBandBits(cb, &zeros).?, zeroBandBits(cb, zeros.len));
    }

    // 2. Every magnitude regime: LAV 1, 2, 4, 7, 12, 15 (no escape), and >15 (escape).
    const regimes = [_][8]i16{
        .{ 0, 1, -1, 0, -1, 1, 0, 1 },
        .{ 2, -2, 0, 1, -1, 2, 0, -2 },
        .{ 4, -3, 0, 2, -4, 1, -2, 3 },
        .{ 7, -6, 0, 5, -7, 3, -1, 4 },
        .{ 12, -11, 0, 8, -12, 5, -3, 9 },
        .{ 15, -14, 0, 13, -15, 7, -2, 15 },
        .{ 0, 16, -17, 35, -32, 255, -1024, 8191 },
    };

    for (regimes) |vals| {
        var max_abs: u32 = 0;
        for (vals) |v| max_abs = @max(max_abs, @abs(v));
        const min_cb = minCodebookForMaxAbs(max_abs);

        // Full 11-CB accumulation
        var full_costs: [12]u32 = @splat(0);
        accumulateSpectralBandBits(false, &vals, max_abs, &full_costs);
        var cb: u4 = min_cb;
        while (cb <= 11) : (cb += 1) {
            try std.testing.expectEqual(spectralBandBits(cb, &vals).?, full_costs[cb]);
            if (cb == 11) break;
        }

        // Fast 3-CB accumulation
        var fast_costs: [12]u32 = @splat(0);
        accumulateSpectralBandBits(true, &vals, max_abs, &fast_costs);
        const max_fast: u4 = @min(@as(u4, 11), min_cb + 2);
        var expected_best: u32 = std.math.maxInt(u32);
        cb = min_cb;
        while (cb <= max_fast) : (cb += 1) {
            const exact = spectralBandBits(cb, &vals).?;
            try std.testing.expectEqual(exact, fast_costs[cb]);
            if (exact < expected_best) expected_best = exact;
            if (cb == 11) break;
        }

        try std.testing.expectEqual(spectralBandBits(min_cb, &vals).?, bestSpectralBandBitsNear(true, &vals, max_abs));
        try std.testing.expectEqual(expected_best, bestSpectralBandBitsNear(false, &vals, max_abs));
    }

    // 3. Packed writeEscape exact bit patterns for boundary magnitudes 16, 35, 8191.
    {
        var buf: [8]u8 = undefined;
        var bw = bit_writer.BitWriter.init(&buf);
        try writeEscape(&bw, 16); // 0_0000 (5 bits)
        try writeEscape(&bw, 35); // 1_0_00011 (7 bits)
        try writeEscape(&bw, 8191); // 11111111_0_111111111111 (21 bits) -> total 33 bits
        try std.testing.expectEqual(@as(usize, 5 + 7 + 21), bw.totalBitsWritten());
        const out = try bw.finish();
        // Bits: 00000_100 | 0011_1111 | 1111_0_111 | 1111_1111 | 1_0000000
        try std.testing.expectEqualSlices(u8, &.{ 0x04, 0x3F, 0xF7, 0xFF, 0x80 }, out);
    }
}
