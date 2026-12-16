//! Compare the EXL3 decode GEMV on Level Zero with the fp64 host oracle on one real
//! checkpoint tile (mul1, halves 8): exl3_xform_h -> exl3_decode2_h -> exl3_yscale_h
//! from fn_exl3.cl, X = all ones so Y == the effective weight.
const std = @import("std");
const ze = @import("ze");
const core = @import("core");

const fixture_bytes = @embedFile("exl3_qwen4_tile");

fn header() struct { halves: u16, k: usize, n: usize, tr_len: usize } {
    const halves: u16 = @intCast(std.mem.readInt(u32, fixture_bytes[0..4], .little));
    const k = std.mem.readInt(u32, fixture_bytes[4..8], .little);
    const n = std.mem.readInt(u32, fixture_bytes[8..12], .little);
    const tr_len = std.mem.readInt(u32, fixture_bytes[12..16], .little);
    return .{ .halves = halves, .k = k, .n = n, .tr_len = tr_len };
}

pub fn main(init: std.process.Init) !void {
    _ = init;
    const hdr = header();
    const tr = fixture_bytes[16 .. 16 + hdr.tr_len];
    const suh = fixture_bytes[16 + hdr.tr_len ..][0 .. hdr.k * 2];
    const svh = fixture_bytes[16 + hdr.tr_len + hdr.k * 2 ..][0 .. hdr.n * 2];
    std.debug.print("tile: halves={d} K={d} N={d}\n", .{ hdr.halves, hdr.k, hdr.n });

    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const tr_u16 = try a.alloc(u16, tr.len / 2);
    @memcpy(std.mem.sliceAsBytes(tr_u16), tr);
    const suh_f16 = try a.alloc(f16, hdr.k);
    const svh_f16 = try a.alloc(f16, hdr.n);
    for (suh_f16, 0..) |*v, i| {
        v.* = @bitCast(std.mem.readInt(u16, suh[i * 2 ..][0..2], .little));
    }
    for (svh_f16, 0..) |*v, i| {
        v.* = @bitCast(std.mem.readInt(u16, svh[i * 2 ..][0..2], .little));
    }
    const want = try a.alloc(f64, hdr.k * hdr.n);
    const scratch = try a.alloc(f64, 2 * hdr.k * hdr.n);
    const w: core.exl3_format.Width = .{ .halves = hdr.halves };
    core.exl3_format.dequantize(w, .mul1, std.mem.bytesAsSlice(i16, tr_u16), hdr.k / 16, hdr.n / 16, suh_f16, svh_f16, want, scratch);

    var gpu = try ze.Gpu.open(try @import("device_id").detectDeviceId());
    defer gpu.close();
    const module = try gpu.module(&@import("image").flashnext_exl3);
    const xform = try gpu.kernel(module, "exl3_xform_h");
    const decode = try gpu.kernel(module, "exl3_decode2_h");
    const yscale = try gpu.kernel(module, "exl3_yscale_h");
    try ze.check(gpu.api.zeKernelSetGroupSize(xform, 16, 1, 1));
    try ze.check(gpu.api.zeKernelSetGroupSize(decode, 16, 1, 1));
    try ze.check(gpu.api.zeKernelSetGroupSize(yscale, 16, 1, 1));

    const x_host = try a.alloc(u8, hdr.k * 2);
    for (0..hdr.k) |i| std.mem.writeInt(u16, x_host[i * 2 ..][0..2], 0x3C00, .little);
    const y_host = try a.alloc(u8, hdr.n * 2);

    const x_dev: *anyopaque = try gpu.deviceAlloc(hdr.k * 2);
    const xt_dev: *anyopaque = try gpu.deviceAlloc(hdr.k * 2);
    const tr_dev: *anyopaque = try gpu.deviceAlloc(tr.len);
    const suh_dev: *anyopaque = try gpu.deviceAlloc(suh.len);
    const svh_dev: *anyopaque = try gpu.deviceAlloc(svh.len);
    const y_dev: *anyopaque = try gpu.deviceAlloc(hdr.n * 2);
    const staging: [*]u8 = @ptrCast(try gpu.hostAlloc(@max(x_host.len, y_host.len)));
    const list = try gpu.immediate(0, 0);
    const api = gpu.api;

    try ze.check(api.zeCommandListAppendMemoryCopy(list, x_dev, x_host.ptr, x_host.len, null, 0, null));
    try ze.check(api.zeCommandListAppendMemoryCopy(list, tr_dev, tr.ptr, tr.len, null, 0, null));
    try ze.check(api.zeCommandListAppendMemoryCopy(list, suh_dev, suh.ptr, suh.len, null, 0, null));
    try ze.check(api.zeCommandListAppendMemoryCopy(list, svh_dev, svh.ptr, svh.len, null, 0, null));

    try gpu.arg(xform, 0, x_dev);
    try gpu.arg(xform, 1, suh_dev);
    try gpu.arg(xform, 2, xt_dev);
    try gpu.arg(xform, 3, @as(i32, @intCast(hdr.k)));
    try gpu.arg(xform, 4, @as(i32, 1));
    try ze.check(api.zeCommandListAppendLaunchKernel(list, xform, &.{ .x = @intCast(hdr.k / 128) }, null, 0, null));

    try gpu.arg(decode, 0, tr_dev);
    try gpu.arg(decode, 1, xt_dev);
    try gpu.arg(decode, 2, y_dev);
    try gpu.arg(decode, 3, @as(i32, @intCast(hdr.k)));
    try gpu.arg(decode, 4, @as(i32, @intCast(hdr.n)));
    try gpu.arg(decode, 5, @as(i32, 1));
    try gpu.arg(decode, 6, @as(i32, hdr.halves));
    try gpu.arg(decode, 7, @as(i32, 1)); // kslices
    try gpu.arg(decode, 8, @as(i32, @intCast(hdr.n))); // NT
    try ze.check(api.zeCommandListAppendLaunchKernel(list, decode, &.{ .x = @intCast(hdr.n / 16) }, null, 0, null));

    try gpu.arg(yscale, 0, y_dev);
    try gpu.arg(yscale, 1, svh_dev);
    try gpu.arg(yscale, 2, @as(i32, @intCast(hdr.n)));
    try gpu.arg(yscale, 3, @as(i32, @intCast(hdr.n)));
    try gpu.arg(yscale, 4, @as(i32, 1));
    try ze.check(api.zeCommandListAppendLaunchKernel(list, yscale, &.{ .x = @intCast(hdr.n / 16) }, null, 0, null));

    try ze.check(api.zeCommandListAppendMemoryCopy(list, staging, y_dev, y_host.len, null, 0, null));
    try ze.check(api.zeCommandListHostSynchronize(list, std.math.maxInt(u64)));
    @memcpy(y_host, staging[0..y_host.len]);

    var worst: f64 = 0;
    var off: usize = 0;
    for (0..hdr.n) |i| {
        const got: f64 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, y_host[i * 2 ..][0..2], .little))));
        const diff = @abs(got - want[i]);
        const rel = diff / @max(1.0, @abs(want[i]));
        if (rel > 0.002) off += 1;
        worst = @max(worst, rel);
    }
    std.debug.print("exl3 decode vs fp64 oracle: {d} values, {d} off, worst rel {d:.6}\n", .{ hdr.n, off, worst });
    if (off > 0) return error.Exl3OracleMismatch;
    std.debug.print("PASS: on-device mul1 decode matches the fp64 oracle on the real 4.0 bpw tile\n", .{});
}
