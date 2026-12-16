//! Validate fn_router_dpas_1 (the flashnext35 packed-router kernel) standalone on
//! Level Zero: a synthetic packed router (known bf16 pairs), X = ones, and a host
//! reference dot product per expert column. Isolates the 0x70000001 device fault
//! the full-engine smoke hits at this launch.
const std = @import("std");
const ze = @import("ze");

fn bf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    return @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

pub fn main(init: std.process.Init) !void {
    _ = init;
    const hidden: usize = 2048; // FN_HIDDEN for -DFN_SHAPE_35
    const experts: usize = 256; // FN_EXPERTS
    const tiles_n: usize = experts / 16 + 1; // 17 (FN_ROUTER_TILES)
    const tiles_k: usize = hidden / 16; // 128

    var arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    // The packed router: [tiles_n][tiles_k][8][16] i32, each i32 = two bf16 weights
    // (expert col = nb*16+lane, k = kb*16 + p*2 .. +1). Weight w(col, k) = 1.0 for
    // even k, 0.5 for odd k so the reference is computable.
    const packed_len = tiles_n * tiles_k * 8 * 16;
    const packed_r = try a.alloc(u32, packed_len);
    for (0..tiles_n) |nb| {
        for (0..tiles_k) |kb| {
            const base = (nb * tiles_k + kb) * 128;
            for (0..8) |p| {
                for (0..16) |lane| {
                    const col = nb * 16 + lane;
                    if (col < experts + 1) {
                        const k0 = kb * 16 + p * 2;
                        const lo: u32 = bf16Bits(if (k0 % 2 == 0) 1.0 else 0.5);
                        const hi: u32 = bf16Bits(if ((k0 + 1) % 2 == 0) 1.0 else 0.5);
                        packed_r[base + p * 16 + lane] = lo | (hi << 16);
                    } else {
                        packed_r[base + p * 16 + lane] = 0;
                    }
                }
            }
        }
    }

    // X: one row of ones in bf16.
    const x_host = try a.alloc(u8, hidden * 2);
    for (0..hidden) |i| std.mem.writeInt(u16, x_host[i * 2 ..][0..2], 0x3F80, .little); // bf16 1.0
    const out_host = try a.alloc(u8, (experts + 1) * 4);

    var gpu = try ze.Gpu.open(try @import("device_id").detectDeviceId());
    defer gpu.close();
    const module = try gpu.module(&@import("image").flashnext35);
    const kernel = try gpu.kernel(module, "fn_router_dpas_1");
    try ze.check(gpu.api.zeKernelSetGroupSize(kernel, 64, 1, 1));

    const x_dev: *anyopaque = try gpu.deviceAlloc(x_host.len);
    const w_dev: *anyopaque = try gpu.deviceAlloc(packed_len * 4);
    const out_dev: *anyopaque = try gpu.deviceAlloc(out_host.len);
    const staging: [*]u8 = @ptrCast(try gpu.hostAlloc(out_host.len));
    const list = try gpu.immediate(0, 0);
    const api = gpu.api;

    try ze.check(api.zeCommandListAppendMemoryCopy(list, x_dev, x_host.ptr, x_host.len, null, 0, null));
    try ze.check(api.zeCommandListAppendMemoryCopy(list, w_dev, std.mem.sliceAsBytes(packed_r).ptr, packed_len * 4, null, 0, null));

    try gpu.arg(kernel, 0, x_dev);
    try gpu.arg(kernel, 1, w_dev);
    try gpu.arg(kernel, 2, out_dev);
    std.debug.print("router oracle: launching fn_router_dpas_1 grid 17x1 (WG 64)...\n", .{});
    try ze.check(api.zeCommandListAppendLaunchKernel(list, kernel, &.{ .x = @intCast(tiles_n), .y = 1 }, null, 0, null));
    try ze.check(api.zeCommandListAppendMemoryCopy(list, staging, out_dev, out_host.len, null, 0, null));
    try ze.check(api.zeCommandListHostSynchronize(list, std.math.maxInt(u64)));
    @memcpy(out_host, staging[0..out_host.len]);

    // Reference: dot(X=ones, W[:, col]) = sum over k of w(col,k) = 1024 ones + 1024 halves = 1536.
    var worst: f64 = 0;
    var off: usize = 0;
    for (0..experts + 1) |col| {
        const got: f32 = @bitCast(std.mem.readInt(u32, out_host[col * 4 ..][0..4], .little));
        const want: f32 = 1536.0;
        const rel = @abs(got - want) / 1536.0;
        if (rel > 0.01) off += 1;
        worst = @max(worst, rel);
    }
    std.debug.print("router oracle: {d} columns, {d} off, worst rel {d:.6}\n", .{ experts + 1, off, worst });
    if (off > 0) return error.RouterOracleMismatch;
    std.debug.print("PASS: fn_router_dpas_1 runs clean and matches the host reference\n", .{});
}
