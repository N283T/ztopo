const std = @import("std");
const build_options = @import("build_options");

fn printStdout(comptime format: []const u8, args: anytype) void {
    const io = std.Io.Threaded.global_single_threaded.io();
    var buffer: [4 * 1024]u8 = undefined;
    var writer = std.Io.File.stdout().writer(io, &buffer);
    writer.interface.print(format, args) catch std.process.exit(1);
    writer.interface.flush() catch std.process.exit(1);
}

fn usage() void {
    printStdout(
        \\ztopo {s} — weighted alpha complexes and persistent homology for structures
        \\
        \\USAGE:
        \\  ztopo [OPTIONS] <structure.pdb|structure.cif>
        \\
        \\OPTIONS:
        \\  -h, --help       Show help
        \\  -V, --version    Show version
        \\
        \\Analysis commands are not implemented yet; see DESIGN.md.
        \\
    , .{build_options.version});
}

pub fn main(init: std.process.Init) void {
    const args = init.minimal.args.toSlice(init.arena.allocator()) catch {
        std.debug.print("Error: cannot read arguments\n", .{});
        std.process.exit(2);
    };
    if (args.len < 2) {
        usage();
        return;
    }
    const first = args[1];
    if (std.mem.eql(u8, first, "-h") or std.mem.eql(u8, first, "--help")) {
        usage();
    } else if (std.mem.eql(u8, first, "-V") or std.mem.eql(u8, first, "--version")) {
        printStdout("ztopo {s}\n", .{build_options.version});
    } else {
        usage();
        std.process.exit(2);
    }
}
