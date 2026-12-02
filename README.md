# ztopo

Weighted alpha complexes and persistent homology for biomolecular structures,
written in Zig. Part of the [ZBioKit](https://github.com/N283T) family.

> Status: scaffold. Only `--help` and `--version` work so far.

## Planned scope

- Regular (weighted Delaunay) triangulation of atoms with van der Waals or
  probe-inflated radii
- Weighted alpha complex and alpha filtration
- Persistent homology (H0/H1/H2) of the alpha filtration over Z/2
- Cavities (long-lived H2) and tunnels/loops (H1) with their contributing atoms
- Alpha-shape measures: exact union-of-balls volume and area

See [DESIGN.md](DESIGN.md) for the plan and open decisions.

## Build

Requires Zig 0.17.

```bash
zig build              # build zig-out/bin/ztopo
zig build test         # run unit tests
zig build run -- --help
```

## License

MIT
