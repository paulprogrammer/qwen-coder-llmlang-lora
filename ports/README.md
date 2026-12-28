# Ports of existing tools

Problem: only 81 of the 2,736 training examples are complete programs, and the trained models are weakest at whole programs. These ports are real command-line tools rewritten in llmlang, each checked against the program it came from.

| Port | Original | Pinned commit | License |
|---|---|---|---|
| `tsort` | [michaelforney/sbase](https://github.com/michaelforney/sbase) `tsort.c` | `b30fb56` | MIT |
| `go-mod-outdated` | [psampaz/go-mod-outdated](https://github.com/psampaz/go-mod-outdated) | `bb79367` | MIT |
| `ledger-balance` | [howeyc/ledger](https://github.com/howeyc/ledger), parser and `balance` command | `7e8afae` | ISC |

Each directory carries its original's license, which applies to the port. The CC0 dedication that covers this project's own training rows does not extend to these files.

## Checking a port

```bash
eval "$(scripts/build_compiler.sh)"
ports/cc.sh tsort                 # build to work/ports/tsort
python3 ports/compare.py tsort    # check against the original's recorded output
python3 ports/compare.py tsort --original /path/to/original --fuzz 1500   # and random inputs
```

`compare.py` checks stdout, stderr, and exit status. `ports/cc.sh` also keeps each compile attempt and its diagnostic under `work/ports/attempts/`, as raw material for repair examples.

## Known differences

- `go-mod-outdated` words its input errors differently, and does not wrap table cells longer than 30 characters that contain spaces. JSON keys must match case.
- `ledger-balance` reads year/month/day dates only and rejects amounts written as expressions. `include` takes one path, without wildcards. Whole amounts are limited to 14 digits. Options for date ranges, payees, and periods are not ported.

## Use in training

`scripts/build_units.py` slices `tsort` and `ledger-balance` into function and module examples. `go-mod-outdated` is held out by path as a realistic test program, and must never be trained on. A few one-line helpers, such as `repeat` and `max`, are the same in it and in `ledger-balance`. Both training ports are too long for the 2,048-token window as whole programs, so they add no whole-program examples.

Rows whose `source` starts with `ports/tsort` are MIT, and those starting with `ports/ledger-balance` are ISC.
