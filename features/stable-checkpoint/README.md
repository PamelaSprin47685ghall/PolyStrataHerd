# stable-checkpoint

One 63 MiB host buffer is created and destroyed on every request that touches a
conversation checkpoint. It is larger than glibc's 32 MiB mmap ceiling, so the
allocator serves it with an anonymous mapping and releases it with `munmap`.
This process's address space is watched by the AMD GPU driver's mmap
invalidation notifier; with VRAM nearly full, one such `munmap` blocks the
calling thread inside `__vm_munmap` for 1.7-2.0 s (measured by reading
`/proc/<pid>/task/<tid>/syscall` at 8 ms intervals: the same pending
`munmap(..., 0x3ed1000)` for the whole window, D state 85-89%).

This module keeps the bytes and hands them to the next request.

## How the redirection stays narrow

The module does **not** replace the process-wide `operator new`. It changes the
symbol references of exactly one translation unit, `src/poly/spill.cpp`:
`tools/herd-redirect-spill-alloc.sh` is the target's `CXX_COMPILER_LAUNCHER`,
and after that one object compiles it runs `objcopy --redefine-sym` to point
`operator new[](size_t, nothrow_t const&)` and `operator delete[]` at the
adapter. Every other translation unit keeps the ordinary allocator, and the
upstream `Spill` implementation runs unchanged: `release()` still queues an
asynchronous write, `write()` still files the block, `data()`/`map()`/`drop()`
and `pin_ram()` behave as before. The `used_` guard and the `filed_` branch of
`release()` are untouched, so a block is never handed to the pool while a
request still reads it.

`pin_ram()`'s own `new (std::nothrow) uint8_t[n_]` is in the same translation unit, so it is
served from the pool too. The three `delete[] heap_` sites (destructor,
`release()`, `write()`) are the only release points and all of them reach the
adapter.

The launcher is **fail-closed**: if `spill.cpp` no longer references the
nothrow array `new[]` and a `delete[]` to pair it with, the build stops with a
named error instead of silently leaving the stall in place.

## Bounds

- Pooled sizes: 8 MiB to 256 MiB. Anything else goes to the ordinary allocator
  and is released with `delete[]`.
- One private 1 GiB `MAP_NORESERVE` mapping, carved in 1 MiB units with a
  64-byte header. Freed extents keep their address and are handed to the next
  request that fits: best fit, split when the remainder is at least one unit, and
  merged with its free neighbours on release. A block parked at one size therefore
  also serves a later request of another size, which is what the variable-length
  conversation rows need. No dynamic bookkeeping is allocated: the free list
  lives inside the arena.
- If the arena is exhausted, the request falls back to the ordinary allocator
  and one named warning is printed; that path is correct but pays the usual
  `munmap`, which is the deliberate escape from an unbounded cache. With
  `--prompt-cache 6` the live set is a handful of blocks, far below the arena.
- Resident memory rises by up to the number of parked checkpoints (about
  `--prompt-cache` x 63 MiB). Bytes are reused, not accumulated. The arena's
  virtual size is 1 GiB; its resident size follows the blocks actually in use.

## Switches

- `-DHERD_FEATURE_STABLE_CHECKPOINT=ON` compiles the module and its launcher.
  With the option OFF no adapter exists and no launcher is set.
- `HERD_MODULES=...,stable-checkpoint` selects it at run time: `register_seams()`
  flips the adapter from pass-through to pooled.
- `HERD_STABLE_CHECKPOINT=0` keeps the module compiled but installs nothing:
  every allocation goes to the ordinary allocator, as with `HERD_MODULES=none`.
- `HERD_MODULES=none` leaves the adapter in pass-through, so the binary
  allocates exactly as the upstream engine does.

Because the adapter is a build-time symbol redirect, `HERD_SEAM_TRACE=1` reports
`0 seams` for this module even when it is active; the module prints its own line
to say so.

## Check

```sh
ctest --test-dir build-turbo -R herd.stable_checkpoint_pool --output-on-failure
PYTHONDONTWRITEBYTECODE=1 python3 tools/verify_modules.py
```

Differential check against the untouched allocator, using the real `spill.cpp`
compiled twice (redirected and plain) and driving `make_shared<Spill>` over six
68 MiB state blocks, writing each one back through `release()`:

| build | anonymous mmap of the state block | `munmap` of the same size |
|---|---:|---:|
| plain `spill.cpp` | 6 | 2 |
| redirected, module not selected | 6 | 2 |
| redirected, module selected | **0** | **0** |

The plain count of `munmap` is below 6 because some blocks are still queued on
the writer thread when the probe exits; the pair that matters is that the
redirected, selected build never maps or unmaps the state block at all. The
pooled bytes come from the module's own 1 GiB `MAP_NORESERVE` arena instead.

## Residual limits

- `Conversations::Rows::save/restore` (`conversations.hpp:240/274`) allocates a
  similarly sized block in a header inlined into several translation units, so
  this redirect does not reach it. That path is only used for disk sessions,
  which production does not enable (`--session-save` / conversation files).
- Off Windows: the pool needs POSIX `mmap` and the module refuses to build there.
