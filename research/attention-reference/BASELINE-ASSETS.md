# P0 baseline assets and source integrity

Recorded on **jykj-Precision-T7600**; full asset manifest captured at 2026-11-29 15:16:50 UTC. This is an asset and
geometry receipt, not a performance, model-output, or deployment result.
No service was started, stopped, or modified to collect these data.

## Exact inputs

| Asset | Observed identity |
|---|---|
| Overlay source base | `f9a45be7bacf96af4e161d9459d9ada2050be205`; research worktree has local edits |
| Upstream gitlink and checkout HEAD | `d62dfacbe185dfbb447e79c5fb1091ae189afc64`, clean working tree |
| Config | `configs/strata-sage-a1p5.json`, 616 bytes, SHA-256 `d4cf1a5565b7d5d60d5731750fed2cd05ee6910353417c46c4b955b38edeecb2` |
| Configured pre-existing executable | `build-turbo/upstream/strata-poly`, 23,956,000 bytes, SHA-256 `4cfa949bdde78698a7287d36f7f7dbabc8b3bfe308ebbe7f455f15382929278b`; the configure cache is not an exact source provenance proof |
| Model | `SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf`, 14,841,232,768 bytes, GGUF v3, 733 tensors, SHA-256 `6d1d51f92eb52b1c0b31353962810dc92384f9bce0051e681eca1464e7545f97` |

The weight hash was taken by reading the entire local GGUF file, at idle
I/O priority after confirming no `strata-poly` process and VRAM use below
512 MiB. A separate correctness pilot used the GPU later during the hash, so
this interval must not be used as a controlled timing or throughput sample.
The collector checks file identity, size and change timestamps
before and after hashing. This is a local byte identity, not an upstream
publisher attestation.

Tokenizer directory `runtime/sage-a1p5/tokenizer`, known files:

| File | Bytes | SHA-256 |
|---|---:|---|
| `chat_template.jinja` | 14,404 | `4e46ab14998ed62e3382606a4d2d297667922ff2e7595ca8b29116dcc6bc85ca` |
| `merges.txt` | 3,353,258 | `4ba698529766c7a2f5052083ea10cdf2485577f5237a332ee291054eb11e3332` |
| `token_type.json` | 744,960 | `5088c8c298fc06af8382ddb3b76c888703ac2634e82263b97eedcc2ad202738b` |
| `tokenizer.json` | 589 | `0f07678e69a0f3eab2d69875163e602b8f9efb3fae836967d173104e3534b7ee` |
| `vocab.json` | 5,737,005 | `4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4` |

## Geometry from the actual GGUF

- `qwen35moe`, 40 layers, embedding width 2048, vocabulary 248,320.
  GGUF native context is **262,144**. Configured context is **524,288**;
  setting that limit is not evidence that it is usable at full load.
- Q heads 16, physical KV heads 2, K/V head dimensions 256, GQA ratio 8:1.
  RoPE rotates 64 dimensions, with base 10,000,000 and sections `[11,11,10,0]`.
- Tensor-directory layer IDs are zero-based. Full attention: 3, 7, 11,
  15, 19, 23, 27, 31, 35, 39. GDN: the other 30 layer IDs. There were no
  ambiguous or missing classifications; this was checked using the actual
  tensor names, not a periodic-layer assumption.
- GDN metadata: 16 groups, 32 value heads, state dimension 128, inner width
  4096, convolution kernel width 4. This implies 60 MiB FP32 recurrent matrices
  and 2.8125 MiB convolution history per sequence before snapshots and allocator
  overhead. These are payload calculations, not peak measurements.
- Number of routed experts 256, selected experts 8. Tensor type IDs and counts:
  `0:301, 8:311, 10:15, 13:1, 17:2, 18:75, 21:26, 22:2`.
- Host sample: AMD PCI device `1002:73bf`, amdgpu, 17,163,091,968 bytes
  reported VRAM, PCIe sample 16.0 GT/s ×16, 32,533,090,304 bytes host RAM.
  CMake 4.2.3, GCC 15.2.0, Ninja 1.13.2, HIP 7.17.26434; configure cache
  names `gfx1030`. This was a sysfs snapshot, not a HIP kernel execution
  or capability probe, and direct `/dev/kfd` access was unavailable in
  the read-only inspection shell.

## Explicit profiles and checks

The actual config sets `--batch 2 --kv q8_0 --vram-reserve-mib 512`
and `--expert-gpu-reserve-mib 0`. For the current launcher candidate,
both optional launcher binary-name gates matched: freeze
`turboquant-kv,yarn-rope,stable-checkpoint,resident-trim`, `turbo4k3v`,
and YaRN `2.0`. This describes selection inputs, not verified live
activation. Native control explicitly selects none for modules, Turbo and
YaRN; record actual benchmark context/config separately.

```sh
PYTHONDONTWRITEBYTE`=1 python3 tools/polystrata_baseline_test.py -v
PYTHONDONTWRITEBYTE`=1 python3 tools/polystrata_baseline.py \
  --profile turbo-yarn \
  --modules turboquant-kv,yarn-rope,stable-checkpoint,resident-trim \
  --tq-kv turbo4k3v --yarn-factor 2.0 --hash-gguf --hash-tokenizer
```

Four isolated host tests for the collector passed on jykj. The legacy
`tools/verify_modules.py` was **14/18, exit 1** in a pristine archive of the
exact overlay base with the pinned clean upstream reachable read-only. The
pre-existing failing groups were:

- `cmake_balance`: five duplicate DFlash2 `add_test` names across the root
  feature and standalone feature subtrees.
- `cmake_file_refs`: the verifier treats `spec/suffix_drafter.cpp` from a
  DFlash2 diagnostic as a feature-relative path; it is an upstream source.
- `manifest_and_dag_sync` and `default_enabled_sync`: DFlash2 callmap
  and experiment declarations have no matching `HERD_MODULE` descriptors.

Running this same scanner on the native working tree also traverses some
ignored `build-*` products and reports unrelated generated-file noise.
The pristine output isolates the failure classes from the research changes.
