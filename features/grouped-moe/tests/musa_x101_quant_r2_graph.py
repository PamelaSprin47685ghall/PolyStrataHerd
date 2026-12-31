import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import expand_local_includes
#!/usr/bin/env python3
"""Extract the production kernels; build and run only on an admitted MUSA host.

From the repository root:
  t=features/grouped-moe/tests/musa_x101_quant_r2_graph
  work=$(mktemp -d)
  python3 -B "$t.py" > "$work/x101_quant_kernels.h"
  tools/musa-nvcc -I"$work" -Ithird_party/upstream/engine/include -O3 -std=c++17 -c "$t.cu" -o "$work/quant.o"
  python3 tools/elf_note_audit.py --audit "$work/quant.o"
  tools/musa-nvcc "$work/quant.o" -o "$work/quant"
  # After checking ELF, watchdog and idle VRAM; run one device at a time:
  "$work/quant" 0 && "$work/quant" 1
"""

from pathlib import Path

from musa_wave_n9b_down_single_tile_test import definition


def main():
    source = expand_local_includes(Path(__file__).resolve().parents[1] / 'src' / 'imma_repack.hip')
    names = (
        'imma_block_max_256_shfl', 'imma_block_sum_u_256_shfl',
        'pack4_u8_from_f4', 'load_q81_f4', 'imma_apply_smooth_f4',
        'fast_quant_compact_u8_kernel', 'quant_r2_u32_body', 'fast_quant_r2_u32_kernel',
    )
    print('\n\n'.join(definition(source, name) for name in names))


if __name__ == '__main__':
    main()
