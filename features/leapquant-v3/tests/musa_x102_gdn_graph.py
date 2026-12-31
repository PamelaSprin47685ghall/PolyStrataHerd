import sys as _s; _s.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]/"grouped-moe"/"tests")); from seams_loader import expand_local_includes
#!/usr/bin/env python3
"""Extract the production X101/X102 kernel pairs, including the original head32.

From the repository root (compile only):
  t=features/leapquant-v3/tests/musa_x102_gdn_graph
  work=$(mktemp -d)
  python3 -B "$t.py" > "$work/x102_gdn_kernels.h"
  tools/musa-nvcc -I"$work" -Ifeatures/leapquant-v3/include -Ithird_party/upstream/engine/include -O3 -std=c++17 -c "$t.cu" -o "$work/pair.o"
  python3 tools/elf_note_audit.py --audit "$work/pair.o"
  tools/musa-nvcc "$work/pair.o" -o "$work/pair"

Only after ELF review and successful transfer diagnostics on both cards:
  python3 -B tools/musa_x102_pair.py --exe "$work/pair" --out-dir "$work/results"
The child requires the runner's admission handshake before device work.
"""

import re
import sys
from pathlib import Path

from musa_wave_n12a_gdn_fp16_liveness_test import BODY, GDN, KERNEL, between, function

GROUPED = Path(__file__).resolve().parents[2] / 'grouped-moe'
sys.path.insert(0, str(GROUPED / 'tests'))
from musa_wave_n9b_down_single_tile_test import definition


def main():
    gdn = GDN.read_text()
    pack = expand_local_includes(GROUPED / 'src/imma_repack.hip')
    print('namespace herd::leapquant {')
    print(between(gdn, 'struct alignas(4) LeapQ8Block', 'static_assert(sizeof(LeapQ8Block)'))
    for name in ('dev_sigmoid', 'dev_output_gate', 'musa_fold_sum128_lane', 'leap_snap_hit', 'leap_snap_off',
                 'raw_fp16_dot8_decay', 'raw_fp16_update8_dotq', 'raw_int8_byte_to_float', 'raw_int8_quant_byte',
                 'raw_int8_dot8_decay', 'raw_int8_pack_4sc', 'raw_int8_unpack_4sc', 'raw_int8_update8_dotq_requant',
                 BODY, KERNEL):
        print(function(gdn, name, template=name in (BODY, KERNEL)))
    print((GDN.parent / 'gdn_head32_staged.cuh').read_text())
    print('} // namespace herd::leapquant')
    # Remove comments so mentions of a kernel cannot shadow its definition.
    pack = re.sub(r'//[^\n]*|/\*.*?\*/', '', pack, flags=re.S)
    for name in ('pack4_u8_from_f4', 'quant_r2_u32_body', 'fast_quant_r2_u32_kernel', 'staged_gdn_quant_r2_kernel'):
        print(definition(pack, name))


if __name__ == '__main__':
    main()
