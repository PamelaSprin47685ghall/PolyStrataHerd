#!/usr/bin/env python3
"""gen_kernel_threads_json.py 合成夹具对抗测试(独立期望值，不读真实源码树计数)。"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "gen_kernel_threads_json.py"
sys.path.insert(0, str(Path(__file__).resolve().parent))
import elf_note_audit as audit  # noqa: E402

A_HIP = r"""
// ghost_kernel<<<1, 128>>>();
constexpr int kBlock = 512;
constexpr int MULTIB = 128;
#define MACRO_BLOCK 64
namespace myblock { constexpr int QB = 32; }
void f() {
  plain_kernel<<<2, 256>>>();
  plain_kernel<<<2, 256>>>();
  dim3_kernel<<<dim3(4), dim3(128)>>>();
  const_kernel<<<grid, kBlock>>>();
  macro_kernel<<<1, MACRO_BLOCK>>>();
  qual_kernel<<<1, myblock::QB>>>();
  u_kernel<<<1, 256u>>>();
  dyn_kernel<<<1, dyn>>>();
  expr_kernel<<<1, 256 + 0>>>();
  multidim_kernel<<<1, dim3(2, 128)>>>();
  bad_kernel<<<1, 100>>>();
  bad2_kernel<<<1, 2048>>>();
  multi_const_kernel<<<1, MULTIB>>>();
  ns::qual2_kernel<3><<<1, 128>>>();
}
"""

B_CU = r"""
#define MULTIB 256
void g() {
  amb_kernel<true><<<1, 128>>>();
  amb_kernel<false><<<1, 256>>>();
  dup_kernel<1><<<1, 64>>>();
  dup_kernel<1><<<1, 128>>>();
  multi_kernel<
      true,
      2><<<1, 1024>>>();
}
"""

C_CPP = r"""
const char *s = "str_kernel<<<1, 128>>>";
void h() {
  shifted_kernel<<<1, (256)>>>();
}
"""

# 同行多声明 constexpr(真实形态: leapquant-v3 readout.hip:11
# constexpr int kRank = 8, kCount = 64, kBlock = 128;):逐声明独立解析，
# 字面量声明 kBlockMulti=128 须能定;同行表达式声明 kExprMulti 不得求值猜测。
F_HIP = r"""
constexpr int kRank = 8, kCount = 64, kBlockMulti = 128, kExprMulti = kRank + kCount;
void fm() {
  multi_decl_kernel<<<1, kBlockMulti>>>();
  expr_decl_kernel<<<1, kExprMulti>>>();
}
"""

D_CUH = "void i() { hdr_kernel<<<1, 32>>>(); }\n"
E_TXT = "void j() { txt_kernel<<<1, 32>>>(); }\n"

EXPECTED = {
    "plain_kernel": 256,
    "dim3_kernel": 128,
    "const_kernel": 512,
    "u_kernel": 256,
    "ns::qual2_kernel<3>": 128,
    "qual2_kernel": 128,
    "amb_kernel<true>": 128,
    "amb_kernel<false>": 256,
    "multi_decl_kernel": 128,
}
# scanned: a.hip 14 + b.cu 5 + c.cpp 1 + d.cuh 1 + f.hip 2 = 23(注释/字符串/ .txt 不计)
# nonliteral: dyn, expr, multidim, multi_const, shifted, expr_decl + 坏值 bad/bad2 = 8
# ambiguous 键: dup_kernel<1>(a) + amb_kernel(基名) + dup_kernel(基名) = 3
# out_of_range 键(值 32/64/1024，唯一值被消费者值域 {128,256,512} 拒):
#   macro_kernel=64, qual_kernel=32, multi_kernel<true,2>=1024,
#   multi_kernel=1024(基名), hdr_kernel=32 = 5
SUMMARY = (
    "scanned_launches=23 skipped_nonliteral=8 skipped_ambiguous=3 "
    "skipped_out_of_range=5 emitted_keys=9"
)


def run_cli(args, cwd):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=60,
    )


class GenKernelThreadsJsonTest(unittest.TestCase):
    def _fixture(self, tmp):
        src = Path(tmp) / "src"
        src.mkdir()
        (src / "a.hip").write_text(A_HIP, encoding="utf-8")
        (src / "b.cu").write_text(B_CU, encoding="utf-8")
        (src / "c.cpp").write_text(C_CPP, encoding="utf-8")
        (src / "d.cuh").write_text(D_CUH, encoding="utf-8")
        (src / "e.txt").write_text(E_TXT, encoding="utf-8")
        (src / "f.hip").write_text(F_HIP, encoding="utf-8")
        return src

    def test_stdout_json_exact_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._fixture(tmp)
            proc = run_cli(["--roots", str(src)], cwd=Path(tmp))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            got = json.loads(proc.stdout)
            self.assertEqual(got, EXPECTED)
            self.assertEqual(list(got.keys()), sorted(EXPECTED.keys()))
            self.assertEqual(proc.stderr.strip().splitlines()[-1], SUMMARY)
            self.assertIn("invalid_threads bad_kernel value=100", proc.stderr)
            self.assertIn("invalid_threads bad2_kernel value=2048", proc.stderr)
            self.assertIn("ambiguous_base amb_kernel values=128,256", proc.stderr)
            self.assertIn("ambiguous_a dup_kernel<1> values=64,128", proc.stderr)
            self.assertIn("out_of_range_threads macro_kernel value=64", proc.stderr)
            self.assertIn("out_of_range_threads qual_kernel value=32", proc.stderr)
            self.assertIn("out_of_range_threads hdr_kernel value=32", proc.stderr)
            self.assertIn(
                "out_of_range_threads multi_kernel<true,2> value=1024", proc.stderr)
            self.assertIn("out_of_range_threads multi_kernel value=1024", proc.stderr)
            for rejected in ("macro_kernel", "qual_kernel", "hdr_kernel",
                             "multi_kernel<true,2>", "multi_kernel"):
                self.assertNotIn(rejected, got)
            self.assertLessEqual(set(got.values()), {128, 256, 512})
            self.assertNotIn("ghost_kernel", proc.stdout)
            self.assertNotIn("str_kernel", proc.stdout)
            self.assertNotIn("txt_kernel", proc.stdout)
            self.assertNotIn("dyn_kernel", got)
            self.assertNotIn("amb_kernel", got)  # 歧义基名不得写入

    def test_out_file_and_stdout_summary_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._fixture(tmp)
            out = Path(tmp) / "threads.json"
            proc = run_cli(["--roots", str(src), "--out", str(out)], cwd=Path(tmp))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout.strip(), SUMMARY)
            self.assertEqual(proc.stderr.strip().splitlines()[-1], SUMMARY)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8")), EXPECTED)

    def test_filtered_sidecar_loads_in_consumer(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = self._fixture(tmp)
            out = Path(tmp) / "threads.json"
            proc = run_cli(["--roots", str(src), "--out", str(out)],
                           cwd=Path(tmp))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            loaded = audit.load_threads_sidecar(out)
            self.assertEqual(loaded, EXPECTED)
            # 四数值字段 + name 的合成记录:侧车精确名命中须覆盖推断值。
            payload = [{"name": "plain_kernel",
                        ".temp_reg_count": 40,
                        ".shared_memory_size": 1000,
                        ".private_memory_size": 0,
                        ".global_atomic_count": 0}]
            records = audit.normalize_kernels(payload, threads_sidecar=loaded)
            self.assertEqual(records[0]["threads"], 256)
            self.assertEqual(records[0]["vgpr"], 40)

    def test_missing_default_roots_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            proc = run_cli([], cwd=Path(tmp))
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, "")
            self.assertIn("features/grouped-moe/src", proc.stderr)
            self.assertIn("features/turboquant-kv/src", proc.stderr)
            self.assertIn("features/leapquant-v3/src", proc.stderr)
            self.assertNotIn("scanned_launches=", proc.stderr)

    def test_missing_explicit_root_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = str(Path(tmp) / "nope")
            proc = run_cli(["--roots", missing], cwd=Path(tmp))
            self.assertNotEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, "")
            self.assertIn(missing, proc.stderr)
            self.assertNotIn("scanned_launches=", proc.stderr)

    def test_empty_existing_root_emits_empty_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty = Path(tmp) / "empty"
            empty.mkdir()
            proc = run_cli(["--roots", str(empty)], cwd=Path(tmp))
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(json.loads(proc.stdout), {})
            self.assertEqual(
                proc.stderr.strip().splitlines()[-1],
                "scanned_launches=0 skipped_nonliteral=0 "
                "skipped_ambiguous=0 skipped_out_of_range=0 emitted_keys=0",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
