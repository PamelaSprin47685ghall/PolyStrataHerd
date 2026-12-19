# -*- coding: utf-8 -*-
"""Wave X43：HERD_MUSA_QSA_SPLIT_WAVECAP 真解析函数默认 OFF 合同（编译截取真体 CCT）。

被测对象（只读，grep 复核行号）：
  features/turboquant-kv/src/attention_overhaul.hip
  - :6434 `static inline bool ov_musa_qsa_split_wavecap_enabled()`
  - :6436 `std::getenv("HERD_MUSA_QSA_SPLIT_WAVECAP")`（本文件唯一 getenv 站点）
  - 缺省行（单站点）：
      `if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;`
  - 合法行（单站点）：
      `if (v[0] == '1' && v[1] == '\\0') return true;`
  - 非法形态：`std::fprintf(stderr, "[herd-musa] invalid
    HERD_MUSA_QSA_SPLIT_WAVECAP='%s' ...", v);`（:6439-6442，含变量名与值回显）
    紧接 `std::abort();`（:6443），顺序写死。
  - 消费点：:6484 `if (ov_musa_qsa_split_wavecap_enabled())`，位于
    `ov_musa_qsa_calc_splits` 内、step-64 `desired` 计算之后。

现场判定形态（当前锁定语义，逐字复核）：fail-closed 布尔二值模式，非数值模式。
  unset / "" / "0" -> false；"1" -> true；其余一切值（"2"/"10"/"01"/"abc"/
  " 1"/"true" 等）具名 fprintf(stderr) 后 abort，绝不猜测。
与上游盘点描述的差异（按现场为准）：盘点称「仅 tokens==1 时降档」，现场为
`(void)tokens;`——tokens 参数被忽略（保 MTP ≡ NoDraft 分区不变性），ON 时
per_wave = ceil(32/kv_heads) 独立于 tokens 计算。故本测试按现场逐字写死，
并在消费点锚中固定 `(void)tokens;`。

边界与分工：
  - 只锁当前语义（默认 OFF + 上述 fail-closed 二值判定形态）、非法值处理与
    全文计数基线；不验真机；不主张收紧 fail-closed，也不主张翻默认 ON。
  - 与 HERD_MUSA_QSA_SELECTED_BUCKET / HERD_MUSA_QSA_SPLIT_STEP /
    HERD_MUSA_QSA_SEQS_STEP64 无关，不混写；所有原文锚限定解析切片，
    变异只在内存切片副本上进行，禁止全文 replace 误杀兄弟开关。
  - 与既有覆盖分工：`musa_wave_m10m1_qsa_adaptive_splits_test.py` 仅以 lambda
    桩假定 OFF/ON 测 calc_splits 数值（20 -> 16），未锁真解析体的缺省语义、
    长值拒绝、abort 形态与 getenv 计数；本域补真体编译 CCT 语义表、翻转/
    删 abort/删末尾校验三变异体与计数基线。仅提及/pop 不计已锁。

坐标系（Algorithm G）：环境值 {unset," ","0","1",长值,非法字符} × 进程结果
{返回 0/1, 信号 abort + stderr}；子集 {unset, "1", "10", "2"} 为判别性见证行，
其余行逐项锁定返回值/信号签名。
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
HIP_PATH = REPO_ROOT / "features" / "turboquant-kv" / "src" / "attention_overhaul.hip"
ENV_NAME = "HERD_MUSA_QSA_SPLIT_WAVECAP"
GETENV_ANCHOR = 'std::getenv("HERD_MUSA_QSA_SPLIT_WAVECAP")'
FUNC_NAME = "ov_musa_qsa_split_wavecap_enabled"
FUNC_SIG_PREFIX = "static inline bool ov_musa_qsa_split_wavecap_enabled()"
CALC_SIG_PREFIX = "static inline int ov_musa_qsa_calc_splits("

# 切片内逐字锚（各单站点）
DEFAULT_BRANCH = "if (!v || !*v || (v[0] == '0' && v[1] == '\\0')) return false;"
LEGAL_BRANCH = "if (v[0] == '1' && v[1] == '\\0') return true;"
ABORT_ANCHOR = "std::abort();"
FPRINTF_ANCHOR = "std::fprintf(stderr,"
STDERR_NAME_ANCHOR = "[herd-musa] invalid HERD_MUSA_QSA_SPLIT_WAVECAP='%s' "

# 消费点切片逐字锚
TOKENS_IGNORED = "(void)tokens;"
DESIRED_ANCHOR = "int desired = std::max(1, std::min(max_splits, (bound - 1) / 64 + 1));"
WAVECAP_CALL = "if (ov_musa_qsa_split_wavecap_enabled()) {"
PER_WAVE_ANCHOR = "const int per_wave = (32 + kv - 1) / kv;"
CAP_ANCHOR = "if (desired >= per_wave) desired = std::max(1, (desired / per_wave) * per_wave);"

# 全文计数基线（attention_overhaul.hip 现场 grep 复核写死）
BASELINE_GETENV_ANCHOR_COUNT = 1  # :6436 唯一站点
BASELINE_ENV_NAME_COUNT = 3  # :6436 getenv + :6440 stderr 格式串 + :6470 注释
BASELINE_FUNC_CALL_COUNT = 2  # :6434 定义 + :6484 消费点

ABORT = "ABORT"

# 真解析体语义表：(环境值, 期望)。None 表示 unset。
# 判定形态为 fail-closed 布尔模式（见 docstring），非法值以退出信号 + 具名 stderr 断言。
SEMANTIC_TABLE = [
    (None, False),
    ("", False),
    ("0", False),
    ("1", True),
    ("2", ABORT),
    ("10", ABORT),   # 长值：v[1] != '\0'，禁止首字符宽松映射
    ("01", ABORT),
    ("abc", ABORT),
    (" 1", ABORT),   # 先导空格不容忍
    ("true", ABORT),
    ("00", ABORT),   # 强化行：缺省行长值拒绝
    ("1 ", ABORT),   # 强化行：合法行尾随空格拒绝
]


def _read_source() -> str:
    assert HIP_PATH.is_file(), f"被测文件不存在: {HIP_PATH}"
    return HIP_PATH.read_text(encoding="utf-8")


def _extract_function(text: str, sig_prefix: str) -> str:
    """按签名定位后括号平衡截取整个函数定义（含字符串/字符字面量跳过）。"""
    start = text.index(sig_prefix)
    brace = text.index("{", start)
    depth = 0
    i = brace
    in_str = False
    in_char = False
    esc = False
    while i < len(text):
        ch = text[i]
        if esc:
            esc = False
        elif ch == "\\" and (in_str or in_char):
            esc = True
        elif in_str:
            if ch == '"':
                in_str = False
        elif in_char:
            if ch == "'":
                in_char = False
        elif ch == '"':
            in_str = True
        elif ch == "'":
            in_char = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
        i += 1
    raise AssertionError(f"函数括号不平衡: {sig_prefix}")


def _anchor_violations(text: str) -> list:
    """原文锚评估器：返回违规规则 ID 列表（空 = 全锚命中）。

    剥离负例与真源共用此评估器：删解析点后必须非空（非空转）。
    """
    viols = []
    if text.count(GETENV_ANCHOR) != BASELINE_GETENV_ANCHOR_COUNT:
        viols.append(
            f"R-WC-ANCHOR-GETENV: getenv 精确串计数={text.count(GETENV_ANCHOR)}"
            f"，基线={BASELINE_GETENV_ANCHOR_COUNT}"
        )
    if text.count(ENV_NAME) != BASELINE_ENV_NAME_COUNT:
        viols.append(
            f"R-WC-ANCHOR-ENVCOUNT: env 名全文计数={text.count(ENV_NAME)}"
            f"，基线={BASELINE_ENV_NAME_COUNT}"
        )
    if text.count(FUNC_NAME + "(") != BASELINE_FUNC_CALL_COUNT:
        viols.append(
            f"R-WC-ANCHOR-FUNCCOUNT: 函数名调用计数={text.count(FUNC_NAME + '(')}"
            f"，基线={BASELINE_FUNC_CALL_COUNT}"
        )
    try:
        sl = _extract_function(text, FUNC_SIG_PREFIX)
    except ValueError:
        return viols + ["R-WC-ANCHOR-SLICE: 解析函数签名不存在"]
    for anchor, rid in (
        (DEFAULT_BRANCH, "R-WC-ANCHOR-DEFAULT"),
        (LEGAL_BRANCH, "R-WC-ANCHOR-LEGAL"),
        (FPRINTF_ANCHOR, "R-WC-ANCHOR-FPRINTF"),
        (STDERR_NAME_ANCHOR, "R-WC-ANCHOR-STDERRNAME"),
        (ABORT_ANCHOR, "R-WC-ANCHOR-ABORT"),
    ):
        if sl.count(anchor) != 1:
            viols.append(f"{rid}: 切片内计数={sl.count(anchor)}，期望恰 1: {anchor!r}")
    if FPRINTF_ANCHOR in sl and ABORT_ANCHOR in sl:
        if not sl.index(FPRINTF_ANCHOR) < sl.index(ABORT_ANCHOR):
            viols.append("R-WC-ANCHOR-ORDER: fprintf 必须在 abort() 之前")
    return viols


def _harness_source(slice_src: str) -> str:
    return (
        "#include <cstdio>\n#include <cstdlib>\n"
        + slice_src
        + "\nint main() {\n"
        "    std::printf(\"%d\\n\", ov_musa_qsa_split_wavecap_enabled() ? 1 : 0);\n"
        "    std::fflush(stdout);\n"
        "    return 0;\n}\n"
    )


def _compile_slice(slice_src: str, td: str, tag: str) -> str:
    src_path = os.path.join(td, f"{tag}.cpp")
    bin_path = os.path.join(td, tag)
    with open(src_path, "w", encoding="utf-8") as f:
        f.write(_harness_source(slice_src))
    r = subprocess.run(
        [shutil.which("g++"), "-std=c++17", "-O0", "-Wall", "-Wextra",
         src_path, "-o", bin_path],
        capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, f"截取体编译失败({tag}):\n{r.stderr}"
    return bin_path


def _run_parser(binary: str, value):
    env = dict(os.environ)
    env.pop(ENV_NAME, None)
    if value is not None:
        env[ENV_NAME] = value
    return subprocess.run(
        [binary], env=env, capture_output=True, text=True, timeout=30
    )


class TestWavecapAnchors(unittest.TestCase):
    """原文锚与计数基线（限定解析切片，禁止全文 replace）。"""

    def test_true_source_anchors_hold(self) -> None:
        viols = _anchor_violations(_read_source())
        self.assertEqual(viols, [], "真源原文锚违规:\n" + "\n".join(viols))

    def test_consumer_gate_shape(self) -> None:
        calc = _extract_function(_read_source(), CALC_SIG_PREFIX)
        for anchor, rid in (
            (TOKENS_IGNORED, "R-WC-GATE-TOKENS"),
            (DESIRED_ANCHOR, "R-WC-GATE-DESIRED"),
            (WAVECAP_CALL, "R-WC-GATE-CALL"),
            (PER_WAVE_ANCHOR, "R-WC-GATE-PERWAVE"),
            (CAP_ANCHOR, "R-WC-GATE-CAP"),
        ):
            self.assertEqual(
                calc.count(anchor), 1, f"{rid}: 消费切片内计数={calc.count(anchor)}: {anchor!r}"
            )
        # env_step>0 早返回必须在 wavecap 调用之前（OFF/backup 路径顺序不变量）
        self.assertLess(
            calc.index("if (env_step > 0)"), calc.index(WAVECAP_CALL),
            "R-WC-GATE-ORDER: env_step 分支须先于 wavecap 门控",
        )
        # desired（step-64 OFF 分档）须先于 wavecap 调用（ON 只降档不另起公式）
        self.assertLess(calc.index(DESIRED_ANCHOR), calc.index(WAVECAP_CALL))

    def test_stripped_negative_control(self) -> None:
        """剥离负例：删解析点（getenv 锚行）后评估器必须判红，非空转。"""
        text = _read_source()
        stripped = text.replace(GETENV_ANCHOR, "nullptr", 1)
        self.assertNotEqual(stripped, text)
        viols = _anchor_violations(stripped)
        self.assertTrue(viols, "删解析点后锚评估应判红（剥离负例空转）")
        self.assertTrue(
            any(v.startswith("R-WC-ANCHOR-GETENV") for v in viols),
            f"剥离负例应命中 getenv 计数规则，实得: {viols}",
        )


class TestWavecapSemanticsCompiled(unittest.TestCase):
    """编译截取真解析体，逐项实测语义表（fail-closed 布尔二值形态）。"""

    @classmethod
    def setUpClass(cls) -> None:
        assert shutil.which("g++"), "缺少 g++，无法编译截取真解析体"
        cls._td = tempfile.TemporaryDirectory(prefix="x43_wavecap_")
        cls.true_slice = _extract_function(_read_source(), FUNC_SIG_PREFIX)
        cls.true_bin = _compile_slice(cls.true_slice, cls._td.name, "true_body")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_semantic_table_true_body(self) -> None:
        for value, expected in SEMANTIC_TABLE:
            with self.subTest(env_value=repr(value), expected=expected):
                r = _run_parser(self.true_bin, value)
                if expected == ABORT:
                    # 非法值：以退出信号断言 abort，且 stderr 具名回显变量名+值
                    self.assertLess(
                        r.returncode, 0,
                        f"非法值 {value!r} 应以信号 abort 退出，实得 rc={r.returncode} stdout={r.stdout!r}",
                    )
                    self.assertIn(
                        f"[herd-musa] invalid {ENV_NAME}='{value}'", r.stderr,
                        f"R-WC-STDERR: stderr 须具名含变量名与值 {value!r}，实得: {r.stderr!r}",
                    )
                else:
                    self.assertEqual(
                        r.returncode, 0,
                        f"合法值 {value!r} 不应 abort，rc={r.returncode} stderr={r.stderr!r}",
                    )
                    self.assertEqual(
                        r.stdout.strip(), "1" if expected else "0",
                        f"合法值 {value!r} 返回值不符（期望 {expected}）",
                    )

    def test_mutants_killed_by_distinguishing_cases(self) -> None:
        sl = self.true_slice

        def mutated(tag, old, new, count_expected=1):
            self.assertEqual(
                sl.count(old), count_expected,
                f"{tag}: 切片内锚计数={sl.count(old)}，变异锚点不唯一/缺失: {old!r}",
            )
            return _compile_slice(sl.replace(old, new), self._td.name, tag)

        # 变异体 A（R-WC-01）：翻转缺省 false -> true。
        # 区分用例 unset（期望 0），变异体返回 1 → 判红。
        bin_a = mutated(
            "mut_flip_default",
            DEFAULT_BRANCH, DEFAULT_BRANCH.replace("return false;", "return true;"),
        )
        r = _run_parser(bin_a, None)
        self.assertNotEqual(
            (r.returncode, r.stdout.strip()), (0, "0"),
            "R-WC-01 翻转缺省变异体未被 unset 区分用例杀死（空转）",
        )
        self.assertEqual(r.stdout.strip(), "1", "R-WC-01: 变异体应把缺省翻为 1")

        # 变异体 B（R-WC-03）：删 abort 分支（abort -> return false，保留 fprintf）。
        # 区分用例 "2"（期望信号 abort），变异体正常返回 0 → 判红。
        bin_b = mutated("mut_drop_abort", ABORT_ANCHOR, "return false;")
        r = _run_parser(bin_b, "2")
        self.assertEqual(
            r.returncode, 0,
            f"R-WC-03 删 abort 变异体未被非法值 '2' 杀死，rc={r.returncode}",
        )
        self.assertEqual(r.stdout.strip(), "0", "R-WC-03: 变异体应落入 return false")

        # 变异体 C（R-WC-02）：删合法分支末尾校验 v[1]=='\0'，长值 "10" 语义变化。
        # 区分用例 "10"（期望 abort），变异体返回 1 → 判红。
        bin_c = mutated(
            "mut_drop_tail_check",
            LEGAL_BRANCH, "if (v[0] == '1') return true;",
        )
        r = _run_parser(bin_c, "10")
        self.assertEqual(
            r.returncode, 0,
            f"R-WC-02 删末尾校验变异体未被长值 '10' 杀死，rc={r.returncode} stdout={r.stdout!r}",
        )
        self.assertEqual(r.stdout.strip(), "1", "R-WC-02: 变异体应把长值 '10' 宽松映射为 1")

        # 对照：真源在同一批区分用例上全部符合期望（防变异 harness 本身误判）
        self.assertEqual(_run_parser(self.true_bin, None).stdout.strip(), "0")
        self.assertLess(_run_parser(self.true_bin, "2").returncode, 0)
        self.assertLess(_run_parser(self.true_bin, "10").returncode, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
