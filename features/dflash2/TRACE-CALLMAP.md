# 单序列调用轨迹（诊断，不是性能验收）

执行：`HERD_MODULES=dflash2-callmap HERD_SEAM_TRACE=1`，Sage GGUF，`--batch 0 --max-context 2048 --tokens 248044,100,101,102,100,101,102,100,101,102 --max-new 8`；第一趟加 `--no-graphs`，第二趟不加。stdout 两趟均为 `100,101,102,100,101,102,100,101`。输入是用于触发重复片段 lookup 的合成 token，不是自然语言；6/6 猜测属于上游 lookup，不是 DFlash2。日志里的速率不是 AGENTS 指定的 512 token 验收。

构建：`cmake -S . -B build-turbo -DHERD_DFLASH2_TRACE=ON -DHERD_FEATURE_DFLASH2_CALLMAP=ON && cmake --build build-turbo --target strata-poly -j4`；本运行指定 `HERD_MODULES=dflash2-callmap`，没有启用 TurboQuant。

## 按顺序阅读

1. `read enter pos=0 n=9` → 其内部 `eval enter pos=0 n=9` → 八个 `tail` 的 enter/return → `eval return pos=9` → `read return pos=9`：这个短提示的前九个 token 在 read 内由 eval 前向处理。不能因此推断长提示的 layer-major read 也调用 eval。
2. `eval enter pos=9 n=1` → 八层 tail → `eval return pos=10`：最后一个提示 token 前向使位置从 9 进到 10。
3. `window enter pos=10 n=4` → 八层 tail → `window return pos=10`：本次 window 自己执行前向，不经过被跟踪的 eval，返回时位置不动。随后 `keep enter pos=10 n=4` → `keep return pos=14`，提交四行。
4. 第二个 `window enter pos=14 n=4` → `window return pos=14`；`keep enter pos=14 n=3` → `keep return pos=17`，只提交三行。无图日志中此 window 同样有八层 tail；keep 内没有 tail。因此这一样本中前向发生在 window，不在 keep。
5. 开图日志首次 window 仍有八层 host tail，第二次同形 window 没有 host tail；可观察到已启用图时 host tail 不再每轮执行。仅凭此日志不单独证明具体图节点或图录制时序。
6. 两次均无 `step` / `step_guess` 事件；这仅说明本次 batch=0 样本没有调用它们，不代表 batch 模式。

采集位置：无图时，八个目标层各自的 `Qwen35::layer_tail` 返回后、下一层前，是本样本 eval 和 window 都经过的位置；必须在 read/eval/window 上下文关联行号，并用 keep 决定哪些候选行提交。开图时不能依赖每次 replay 执行 host tail，图内插入捕获或另行设计是必要的工程工作，尚未在此验证。

以下保留两趟完整原始 stderr；`pos` 是调用当时 Engine::pos，`slots` 是 Options::batch，`in_step` 是 Engine::in_step_，`graphs` 是 Options::graphs；tail 层号为零基。

## 无图：原始 stderr

```text
[herd] seam 'callmap.eval' @ 0x5bcf2b60ba90 module=dflash2-callmap
[herd] seam 'callmap.read' @ 0x5bcf2b60be00 module=dflash2-callmap
[herd] seam 'callmap.window' @ 0x5bcf2b6089e0 module=dflash2-callmap
[herd] seam 'callmap.keep' @ 0x5bcf2b608e90 module=dflash2-callmap
[herd] seam 'callmap.step' @ 0x5bcf2b610b00 module=dflash2-callmap
[herd] seam 'callmap.step_guess' @ 0x5bcf2b60e8f0 module=dflash2-callmap
[herd] seam 'callmap.tail' @ 0x5bcf2b6744c0 module=dflash2-callmap
[herd] 7 seam(s) live (0 from the herd_seams section)
strata-poly: GPU device 0 of 1: the *_VISIBLE_DEVICES variable is set, so all 1 visible device(s) are kept
strata-poly: STRATA_GDN_MMA: unchanged (needs a CUDA build)
strata-poly: loaded in 11.8 s; 10240 of 10240 routed experts in VRAM (11.5 GiB), 3 CPU threads
[callmap] read enter pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] eval enter pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=1 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail return layer=1 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=6 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail return layer=6 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=11 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail return layer=11 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=16 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail return layer=16 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=22 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail return layer=22 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=27 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail return layer=27 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=32 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail return layer=32 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=37 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] tail return layer=37 pos=0 n=9 slots=0 in_step=0 graphs=0
[callmap] eval return pos=9 n=9 slots=0 in_step=0 graphs=0
[callmap] read return pos=9 n=9 slots=0 in_step=0 graphs=0
[callmap] eval enter pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=1 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail return layer=1 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=6 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail return layer=6 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=11 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail return layer=11 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=16 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail return layer=16 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=22 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail return layer=22 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=27 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail return layer=27 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=32 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail return layer=32 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=37 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] tail return layer=37 pos=9 n=1 slots=0 in_step=0 graphs=0
[callmap] eval return pos=10 n=1 slots=0 in_step=0 graphs=0
[callmap] window enter pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=1 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=1 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=6 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=6 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=11 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=11 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=16 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=16 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=22 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=22 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=27 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=27 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=32 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=32 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=37 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=37 pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] window return pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] keep enter pos=10 n=4 slots=0 in_step=0 graphs=0
[callmap] keep return pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] window enter pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=1 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=1 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=6 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=6 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=11 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=11 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=16 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=16 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=22 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=22 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=27 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=27 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=32 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=32 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail enter layer=37 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] tail return layer=37 pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] window return pos=14 n=4 slots=0 in_step=0 graphs=0
[callmap] keep enter pos=14 n=3 slots=0 in_step=0 graphs=0
[callmap] keep return pos=17 n=3 slots=0 in_step=0 graphs=0
prompt 10 tokens 32.6 tok/s, generated 8 tokens 181.18 tok/s (length); experts from VRAM 100.0%, CPU experts 0.0 ms/token, router wait 1.3 ms/token, 0 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 6 of 6 guessed tokens right

```

## 开图：原始 stderr

```text
[herd] seam 'callmap.eval' @ 0x5fe203d9ea90 module=dflash2-callmap
[herd] seam 'callmap.read' @ 0x5fe203d9ee00 module=dflash2-callmap
[herd] seam 'callmap.window' @ 0x5fe203d9b9e0 module=dflash2-callmap
[herd] seam 'callmap.keep' @ 0x5fe203d9be90 module=dflash2-callmap
[herd] seam 'callmap.step' @ 0x5fe203da3b00 module=dflash2-callmap
[herd] seam 'callmap.step_guess' @ 0x5fe203da18f0 module=dflash2-callmap
[herd] seam 'callmap.tail' @ 0x5fe203e074c0 module=dflash2-callmap
[herd] 7 seam(s) live (0 from the herd_seams section)
strata-poly: GPU device 0 of 1: the *_VISIBLE_DEVICES variable is set, so all 1 visible device(s) are kept
strata-poly: STRATA_GDN_MMA: unchanged (needs a CUDA build)
strata-poly: loaded in 11.4 s; 10240 of 10240 routed experts in VRAM (11.5 GiB), 3 CPU threads
[callmap] read enter pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] eval enter pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=1 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail return layer=1 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=6 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail return layer=6 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=11 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail return layer=11 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=16 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail return layer=16 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=22 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail return layer=22 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=27 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail return layer=27 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=32 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail return layer=32 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=37 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] tail return layer=37 pos=0 n=9 slots=0 in_step=0 graphs=1
[callmap] eval return pos=9 n=9 slots=0 in_step=0 graphs=1
[callmap] read return pos=9 n=9 slots=0 in_step=0 graphs=1
[callmap] eval enter pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=1 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail return layer=1 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=6 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail return layer=6 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=11 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail return layer=11 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=16 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail return layer=16 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=22 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail return layer=22 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=27 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail return layer=27 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=32 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail return layer=32 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=37 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] tail return layer=37 pos=9 n=1 slots=0 in_step=0 graphs=1
[callmap] eval return pos=10 n=1 slots=0 in_step=0 graphs=1
[callmap] window enter pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=1 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail return layer=1 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=6 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail return layer=6 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=11 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail return layer=11 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=16 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail return layer=16 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=22 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail return layer=22 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=27 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail return layer=27 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=32 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail return layer=32 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail enter layer=37 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] tail return layer=37 pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] window return pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] keep enter pos=10 n=4 slots=0 in_step=0 graphs=1
[callmap] keep return pos=14 n=4 slots=0 in_step=0 graphs=1
[callmap] window enter pos=14 n=4 slots=0 in_step=0 graphs=1
[callmap] window return pos=14 n=4 slots=0 in_step=0 graphs=1
[callmap] keep enter pos=14 n=3 slots=0 in_step=0 graphs=1
[callmap] keep return pos=17 n=3 slots=0 in_step=0 graphs=1
prompt 10 tokens 29.2 tok/s, generated 8 tokens 141.69 tok/s (length); experts from VRAM 100.0%, CPU experts 0.0 ms/token, router wait 1.3 ms/token, 0 experts swapped into VRAM, 0 experts uploaded ahead for 0 uses, 0 left out, 6 of 6 guessed tokens right

```
