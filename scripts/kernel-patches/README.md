# navi21-x99-highbar-dma-limit（原 r28b6 / r28b5）

针对 `.71`（`JGINYUE X99-TI D4 PLUS` + 3× RX 6800 Navi21）高地址 BAR（`> 2^44`）与 identity IOMMU 域 DMA/IOVA 宽度限制，以及设备拔出时 fence 完成保护的完整内核补丁归档。

本补丁序列均以**上游 pristine Linux `v7.0.14`** 为干净基线生成，并已通过 `patch -p1 --batch --dry-run` 与逐字节 `cmp` 校验。

## 补丁序列

1. `0001-amdgpu-gmc10-navi21-x99-highbar-dma-limit.patch`（86 行，仅修改 `drivers/gpu/drm/amd/amdgpu/gmc_v10_0.c`，**Stage-1 + Stage-2 合并**）
   - pristine `v7.0.14` `gmc_v10_0.c`：`30477` B，sha256 `ad335777fc8788118e0ade3b29dd75351e65cf280a794ebb2734e366d3320013`
   - `gmc_v10_0.c.r28b-orig`（Stage-1，`Sep 14 07:25`）：`30766` B，sha256 `2933d2c4e8e38b7d5b7bc0893ca462e2bb81571e78019a7100d790333911c518`
   - `gmc_v10_0.c.r28b5-save`（Stage-1 + Stage-2，`Nov 8 20:03`）：`32214` B，sha256 `42f052ae96213f098ca4c69c146c9f374dc28bb93381b505aa2eb879d85f65a0`
   - 校验：应用到 pristine `v7.0.14` 后，`cmp -s` 对比 `gmc_v10_0.c.r28b5-save` 结果为 **`EXACT_BYTE_MATCH`**。
   - **Stage-1 改动**：将 `dma_set_mask_and_coherent` 抬高到 48-bit（用于映射 `> 2^44` 的高物理 BAR），同时把 `adev->dev->bus_dma_limit` 钳制在 44-bit。
   - **Stage-2 改动**：
     - 新增 `#include <linux/iommu.h>` 与 `#include <linux/moduleparam.h>`；
     - 新增模块参数 `amdgpu.dma_limit_bits`（默认值 `-1`：auto，translated 域为 `44`，identity/`is_iommupt` IOMMU 域为 `46`；`0` 表示不改动；`32..64` 为显式宽度）；
     - 新增 `gmc_v10_0_dma_limit_bits()` 并动态设置 `bus_dma_limit` 与 `drm_need_swiotlb(dma_limit_bits ? dma_limit_bits : 44)`。

2. `0002-amdgpu-job-force-fence-completion-on-unplug.patch`（10 行，仅修改 `drivers/gpu/drm/amd/amdgpu/amdgpu_job.c`，**Stage-3**）
   - pristine `v7.0.14` `amdgpu_job.c`：sha256 `5b7e4acb7bbd8f4cd5bf428853f018d19786be1a9faf036b2e0c4964eb4c8978`
   - `.71` `amdgpu_job.c`（`Nov 7 09:12`）：`14220` B，520 行，sha256 `bbef3f831df001c27be64465baa1b7d5d7814d9f41cee8292ea3ab8df1d06603`
   - 改动：`@@ -99,6 +99,7 @@`，在 `device unplugged skipping recovery` 路径新增 `amdgpu_fence_driver_force_completion(ring);`。
   - 校验：应用到 pristine `v7.0.14` 后，`cmp -s` 对比 `.71` 版本结果为 **`JOB_EXACT_BYTE_MATCH`**。

## 模块参数与法医核查

- mtime 扫描：在 `.71` `/usr/src/linux-source-7.0.0/drivers/gpu/drm/amd/` 下检查晚于 `2026-09-13 00:00:00` 的 `.c`/`.h` 文件，仅命中 `gmc_v10_0.c`（`09-14`）、`amdgpu_job.c`（`11-07`）以及构建产物 `amdgpu.mod.c`（`11-08`），未见其他被修改源码文件。
- `amdgpu.dma_limit_bits`：`r28b5` `amdgpu.ko`（vermagic `7.0.14-r28b5`）中唯一的非上游自定义模块参数。
- `amdgpu.rebar`：已核查 `amdgpu_drv.c:248,1113`（mtime `2026-09-12 14:17:11`，与源码树解包时间一致），**属上游源码自带参数**，非本次补丁引入。
- `amdgpu.fixed_window_mode`：**不存在于** `amdgpu.ko` 的 `modinfo` 与 `/usr/src/linux-source-7.0.0/drivers/` 源码树中；`/etc/grub.d/41_r28b6` cmdline 中的 `amdgpu.fixed_window_mode=2` 属于惰性未知参数，内核会忽略。
- `r28b6` 运行态已不可直接回滚：`/root/cleanup-backup-20261203-041248/boot.tar` 仅含法医副本，旧 `initrd.img-7.0.14-r28b6` 不包含 `amdgpu.ko`，且 `/lib/modules/7.0.14-r28b6` 未备份。

## BIOS / ReBAR 变更提醒

`.71` 当前运行的 stock `7.0.0-44-generic` 内核**不含**上述补丁。在 X99 主板 BIOS 中开启 Above 4G Decoding / ReBAR 后，若 Navi21 BAR 被重映射到 `2^44` 以上且处于 identity IOMMU 域，`dma_map_*` 可能失败并导致用户态 `hipMemcpy2DAsync` 返回 `EINVAL`。

改完 BIOS 后建议按顺序检查：
1. `lspci -vvv` 确认 3 张 RX 6800（`05:00.0` / `08:00.0` / `0b:00.0`）的 `Region 0`、`BAR0`/`BAR2` 与 Root Port `ACSCtl`；
2. 跑 P2P 探测（`hipDeviceCanAccessPeer`）；
3. 若出现高地址 BAR + identity IOMMU 域下的 `EINVAL`，基于本补丁序列重新编译并加载 `amdgpu` 模块。
