# navi21-x99-highbar-dma-limit（原 r28b6 / r28b5）

针对 `.71`（`JGINYUE X99-TI D4 PLUS` + 3× RX 6800 Navi21）高地址 BAR（`> 2^44`）与 identity IOMMU 域 DMA/IOVA 宽度限制的内核补丁归档。

## 补丁内容

- `0001-amdgpu-gmc10-navi21-x99-highbar-dma-limit.patch`（86 行，仅修改 `drivers/gpu/drm/amd/amdgpu/gmc_v10_0.c`）
- **基线说明（重要）**：`.71` 的 `/usr/src/` 与 `/var/cache/apt/archives/` 中未保留 pristine `linux-source-7.0.14` 源码压缩包，因此本 patch 是从 `.71` 上的 `gmc_v10_0.c.r28b-orig`（`sha256: 2933d2c4...`，`Sep 14 07:25`）到 `gmc_v10_0.c.r28b5-save`（`sha256: 42f052ae...`，`Nov 8 20:03`）的 **Stage-2** 精确字节 diff。
- **唯一阻塞项（clean → b6 单文件合并补丁）**：当前归档仅为 Stage-1 → Stage-2 diff；`.71` `/usr/src/linux-source-7.0.0/Makefile` 为 `7.0.14`，`.50` 仅含 `linux-headers-7.0.0-44/48`，`apt-cache policy linux-source` 仅提供 `7.0.0-44.44` / `7.0.0-48.48`。要产出相对 pristine `linux-source-7.0.14` 的单文件合并 patch（Stage-1 + Stage-2）并做 `patch --dry-run` 校验，需先提供一份 pristine `7.0.14` 的 `gmc_v10_0.c`。
- **Stage-1（已存在于 `gmc_v10_0.c.r28b-orig` 第 851–861 行）**：将 `dma_set_mask_and_coherent` 抬高到 48-bit（用于映射 `> 2^44` 的高物理 BAR），同时把 `adev->dev->bus_dma_limit` 钳制在 44-bit，并调用 `drm_need_swiotlb(44)`。
  - 若未来基于 clean 上游 Linux 7.0.x / 7.0.14 重新构建，请先在 `gmc_v10_0_sw_init()` 中按 Stage-1 调整（或直接将对应 DMA mask 块替换为 Stage-2 逻辑），再合入本补丁。
- **Stage-2（本 patch 归档）**：
  - 新增 `#include <linux/iommu.h>` 与 `#include <linux/moduleparam.h>`；
  - 新增模块参数 `amdgpu.dma_limit_bits`（默认值 `-1`：auto，translated 域为 `44`，identity/`is_iommupt` IOMMU 域为 `46`；`0` 表示不改动；`32..64` 为显式宽度）；
  - 新增 `gmc_v10_0_dma_limit_bits()` 并动态设置 `bus_dma_limit` 与 `drm_need_swiotlb(dma_limit_bits ? dma_limit_bits : 44)`。

## 模块参数与法医核查

- `amdgpu.dma_limit_bits`：`r28b5` `amdgpu.ko`（vermagic `7.0.14-r28b5`）中唯一的非上游自定义模块参数。
- `amdgpu.rebar`：已核查 `amdgpu_drv.c:248,1113`（mtime `2026-09-12 14:17:11`，与源码树解包时间一致），**属上游源码自带参数**，非本次补丁引入。
- `amdgpu.fixed_window_mode`：**不存在于** `amdgpu.ko` 的 `modinfo` 与 `/usr/src/linux-source-7.0.0/drivers/` 源码树中；`/etc/grub.d/41_r28b6` cmdline 中的 `amdgpu.fixed_window_mode=2` 属于惰性未知参数，内核会忽略。
- `amdgpu_job.c`（520 行，`Nov 7 09:12`）：无 `.r28b*-save` 备份文件，grep 未见 `r28|x99|navi|bar|dma_limit|fixed_window` 等自定义痕迹。
- `r28b6` 运行态已不可直接回滚：`/root/cleanup-backup-20261203-041248/boot.tar` 仅含法医副本，旧 `initrd.img-7.0.14-r28b6` 不包含 `amdgpu.ko`，且 `/lib/modules/7.0.14-r28b6` 未备份。

## BIOS / ReBAR 变更提醒

`.71` 当前运行的 stock `7.0.0-44-generic` 内核**不含**本补丁。在 X99 主板 BIOS 中开启 Above 4G Decoding / ReBAR 后，若 Navi21 BAR 被重映射到 `2^44` 以上且处于 identity IOMMU 域，`dma_map_*` 可能失败并导致用户态 `hipMemcpy2DAsync` 返回 `EINVAL`。

改完 BIOS 后建议按顺序检查：
1. `lspci -vvv` 确认 3 张 RX 6800（`05:00.0` / `08:00.0` / `0b:00.0`）的 `Region 0`、`BAR0`/`BAR2` 与 Root Port `ACSCtl`；
2. 跑 P2P 探测（`hipDeviceCanAccessPeer`）；
3. 若出现高地址 BAR + identity IOMMU 域下的 `EINVAL`，基于本补丁重新编译并加载 `amdgpu` 模块。
