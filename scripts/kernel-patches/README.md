# navi21-x99-highbar-dma-limit（原 r28b6 / r28b5）

针对 `.71`（`JGINYUE X99-TI D4 PLUS` + 3× RX 6800 Navi21）高地址 BAR（`> 2^44`）、P2P 48-bit 地址可达性判定、Broadwell-EP Host Bridge P2PDMA 白名单、identity/`generic_pt` IOMMU 域 DMA/IOVA 宽度限制，以及设备拔出时 fence 完成保护的完整内核补丁归档。

## 精确基线与全树零噪音审计

- **精确基线**：**Ubuntu `linux-source-7.0.0=7.0.0-31.31`**（`.config` 中 `CONFIG_VERSION_SIGNATURE="Ubuntu 7.0.0-31.31-generic 7.0.14"`）。
- **审计方法修正**：
  - 早期仅扫描 `drivers/gpu/drm/amd/` 的 mtime（晚于 `2026-09-13`），漏掉了 `mtime` 仍停留在解包时间 `2026-09-12` 的两个自定义修改文件：`amdgpu_device.c` 与 `drivers/pci/p2pdma.c`。
  - 直接对比上游 pristine Linux `v7.0.14` 会混入 `957` 个修改文件 / `13` 个缺失文件的 Ubuntu 发行版 delta 噪音（48,538 行 diff）。
  - 改用精确匹配的 **Ubuntu `7.0.0-31.31`** 做整树 SHA256 比对后（`.71:/tmp/ubuntu31-audit/custom_only.patch`），零噪音收敛出全部自定义改动共 **`4` 个文件**（`TOTAL_MISSING_FILES=0`）。
- 全部 4 个 `-p1` 补丁已于 `.71:/tmp/patch-verify/` 对 Ubuntu `7.0.0-31.31` 对应源文件完成 `patch -p1 --batch --dry-run`、真实 `patch -p1 --batch` 与 `cmp -s` 逐字节校验，结果均为 **`EXACT_BYTE_MATCH`**（0 差异、0 fuzz、0 offset）。

## 补丁序列（共 4 个文件，134 行）

1. `0001-amdgpu-gmc10-navi21-x99-highbar-dma-limit.patch`（86 行，修改 `drivers/gpu/drm/amd/amdgpu/gmc_v10_0.c`，**Stage-1 + Stage-2 合并**）
   - 基线（Ubuntu `7.0.0-31.31`）：`30477` B，mtime `2026-04-13 04:48:06`，sha256 `ad335777fc8788118e0ade3b29dd75351e65cf280a794ebb2734e366d3320013`
   - `.71` 活跃树 `gmc_v10_0.c`（Stage-1）：`30766` B，mtime `2026-09-14 07:25:53`，sha256 `2933d2c4e8e38b7d5b7bc0893ca462e2bb81571e78019a7100d790333911c518`
   - `.71` 备份 `gmc_v10_0.c.r28b5-save`（Stage-1 + Stage-2）：`32214` B，mtime `2026-11-08 20:03:00`，sha256 `42f052ae96213f098ca4c69c146c9f374dc28bb93381b505aa2eb879d85f65a0`
   - **Stage-1 改动**：将 `dma_set_mask_and_coherent` 抬高到 48-bit（用于映射 `> 2^44` 的高物理 BAR），同时把 `adev->dev->bus_dma_limit` 钳制在 44-bit。
   - **Stage-2 改动**：
     - 新增 `#include <linux/iommu.h>` 与 `#include <linux/moduleparam.h>`；
     - 新增模块参数 `amdgpu.dma_limit_bits`（默认 `-1`：auto；`0` 表示不改动；`32..64` 为显式宽度）；
     - 新增 `gmc_v10_0_dma_limit_bits()`：判定 `domain && (domain->is_iommupt || domain->type == IOMMU_DOMAIN_IDENTITY)` 时返回 `46`，否则返回 `44`；据此动态设置 `bus_dma_limit` 与 `drm_need_swiotlb(dma_limit_bits ? dma_limit_bits : 44)`。
   - 校验：应用到 Ubuntu `7.0.0-31.31` 基线后，`cmp -s` 对比 `gmc_v10_0.c.r28b5-save` → **`EXACT_BYTE_MATCH`**。

2. `0002-amdgpu-job-force-fence-completion-on-unplug.patch`（10 行，修改 `drivers/gpu/drm/amd/amdgpu/amdgpu_job.c`，**Stage-3**）
   - 基线（Ubuntu `7.0.0-31.31`）：`14174` B，mtime `2026-04-13 04:48:06`，sha256 `5b7e4acb7bbd8f4cd5bf428853f018d19786be1a9faf036b2e0c4964eb4c8978`
   - `.71` 活跃树 `amdgpu_job.c`：`14220` B，mtime `2026-11-07 09:12:19`，sha256 `bbef3f831df001c27be64465baa1b7d5d7814d9f41cee8292ea3ab8df1d06603`
   - 改动：`@@ -99,6 +99,7 @@`，在 `device unplugged skipping recovery` 路径新增 `amdgpu_fence_driver_force_completion(ring);`。
   - 校验：应用到 Ubuntu `7.0.0-31.31` 基线后，`cmp -s` 对比 `.71` 活跃树文件 → **`EXACT_BYTE_MATCH`**。

3. `0003-amdgpu-device-p2p-48bit-mc-mask.patch`（26 行，修改 `drivers/gpu/drm/amd/amdgpu/amdgpu_device.c`；**mtime 未变，早期 mtime 扫描漏掉**）
   - 基线（Ubuntu `7.0.0-31.31`）：`213770` B，mtime `2026-08-01 10:35:04`，sha256 `c3b34938de3ee26865386e032c9f3ee103925fc5ab164c88cbfc67b52cea4b93`
   - `.71` 活跃树 `amdgpu_device.c`：`213950` B，mtime `2026-09-12 14:17:11`（与解包时间一致），sha256 `0fa2aa399f9c1116ccd949a3b7680f5a8666e3928919c1592692b0bfb8e8fb09`
   - 改动：`@@ -6920,16 +6920,18 @@`，在 `amdgpu_device_is_peer_accessible()` 中，将原基于 `peer_adev->dev->dma_mask`（缺省 32-bit）的 `address_mask` 校验改为基于 48-bit `peer_adev->gmc.mc_mask`（缺省 `~((1ULL << 48) - 1)`）判定 `p2p_addressable`，使 X99 61TB 高地址 BAR（`> 44-bit`）可通过 P2P 可达性检查。
   - 校验：应用到 Ubuntu `7.0.0-31.31` 基线后，`cmp -s` 对比 `.71` 活跃树文件 → **`EXACT_BYTE_MATCH`**。

4. `0004-pci-p2pdma-broadwell-ep-6f00-whitelist.patch`（12 行，修改 `drivers/pci/p2pdma.c`；**mtime 未变，早期 mtime 扫描漏掉**）
   - 基线（Ubuntu `7.0.0-31.31`）：`32502` B，mtime `2026-08-01 10:35:04`，sha256 `8a66fabfe4f51f76e3371299ca592a0cab0316f2b97eac11997b8311df87a315`
   - `.71` 活跃树 `drivers/pci/p2pdma.c`：`32631` B，mtime `2026-09-12 14:17:10`（与解包时间一致），sha256 `ee801c25f2f22cb13e4fc98cca2a130ac1ea7d18464f7afe8366d845bbe21ecc`
   - 改动：`@@ -541,6 +541,9 @@`，在 `pci_p2pdma_whitelist[]` 中新增 `{PCI_VENDOR_ID_INTEL, 0x6f00, REQ_SAME_HOST_BRIDGE}`（Intel Broadwell-EP / Xeon E5 v4 X99 Host Bridge）。
   - 校验：应用到 Ubuntu `7.0.0-31.31` 基线后，`cmp -s` 对比 `.71` 活跃树文件 → **`EXACT_BYTE_MATCH`**。

## 关键机制、发行版差异排除与法医核查

- **`domain->is_iommupt` 为 Linux 7.0 上游字段**：见 `include/linux/iommu.h:226`（`bool is_iommupt;`）与 `drivers/iommu/generic_pt/iommu_pt.h:1190`（`domain->is_iommupt = true;`，同时 `domain->type = __IOMMU_DOMAIN_PAGING`）。因此 `0001` 的条件 `domain->is_iommupt || domain->type == IOMMU_DOMAIN_IDENTITY` 实际上会让 **`generic_pt` 域和 `identity` 域都走 46-bit `bus_dma_limit`**，其余域走 44-bit。
- **模块参数与启动参数**：
  - `amdgpu.dma_limit_bits`：`r28b5` `amdgpu.ko`（vermagic `7.0.14-r28b5`）中唯一的非上游自定义模块参数。
  - `amdgpu.rebar`：位于上游 `amdgpu_drv.c:248,1113`，属上游自带参数。
  - `amdgpu.fixed_window_mode`：原 `/etc/grub.d/41_r28b6`（现已不存在于 `.71`）中的惰性（inert）未知参数，在源码树与 `r28b5` `modinfo` 中均无消费者。
- **确认为 Ubuntu `7.0.0-31.31` 发行版自带代码（非自定义补丁）**：
  - `amdgpu_mode.h`（`amdgpu_dm_ism`）、`arch/x86/pci/{common,early}.c`（`clearmsi`/`pci_early_find_cap`）、`drivers/pci/{rebar,iov,pcie/aspm,quirks}.c`、`drivers/iommu/*` 及 `drivers/pci/p2pdma.c` 下部的 DSA/IAX/QAT ID。
- **`.config` 对比**：`/usr/src/linux-source-7.0.0/.config` 对比 `/boot/config-7.0.0-44-generic` 仅 **69 行差异**（主要是 `CONFIG_LOCALVERSION="-r28b5"`、`CONFIG_VERSION_SIGNATURE`、禁用 Rust/BTF/pahole 与清空模块签名密钥），在 IOMMU / DMA / SWIOTLB / PCI / REBAR / AMDGPU / P2P 子系统上无功能差异。
- **`r28b6` 回滚说明**：`/root/cleanup-backup-20261203-041248/boot.tar` 仅含法医副本，旧 `initrd.img-7.0.14-r28b6` 不含 `amdgpu.ko`，且 `/lib/modules/7.0.14-r28b6` 未备份。

## 逐字节校验命令结果

```text
=== DRY-RUN & APPLY (base: /tmp/ubuntu31-audit/src, work: /tmp/patch-verify/work) ===
checking file drivers/gpu/drm/amd/amdgpu/gmc_v10_0.c
patching file drivers/gpu/drm/amd/amdgpu/gmc_v10_0.c
checking file drivers/gpu/drm/amd/amdgpu/amdgpu_job.c
patching file drivers/gpu/drm/amd/amdgpu/amdgpu_job.c
checking file drivers/gpu/drm/amd/amdgpu/amdgpu_device.c
patching file drivers/gpu/drm/amd/amdgpu/amdgpu_device.c
checking file drivers/pci/p2pdma.c
patching file drivers/pci/p2pdma.c
=== CMP CHECK ===
0001: EXACT_BYTE_MATCH
0002: EXACT_BYTE_MATCH
0003: EXACT_BYTE_MATCH
0004: EXACT_BYTE_MATCH
```

## BIOS / ReBAR 变更提醒

`.71` 当前运行的 stock `7.0.0-44-generic` 内核**不含**上述补丁。在 X99 主板 BIOS 中开启 Above 4G Decoding / ReBAR 后，若 Navi21 BAR 被重映射到 `2^44` 以上且处于 identity/`generic_pt` IOMMU 域，`dma_map_*` 可能失败并导致用户态 `hipMemcpy2DAsync` 返回 `EINVAL`，同时 P2P 可达性与 Broadwell-EP Host Bridge 白名单也依赖 `0003` 与 `0004`。

改完 BIOS 后建议按顺序检查：
1. `lspci -vvv` 确认 3 张 RX 6800（`05:00.0` / `08:00.0` / `0b:00.0`）的 `Region 0`、`BAR0`/`BAR2` 与 Root Port `ACSCtl`；
2. 跑 P2P 探测（`hipDeviceCanAccessPeer`）；
3. 若出现高地址 BAR + IOMMU 域下的 `EINVAL` 或 P2P 不可用，基于本 4-patch 序列重新编译并加载对应内核/模块。

## Ubuntu `7.0.0-48.48` 现役补丁增量（`.71` 已启动内核 `7.0.14-navi21-x99-highbar-dma-limit`）

`.71` 完成 `apt-get dist-upgrade` 升级到 `linux-source-7.0.0=7.0.0-48.48` 后，基于上述 `0001..0004` 序列新增两份适配补丁并已重编启动验证（`P2P_SUMMARY=6/6`）：

- `0002-amdgpu-job-force-fence-completion-on-unplug-48.patch`（386 B）：适配 `48.48` 中 `amdgpu_fence_driver_force_completion(ring, NULL)` 的双参数签名，替代旧 `0002`。
- `0005-amdgpu-bios-vfct-exact-bus-match.patch`（496 B）：修复 Ubuntu `48.48` `drivers/gpu/drm/amd/amdgpu/amdgpu_bios.c:417` 回归（`amdgpu_acpi_vfct_match()` fallback 导致 `07:00.0`/`0a:00.0` 误加载 `04:00.0` VBIOS 并触发 `ring kiq_0.2.1.0 test failed (-110)`），改为 `return -ENODEV;` 后三张 RX 6800 均正确加载各自 VBIOS。
- 内核构建参数：`CONFIG_LOCALVERSION="-navi21-x99-highbar-dma-limit"`，启动参数 `iommu=off amdgpu.ppfeaturemask=0xffffffff`，`dma_limit_bits=-1`（auto）。
