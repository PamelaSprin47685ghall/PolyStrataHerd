# PolyStrataHerd · wip 交接

## 从这里构建

仓库根目录是唯一入口。分支 `wip` 保留当前产品代码、四条实验线及定向
验收；上游子模块仍固定且未改。使用 RX 6800/gfx1030、GNU C/C++、
ROCm 10.2 和 Ninja 的单一配置：

```sh
git switch wip
cmake --preset wip-sage
cmake --build --preset wip-sage
bash tools/delivery_smoke.sh
```

正常引擎输出为 `build/wip-sage/upstream/strata-poly`。调研和私有回放
也从同一构建图选择目标，不再为它们另建配置。私有入口包装器只进各自的
诊断镜像，不进正常引擎。启停已接入的模块用运行时选择，而不是换编译
目录；关模块做对照还须清除独立的环境开关（如 YaRN）。
过去文档里带专用镜像或手工编译的记录是历史证据，不是构建入口。

## 当前可用与未完成

- **正常产品**：保留 TurboQuant、YaRN、检查点缓冲池和专家常驻策略；
  服务的模块选择、模型路径和采样参数不改。WIP 配置中的引擎路径指向
  唯一构建输出；没有重启或部署服务。草稿解码的实验构件和直接包装入口
  不作为本分支正常服务的功能交付。
- **SAW**：用户选定原版 K4/V4（H16/G256，520 B/层/token），不继续
  将 K3 或 816 B 的 K4/Q8 验证配置当作目标。现有正常 KV 所有者的布局
  字段已收敛；SAW 实际存写、读取、独立格式恢复和 ON/OFF 尚未完成。
  过去的原版私有质量结果对比的是 Q8，不证明优于当前 Turbo4K3V。
- **BFLA**：已验证一行替换、其余 127 行不变；实测打包缺块慢于原生。
  不接入慢版。待能在原生计算前合法跳过块再验。
- **HachiWare**：已验证局部驻留与单头替换；原生历史仍有其他读者。
  待整物理组和快照所有权可迁移、旧分配可释放再验净收益。
- **LeapQuant**：单层实际冷归档和私有恢复已验证；不等同原生冷检查点
  所有权或整机省显存。待多层收益和独占转移可证，或递推能直接用
  压缩数据，再接入。

对应代码中的 `TODO(SAW-K4V4)`、`TODO(BFLA-integration)`、
`TODO(HachiWare-integration)`、`TODO(LeapQuant-integration)` 是
后续入口；完整证据范围和重开条件集中在
[research/DELIVERY-CHECKPOINT.md](research/DELIVERY-CHECKPOINT.md)。
不把独立参考、专用镜像或只注册名称算正式集成。未跑正式单流/双并发
512-token，不能据此报性能或质量通过。
