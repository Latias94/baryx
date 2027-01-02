<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/logo-light.svg">
  <img alt="Baryx" src="https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/logo-dark.svg" width="76">
</picture>

# Baryx

**相同输入，相同物理——无论哪台设备，永远不失步。**

为真实游戏打造的纯 Rust 2D / 3D 物理引擎，内置角色、载具、布娃娃、绳索、重力场与软体布料，在 Windows、macOS、ARM 与浏览器上跑出完全一致的结果。

[![CI](https://github.com/Latias94/baryx/actions/workflows/ci.yml/badge.svg)](https://github.com/Latias94/baryx/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-45efb5)](#许可证)
[![Rust](https://img.shields.io/badge/Rust-1.88%2B%20(verim%201.85%2B)-ffb454)](https://github.com/Latias94/baryx/blob/main/Cargo.toml)
[![no_std](https://img.shields.io/badge/no__std-%2B%20alloc-38bdf8)](#cargo-特性)
[![WASM](https://img.shields.io/badge/WASM-simd128-7965d6)](#cargo-特性)
[![Docs](https://img.shields.io/badge/docs-guide-0e7490)](https://frankorz.com/baryx/zh-cn/)

[**在线 WASM 演练场（18 个场景）**](https://frankorz.com/baryx/zh-cn/showcase/playground/) · [**双端回放与实时调试器**](https://frankorz.com/baryx/zh-cn/showcase/replayer/) · [**关联生态**](https://frankorz.com/baryx/zh-cn/showcase/ecosystem/) · [**使用指南**](https://frankorz.com/baryx/zh-cn/) · [**宿主引擎集成**](https://github.com/Latias94/baryx/blob/main/docs/host-integration.zh-CN.md) · [API 文档](https://docs.rs/baryx) · [基准测试](#基准测试) · [示例](#示例)

[English](https://github.com/Latias94/baryx/blob/main/README.md) · **简体中文**

</div>

| [3D · 堆叠撞击](https://github.com/Latias94/baryx/blob/main/examples/hello_3d.rs) ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=pyramid)) | [2D · 旋转滚筒](https://github.com/Latias94/baryx/blob/main/examples/joints_and_terrain_2d.rs) ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=tumbler)) |
| :---: | :---: |
| ![球体撞击趋于稳定的盒体金字塔，珊瑚色圆点标记接触点。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/pyramid-3d.gif) | ![旋转滚筒搅拌 2D 盒体、圆形与胶囊体。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/tumbler-2d.gif) |
| **[回滚 · 0 比特偏差精确重放](https://github.com/Latias94/baryx/blob/main/examples/rollback_netcode.rs)** ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=rollback)) | **[角色 · 楼梯与移动升降台](https://github.com/Latias94/baryx/blob/main/examples/character_virtual.rs)** ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=character)) |
| ![施加偏离冲量后哈希发生变化；恢复快照并重放原始输入后，状态摘要与基准完全一致。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/rollback-replay.gif) | ![虚拟胶囊体角色登上四级台阶并搭乘移动平台。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/character-stairs.gif) |

以上录制均直接通过 Baryx 的 `DebugDraw` 回调生成（[tools/record-gifs](https://github.com/Latias94/baryx/tree/main/tools/record-gifs)）。回滚 HUD 在每一个仿真 tick 校验内部 BLAKE3 状态摘要的全部 32 字节。

<details>
<summary>更多录制演示与在线场景（关节、载具、布娃娃、50 km f64 大世界、柔体、浮力、可断裂吊桥、体素与 VHACD、二次元长发百褶裙、2D 悬挂赛车）</summary>

| [关节 · 铰链悬索桥](https://github.com/Latias94/baryx/blob/main/examples/joints_3d.rs) ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=joints)) | [载具 · 四轮悬架](https://github.com/Latias94/baryx/blob/main/examples/vehicle_3d.rs) ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=vehicle)) |
| :---: | :---: |
| ![八块桥板组成的悬链线铰链悬索桥接住落下的重球。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/joints-bridge.gif) | ![四只虚拟车轮搭配阿克曼转向碾过减速带并压缩悬架。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/vehicle-3d.gif) |
| **[布娃娃 · 被动倒地 vs 主动姿态恢复](https://github.com/Latias94/baryx/blob/main/examples/ragdoll_active.rs)** ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=ragdoll)) | **[大世界 · 50 km 处 `f64` vs `f32`](https://github.com/Latias94/baryx/blob/main/examples/large_world_f64.rs)** |
| ![一具布娃娃保持倒地，另一具借助关节马达与骨盆弹簧主动起身恢复姿态。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/ragdoll-active.gif) | ![f64 坐标下的亚厘米级平滑运动与未平移原点的 f32 世界对比。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/large-world-f64.gif) |
| **[柔体 · 布料与体积软立方体](https://github.com/Latias94/baryx/blob/main/examples/softbody_cloth_and_volume.rs)** ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=8)) | **[浮力 · 浮筏与漂浮木箱](https://github.com/Latias94/baryx/blob/main/examples/buoyancy_and_destruction.rs)** ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=9)) |
| ![在风场下鼓动的 XPBD 布料旁，四面体体积柔体立方体弹性回弹。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/softbody-cloth.gif) | ![多浮筒浮筏与木箱在 BuoyancySurface3d 水面上起伏摇晃。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/buoyancy-raft.gif) |
| **[可断裂 · 桥梁受冲击崩断](https://github.com/Latias94/baryx/blob/main/examples/breakable_and_mechanical_joints.rs)** ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=10)) | **[体素与 VHACD · 体素地形上的凹面拱门](https://github.com/Latias94/baryx/blob/main/examples/voxel_and_vhacd.rs)** ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=11)) |
| ![重物砸落可断裂吊桥，中央铰链关节干净利落地断裂。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/breakable-bridge.gif) | ![经 VHACD 凸分解的凹面拱门矗立在 VoxelGrid3d 体素地形上，动态刚体穿过拱洞。](https://raw.githubusercontent.com/Latias94/baryx/main/docs/assets/gifs/voxel-vhacd.gif) |
| **[二次元长发与百褶裙（VRM）](https://github.com/Latias94/baryx/blob/main/examples/anime_hair_and_skirt.rs)** ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=anime-cloth)) | **[2D 悬挂赛车与风场](https://github.com/Latias94/baryx/blob/main/examples/wheel_car_and_wind_2d.rs)** ([在线试玩 ↗](https://frankorz.com/baryx/zh-cn/showcase/playground/?scene=wheel-car-2d)) |
| 浏览器 WASM 实时驱动 Cosserat 弹性杆发丝 + 双层百褶裙 + 锥形胶囊代理 + 气旋风场与 0-bit 回滚。 | 由 `WheelJoint2d` 弹簧阻尼悬挂驱动的 2D 赛车翻越零幽灵边 `ChainDesc2d` 山丘，支持交互式径向 `explode` 爆炸。 |

</details>

## 为什么选择 Baryx？

- **跨平台逐比特回放。** 固定输入和配置相同时，`Scalar4`、`Sse2`、`Avx2`（8 路）、`Neon` 与 `Wasm128` 在 1–16 个工作线程下产生相同结果。回滚期间可继续使用 SIMD。
- **一套适配层支持四种世界。** `World2dCore<P>` 与 `World3dCore<P>` 提供对称的步进、查询、录制和回滚接口。默认世界使用 `f32`，`f64-world` 额外提供双精度位置。两个引擎按维度隔离，支持 `no_std` + `alloc`，无需 C++ 工具链或指定 ECS。
- **按帧回滚世界和角色。** 预留容量后，写时复制快照和强类型 `CharacterSnapshot2d` / `CharacterSnapshot3d` 支持稳态零分配回滚。导入检查点后用 `validate_rollback_capacity` 校验下一步候选对预算。`try_sync_transaction_with_scratch` 复用缓冲区，`TransactionError` 区分操作失败后成功回滚与恢复本身失败。
- **由宿主决定何时重演。** `reconcile_body_state_with_sleep` 在小幅纠偏时保留接触热启动。设置 `OverThresholdAction::RejectWithoutMutation` 后，超限返回 `ReconcileOutcome::ExceededThreshold`，保留预测状态。用 `BARYXDLT` 传送增量，按需调用 `set_determinism_log_enabled` 定位失步。
- **流式编辑体素地形。** `VoxelBoundaryHalo3d` 提供邻块占据信息，可剔除内部接缝并焊接棱边。`VoxelGrid3d` 挖空或被六面封闭后仍保留 `ShapeId`。无非零材质的 `16^3` 区块在 `BARYXWLD` 中约占 550 B。
- **按场景调优运动学边界与接触钩子。** 8 路 SIMD 接触与关节求解器支持被动关节摩擦（`RevoluteJoint3d`、`SwingTwistJoint3d`）以及默认开启的 `SolverConfig::enable_kinematic_containment`，兼顾滚筒压碎机与开放平台。接触修改钩子按形状显式开启（`ShapeDesc::with_contact_hooks`），求解后回调按流形门控，避免无关碰撞开销。
- **按需组合玩法扩展。** 角色新增封闭多平面挤压检测，载具新增 `MultiRayPatch` 与 `RoundedCylinder3d` 车轮探测，布娃娃新增世界原生的铰接体闭环约束（`create_articulation_loop`），并与 XPBD 柔体同帧回滚。`ReadOnlyQuerySnapshot3d` 支持步进期间无锁查询，`BARYXREC` 与浏览器实时调试器可用于排查回放分歧。
- **独立的确定性数学库。** [verim](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md) 支持 Rust 1.85+ 和 `no_std`，无需分配器或强制依赖，提供 `f32` / `f64` SIMD、四元数量化与可选的 `serde`。

## 30 秒快速上手

需要 Rust **1.88+**（单独使用 `verim` 仅需 Rust **1.85+**）。拉取仓库后即可直接运行任意示例：

```sh
cargo run --locked --example hello_2d
cargo run --locked --features character --example joints_and_terrain_2d
cargo run --locked --example hello_3d
```

在项目中引入门面 crate：

```toml
[dependencies]
baryx = "0.8"
```

### 2D · 让一个圆形自由下落一步

```rust
use baryx::d2::prelude::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World2d::new();
    let ball = world.create_body(BodyDesc2d::dynamic_at(Vec2::Y))?;
    let shape = Shape2d::Circle(Circle2d::try_new(0.25)?);
    world.attach_shape(ball, ShapeDesc2d::new(shape))?;
    world.step(1.0 / 60.0)?;
    println!("moved={}", world.moved_bodies().len());
    Ok(())
}
```

### 3D · 捕获快照、步进并精确回滚球体

```rust
use baryx::d3::prelude::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let ball = world.create_body(BodyDesc3d::dynamic_at(Vec3::Y))?;
    let shape = Shape3d::Sphere(Sphere3d::try_new(0.25)?);
    world.attach_shape(ball, ShapeDesc3d::new(shape))?;
    let mut before = World3dSnapshot::default();
    world.capture_snapshot(&mut before);
    world.step(1.0 / 60.0)?;
    world.restore_snapshot(&before)?;
    assert_eq!(world.body_transform(ball).unwrap().p, Vec3::Y);
    Ok(())
}
```

> 正在集成到游戏引擎、ECS 调度循环或动画/IK 管线中？请阅读单一事实来源的 [**宿主引擎集成最佳实践**](https://github.com/Latias94/baryx/blob/main/docs/host-integration.zh-CN.md)，了解标准固定步长帧序、`render_origin` 精度桥接、`started_inside` / `ShapeCastStatus` 语义以及回滚状态规范。

## 基准测试

Baryx v0.8 在核心仿真中达到 **34 / 34 PASS**、空间查询 **7 / 7 PASS**、全规模扩展 **16 / 16 PASS** 且运行时稳态零堆分配。全部场景均采用默认求解器参数、统一 C17 夹具与独立的 `f64` 稳定性验证器（`FAIL` 表示未过稳定性门禁，耗时越低越快）。

### v0.8 稳定性与吞吐亮点

- **稳定性里程碑（Windows i7-11700 与 `ubuntu-latest` CI）**：`physics-compare --suite core` 通过数由 v0.7 的 **28 / 34** 升至 **34 / 34（100% PASS）**，空间查询保持 **7 / 7 PASS**，确定性 `3D-MixedMesh-2k` 收尾穿透由 `12.19 mm` 降至 `6.80 mm`。
- **空间查询与高速 CCD（`ubuntu-latest` CI，1T）**：`3D-RayMesh-128k` 达 **210.3 ns/次**（比 Rapier3D 的 `500.6 ns` 快 `2.38×`），`3D-CapsuleSweep-50k` 达 **505.1 ns/次**（比 Rapier3D 的 `1777.3 ns` 快 `3.52×`），`3D-CCD-Wall` 为 **13.39 ms**，`2D-CCD-Wall` 为 **12.71 ms**。
- **扩展与小场景**：在 `ubuntu-latest` CI 上，`E1–E15, V1` 全部 **16 / 16 PASS** 且所有运行时负载维持 **0 稳态分配**（`E1` 256 角色 `2.56 ms`、`E2` 24 载具 `4.45 ms`、`E3` 24 布娃娃 `5.80 ms`、`E4` 布料 `1.22 ms`、`E10` `BARYXWLD` `314.5 / 240.5 MiB/s`、`E11` 二次元长发/裙 `1.76 ms`、`E14` 36 槽回滚 `1.39 ms`）；`2D-SmallScene-100` 在 Windows i7-11700 上耗时 **0.069 ms**。

### 七引擎基线（v0.7，Windows i7-11700）

下表记录基于[对比框架](https://github.com/Latias94/baryx/tree/main/bench/compare)在空闲 Intel Core i7-11700（8C/16T，AVX2，Windows 11 x64，Rust 1.100.0，MSVC Release；Jolt 5.7.0 开启 `CROSS_PLATFORM_DETERMINISTIC=ON`）测得的 v0.7 七引擎基线。该基线上 Baryx 核心仿真通过 **28 / 34**（Box3D/Box2D、PhysX、Rapier、Jolt 通过 6–10 / 34）、空间查询通过 **7 / 7**；v0.8 已攻克剩余三项场景（`3D-Tumbler-2k`、`2D-Tumbler-1k`、`2D-RainChurn-1k`）达成 **34 / 34**。

所有运行均启用默认的 `SolverConfig::enable_kinematic_containment = true`，为滚筒和压碎机提供 CCD 后的有界防穿出投影。开放式移动平台可设为 `false` 以跳过该投影获取更高吞吐。

### 空间查询（1T，ns/次，七引擎基线）

| 负载 | Baryx 0.7 | PhysX | Rapier | Jolt | Box3D / Box2D |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3D-Raycast-50k` | **255.3** | 489.5 | 592.9 | 728.0 | 818.8 |
| `3D-RayMesh-128k` | 517.8 | **299.9** | 599.9 | 454.3 | 615.2 |
| `3D-CapsuleSweep-50k` | 800.7 | **717.9** | 1605.3 | 1006.8 | 1026.3 |
| `3D-BoxOverlap-50k` | **250.7** | 520.0 | 506.7 | 1625.6 | 918.4 |
| `2D-Raycast-10k` | **201.5** | — | 340.8 | — | 402.0 |
| `2D-CapsuleSweep-10k` | **305.2** | — | 678.6 | — | 694.3 |
| `2D-BoxOverlap-10k` | **129.2** | — | 184.4 | — | 473.9 |

### 精选仿真（每步 p50，ms，七引擎基线）

成对数值按 `1T / 8T` 排列（休眠与 CCD 行仅列 `1T`），破折号表示未列出数据。加粗表示表中通过验证的最快成绩。

#### 3D 仿真

| 负载 | Baryx 0.7 | PhysX | Rapier | Jolt | Box3D |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3D-OneIsland-4k` | **4.49 / 1.50** | FAIL | 19.55 / 4.00 | FAIL | 20.72 / 3.85 |
| `3D-JointGrid-10k` | **12.22 / 4.25** | FAIL | FAIL | FAIL | 47.55 / 119.81 |
| `3D-Pyramid-5k` | 13.90 / 4.00 | **10.51** / 3.30 | — / 4.86 | — / 4.07 | 10.59 / **2.65** |
| `3D-Stacks-5k` | **7.75 / 2.16** | FAIL | FAIL | FAIL | FAIL |
| `3D-Sleeping-50k` | 0.330 | 0.55 | FAIL | 0.87 | **0.21** |
| `3D-ManyIslands-4k` | 5.15 / 1.54 | — / 1.36 | — / 1.96 | — / **1.29** | — / 34.91 |
| `3D-MeshDrop-4k` | 13.81 / 3.07 | 8.32 / 2.50 | 8.17 / 3.04 | FAIL | **3.22 / 0.84** |
| `3D-MixedMesh-2k` | **27.14 / 7.80** | FAIL | FAIL | FAIL | FAIL |
| `3D-RainChurn-2k` | **3.27 / 1.32** | FAIL | FAIL | FAIL | 4.69 / 1.50 |
| `3D-HeavyOnLight-100` | **0.579 / 0.412** | FAIL | FAIL | FAIL | FAIL |
| `3D-CCD-Wall` | 31.31 | 31.27 | FAIL | **10.71** | 17.48 |

上表为套件成绩；Windows i7-11700 单独运行时，`3D-MeshDrop-4k` 为 **11.08 / 2.42 ms**（零逃逸），`3D-MixedMesh-2k` 为 **24.09 / 7.20 ms**。在 `3D-Sleeping-50k` 中，Baryx 分别为 PhysX 的 1.67 倍与 Jolt 的 2.64 倍。

#### 2D 仿真

| 负载 | Baryx 0.7 | Rapier | Box2D |
| --- | ---: | ---: | ---: |
| `2D-JointGrid-10k` | **3.24 / 1.32** | FAIL | 6.18 / 1.48 |
| `2D-Pyramid-500` | 0.355 / 0.247 | 0.37 / 0.41 | **0.13 / 0.09** |
| `2D-Sleeping-10k` | 0.083 | FAIL | **0.04** |
| `2D-HeavyOnLight-100` | **0.184 / 0.225** | FAIL | FAIL |
| `2D-CCD-Wall` | 33.14 | FAIL | **6.68** |

### 全量扩展、持久化与长时压测（`baryx-bench`，**16 / 16 PASS**）

全部 16 项全规模门禁（`--suite extensions --scale full`）在 `ubuntu-latest` CI 上均通过，全部运行时扩展负载（`E1–E8`、`E11–E15`）维持 **0 稳态堆分配** 与跨 ISA / 1–16 线程 0 比特偏差：

- **玩法与柔体运行时（`ubuntu-latest` CI，`p50 ms`，0 稳态分配）**：`E1` 256 个 `CharacterVirtual3d` **2.56 ms**、`E2` 24 辆混合载具 **4.45 ms**、`E3` 24 具布娃娃 **5.80 ms**、`E4` 900 质点布料 **1.22 ms**、`E5` 1,296 四面体 Neo-Hookean FEM **3.57 ms**（0 翻转）、`E6` 4 片布料+动球 **0.85 ms**、`E7` 64 刚体浮力 **1.51 ms**、`E11` 二次元长发+双层裙 **1.76 ms**（0 穿模）、`E13` 主动 `PhysicsControl` 铰接布娃娃 **3.40 ms**、`E14` 36 槽深度回滚环 **1.39 ms**（0 分歧）。
- **持久化、VHACD 与长时浸泡压测**：`ubuntu-latest` CI 上 `E10` `BARYXWLD` v1 编码 **314.5 MiB/s** / 解码 **240.5 MiB/s**（0 重编码差异 / 0 回放偏差），`V1` `baryx-vhacd` 零误穿孔洞通过；Windows i7-11700 上 `B1`/`B5`/`B6` 3,600 帧长时压测 **3 / 3 PASS**，`B5` 50k 休眠/唤醒全量 BVH 重建为 **0 次**，`B6` 10k 关节网格 8T `p99 = 9.24 ms`（`3.56 mm` RMS）。

### 独立数学库 `verim`（`verim-bench`，ns/op，3 次中位数，16,384 项/批）

`verim` 强制保障跨指令集逐比特一致（`Scalar4 == Sse2 == Avx2 == Neon == Wasm128`，零 FMA、零 `libm`；已于 Windows x86-64、Apple Silicon `aarch64` 及 `wasm32-wasip1 +simd128` via `wasmtime` 三平台实机验证：`0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`）。下方 3 次空闲运行中位数与 [`crates/verim/README.md`](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md#performance) 完全同步（Intel Core i7-11700 Windows x86-64，Rust 1.100.0，Release + thin LTO）：

| 线性代数（`f32`） | `verim`（ns/op） | 相对 `glam 0.34.4` / `nalgebra 0.35.0` 亮点 | 超越函数与 `f64` | 标量 / S2 | AVX2（8× / 4×） | 亮点 |
| --- | ---: | --- | --- | ---: | ---: | --- |
| `Quat` 乘法 + 旋转 `Vec3` | **3.006** | **比 `glam` 快 1.61×**（`4.837`） | `sin_cos`（`f32`） | `7.114` | **1.029** | **12.4× 快于 `std`**，**15.3× 快于 `simba + libm_force`** |
| `Quat::slerp` | **23.096** | **比 `nalgebra` 快 1.29×**（`29.898`），零 `libm` | `atan2`（`f32`） | `1.838` | **0.992** | **16.1× 快于 `std`**，**19.0× 快于 `simba + libm_force`**，≤ 2 ULP |
| `Mat4` 乘法 | **4.735** | **比 `nalgebra` 快 1.70×**（`8.039`） | `exp` / `ln`（`f32`） | `1.444` / `1.937` | **1.184** / **1.365** | **2.3× 快于 `std`**，≤ 1 ULP |
| `Mat4` 求逆（`_or_zero`） | **9.952** | **比 `nalgebra` 快 3.63×**（`36.136`） | `powf`（`f32`） | `11.859` | **2.831** | **2.59× 快于 `std`**，**17.7× 快于 `simba + libm_force`** |
| `Vec3::normalize_or_zero` | **1.574** | 溢出与次正规数安全（`glam` `1.505`） | `f64` distance / `slab_aabb` | `0.980` / `1.511` | **0.828** / **0.849** | 5 后端零 FMA `Simd64` |

完整评测方法、p99 尾延迟、`E1–E15` 与 `V1` 明细、四元数网络量化耗时（`u32` 打包/解包 **11.372 / 7.601 ns**，`u64` **10.594 / 7.778 ns**）以及复现命令详见 [基准测试方法指南](https://frankorz.com/baryx/zh-cn/benchmarks/overview/)。

[完整基准测试方法](https://frankorz.com/baryx/zh-cn/benchmarks/overview/) · [`verim` 数学基准测试](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md#performance) · [测试夹具与门禁](https://github.com/Latias94/baryx/blob/main/bench/README.md) · [跨引擎评测框架](https://github.com/Latias94/baryx/blob/main/bench/compare/README.md)

## 工作区架构

13 个可发布 crate 从第 0 层的零依赖数学库到第 5 层的统一门面构成严格的 DAG。`baryx-2d` 绝不拉入 3D 代码，`baryx-3d` 也绝不拉入 2D 代码。

| 层级 | Crate | 职责 | MSRV | `unsafe` |
| ---: | --- | --- | ---: | --- |
| 5 | [baryx](https://github.com/Latias94/baryx/blob/main/src/lib.rs) | 跨维度与扩展模块的统一门面 | 1.88 | 禁止（Forbidden） |
| 4 | [baryx-character](https://github.com/Latias94/baryx/tree/main/crates/baryx-character) | 2D/3D `CharacterVirtual`（楼梯、斜坡、移动支撑物） | 1.88 | 禁止（Forbidden） |
| 4 | [baryx-vehicle](https://github.com/Latias94/baryx/tree/main/crates/baryx-vehicle) | 3D 轮式、摩托车与履带载具控制器 | 1.88 | 禁止（Forbidden） |
| 4 | [baryx-ragdoll](https://github.com/Latias94/baryx/tree/main/crates/baryx-ragdoll) | 池化布娃娃、主动姿态驱动与铰接体 | 1.88 | 禁止（Forbidden） |
| 4 | [baryx-softbody](https://github.com/Latias94/baryx/tree/main/crates/baryx-softbody) | 确定性 XPBD 布料与体积柔体 | 1.88 | 禁止（Forbidden） |
| 3 | [baryx-2d](https://github.com/Latias94/baryx/tree/main/crates/baryx-2d) | 2D 刚体世界、8 路宽 SIMD 接触与关节、CCD、二进制编解码 | 1.88 | 禁止（Forbidden） |
| 3 | [baryx-3d](https://github.com/Latias94/baryx/tree/main/crates/baryx-3d) | 3D 刚体世界、8 路宽关节、浮力、流式加载、二进制编解码 | 1.88 | 禁止（Forbidden） |
| 3 | [baryx-vhacd](https://github.com/Latias94/baryx/tree/main/crates/baryx-vhacd) | 确定性纯 Rust 离线凸分解 | 1.88 | 禁止（Forbidden） |
| 2 | [baryx-geom2d](https://github.com/Latias94/baryx/tree/main/crates/baryx-geom2d) | 无状态 2D 形状、接触流形、射线与扫掠 | 1.88 | 禁止（Forbidden） |
| 2 | [baryx-geom3d](https://github.com/Latias94/baryx/tree/main/crates/baryx-geom3d) | 无状态 3D 形状、QBVH4 TriMesh、平面、体素与投射查询 | 1.88 | 禁止（Forbidden） |
| 2 | [baryx-core](https://github.com/Latias94/baryx/tree/main/crates/baryx-core) | 调度器、孤岛、32 色图着色、回滚、`BARYXWLD` 帧封装 | 1.88 | 仅限 `disjoint`（Miri） |
| 1 | [baryx-foundation](https://github.com/Latias94/baryx/tree/main/crates/baryx-foundation) | BVH4、最小堆 `IdPool`、CoW 分页、BLAKE3 摘要 | 1.88 | 禁止（Forbidden） |
| 0 | [verim](https://github.com/Latias94/baryx/tree/main/crates/verim) | 独立 `no_std` 零分配确定性 `f32`/`f64` 数学与 SIMD | **1.85** | `simd` / `fp_guard`（Miri） |

## Cargo 特性

构建精简的纯 3D `no_std` + `alloc` 版本：

```toml
[dependencies]
baryx = { version = "0.8", default-features = false, features = ["3d"] }
```

| Feature | 作用 |
| --- | --- |
| `std` *（默认）* | 运行时 AVX2 检测与 `ScopedThreadScheduler` |
| `2d`、`3d` *（默认）* | 分别位于 `baryx::d2` 与 `baryx::d3` 的独立引擎 |
| `f64-world` | 在保留现有 `f32` 世界的基础上增量添加 `World2dF64` / `World3dF64` |
| `character` | 为每个已启用的维度暴露 `baryx::character` |
| `vehicle`、`ragdoll`、`softbody` | 暴露 3D 载具 / 布娃娃 / XPBD 柔体扩展（各自隐式启用 `3d`） |
| `vhacd` | 暴露确定性离线凸分解模块（`baryx::vhacd`） |
| `articulation` | 启用 Featherstone `ArticulationTree` 与 `ArticulatedRagdoll3d` |
| `glam` | 在数学边界提供 `From`/`Into` 转换（使用 `glam/nostd-libm`） |
| `bytemuck` | 为支持的纯数据类型派生 `Pod` 与 `Zeroable` |
| `serde` | 为工作区数学与几何 crate 启用 `#![no_std]` 零分配 `Serialize`/`Deserialize` |

使用 `world.set_determinism_log_enabled(true)` 记录最近一步的六阶段检查点，传入 `false` 即可在 O(1) 时间关闭日志。仿真始终保持确定性。

面向 WebAssembly 时，编译目标选用 `wasm32-unknown-unknown`，若环境支持 SIMD128 可附加 `-C target-feature=+simd128`（未启用时 `Scalar4` 同样产出逐比特一致的结果）。

## 示例

通过 `cargo run --locked --all-features --example <name>` 运行任意示例（或仅传入下表列出的最小 feature 集）。可在 [示例画廊](https://frankorz.com/baryx/zh-cn/showcase/examples/) 与 [在线 WASM 演练场](https://frankorz.com/baryx/zh-cn/showcase/playground/) 中浏览全部卡片、实时录制与 18 个浏览器交互演示。

| 示例 | 最小特性集 | 演示内容 |
| --- | --- | --- |
| [hello_2d](https://github.com/Latias94/baryx/blob/main/examples/hello_2d.rs) | `2d` | 2D 休眠金字塔、接触事件与调试绘制统计 |
| [joints_and_terrain_2d](https://github.com/Latias94/baryx/blob/main/examples/joints_and_terrain_2d.rs) | `2d,character` | Box2D 风格 `ChainSegment2d` 山坡地形、2D 铰链桥、马达、`CharacterVirtual2d` 与 `shift_origin` |
| [wheel_car_and_wind_2d](https://github.com/Latias94/baryx/blob/main/examples/wheel_car_and_wind_2d.rs) | `2d` | `WheelJoint2d` 悬挂赛车翻越 `ChainDesc2d` 山丘、`decompose_polygon_2d`、`JointSpring2d`、`apply_wind`、`ContactEventKind::Hit` 与径向 `explode` |
| [hello_3d](https://github.com/Latias94/baryx/blob/main/examples/hello_3d.rs) | `3d` | 3D 金字塔与增量 `moved_bodies()` 变更记录 |
| [joints_3d](https://github.com/Latias94/baryx/blob/main/examples/joints_3d.rs) | `3d` | 预下垂铰链吊桥、马达驱动转子与限位滑移活塞 |
| [breakable_and_mechanical_joints](https://github.com/Latias94/baryx/blob/main/examples/breakable_and_mechanical_joints.rs) | `3d` | 原生 `Gear`、`RackAndPinion`、`Pulley`、`SwingTwist` 以及可断裂桥梁（`JointBrokenEvent`） |
| [buoyancy_and_destruction](https://github.com/Latias94/baryx/blob/main/examples/buoyancy_and_destruction.rs) | `3d` | 漂浮在 `BuoyancySurface3d` 上的 `MutableCompoundShape3d` 浮筒筏在运行中途脱落受损部件 |
| [voxel_and_vhacd](https://github.com/Latias94/baryx/blob/main/examples/voxel_and_vhacd.rs) | `3d,vhacd` | 经离线 `baryx-vhacd`（`FastSimdSat`）凸分解的凹面拱门矗立在 `VoxelGrid3d` 体素地形上并交互动态刚体 |
| [softbody_cloth_and_volume](https://github.com/Latias94/baryx/blob/main/examples/softbody_cloth_and_volume.rs) | `3d,softbody` | XPBD 布料（测地线 LRA + 风场）与四面体体积立方体同刚体地面及木箱双向耦合 |
| [anime_hair_and_skirt](https://github.com/Latias94/baryx/blob/main/examples/anime_hair_and_skirt.rs) | `3d,softbody` | 局部空间双层百褶裙、带重力预载与锥角限位的 Cosserat 发丝、锥形胶囊代理、气旋风场、LOD 与 0-bit 回滚 |
| [custom_constraints](https://github.com/Latias94/baryx/blob/main/examples/custom_constraints.rs) | `3d` | 自定义 `UserConstraint3d` 齿轮传动比、阿特伍德配重滑轮、齿轮齿条与精确回滚 |
| [scene_queries](https://github.com/Latias94/baryx/blob/main/examples/scene_queries.rs) | `3d` | 射线、`started_inside` 投影回退、凸体扫掠与传感器重叠查询 |
| [character_virtual](https://github.com/Latias94/baryx/blob/main/examples/character_virtual.rs) | `3d,character` | 爬楼梯、坡度限制、移动平台承载与网格接缝处理 |
| [vehicle_3d](https://github.com/Latias94/baryx/blob/main/examples/vehicle_3d.rs) | `3d,vehicle` | 车身离地高度、车轮载荷、阿克曼转向与减速带制动 |
| [motorcycle_and_tracked](https://github.com/Latias94/baryx/blob/main/examples/motorcycle_and_tracked.rs) | `3d,vehicle` | 压弯转弯的 `MotorcycleController3d` 与爬坡、原地转向的 `TrackedVehicleController3d` |
| [ragdoll_active](https://github.com/Latias94/baryx/blob/main/examples/ragdoll_active.rs) | `3d,ragdoll,articulation` | 被动跌落、主动姿态恢复与约化坐标铰接链 |
| [physics_control_ragdoll_ik](https://github.com/Latias94/baryx/blob/main/examples/physics_control_ragdoll_ik.rs) | `3d,ragdoll,articulation` | `ArticulatedRagdoll3d` 双空间 `PhysicsControl`（RNEA 重力补偿 + 多体 IK）、`ClosedLoopJoint3d`、局部布娃娃与 `detach_limb` |
| [rollback_netcode](https://github.com/Latias94/baryx/blob/main/examples/rollback_netcode.rs) | `3d` | 预测分歧、精确 CoW 重放与 4 字节朝向压缩打包 |
| [binary_persistence_and_reconcile](https://github.com/Latias94/baryx/blob/main/examples/binary_persistence_and_reconcile.rs) | `3d` | `BARYXWLD` v1 中途加入同步、`reconcile_body_state`、`BodyChangeFlags` 与 `RollbackRing` 精确重放 |
| [delta_netcode_and_live_inspector](https://github.com/Latias94/baryx/blob/main/examples/delta_netcode_and_live_inspector.rs) | `std,3d` | `BARYXREC` v1 + `BXLZ` + `RecordingStepProfile`、`BARYXSTR` v1 流式录制、`BARYXDLT` 量化增量（92 字节静默帧）与 `LiveInspectorServer` |
| [offline_recording_diff](https://github.com/Latias94/baryx/blob/main/examples/offline_recording_diff.rs) | `3d` | 双端 `BARYXREC` v1 录制与通过 `diff_recordings_3d` 离线定位 1-ULP 失步 |
| [large_world_f64](https://github.com/Latias94/baryx/blob/main/examples/large_world_f64.rs) | `3d,f64-world` | 后台地形区块预处理与 50 km 处的亚厘米级运动 |
| [ecs_custom_scheduler](https://github.com/Latias94/baryx/blob/main/examples/ecs_custom_scheduler.rs) | `3d` | 自定义 `TaskScheduler`、有序 `CommandBuffer` 与稀疏 ECS 写回 |
| [debug_and_diagnostics](https://github.com/Latias94/baryx/blob/main/examples/debug_and_diagnostics.rs) | `2d,3d,character` | `DebugColorMode`、AABB 裁剪与扩展调试绘制、`WorldStats`、`StepProfile2d` 以及 1-ULP `diff_world_state_3d` |
| [verim_simd_parity](https://github.com/Latias94/baryx/blob/main/crates/verim/examples/verim_simd_parity.rs) | 无（`-p verim`） | 跨后端 SIMD 逐比特一致性与四元数量化 |

## 文档与贡献

- **使用指南与在线演练场**：[frankorz.com/baryx/zh-cn](https://frankorz.com/baryx/zh-cn/) · [关联生态](https://frankorz.com/baryx/zh-cn/showcase/ecosystem/)
- **宿主引擎集成指南**：[docs/host-integration.zh-CN.md](https://github.com/Latias94/baryx/blob/main/docs/host-integration.zh-CN.md)
- **架构与 ADR**：[ARCHITECTURE.md](https://github.com/Latias94/baryx/blob/main/ARCHITECTURE.md) · [docs/adr/README.md](https://github.com/Latias94/baryx/blob/main/docs/adr/README.md)
- **版本发布记录**：[CHANGELOG.md](https://github.com/Latias94/baryx/blob/main/CHANGELOG.md)
- **工作区验证**：提交 PR 前请运行 [AGENTS.md](https://github.com/Latias94/baryx/blob/main/AGENTS.md#verified-commands) 中的全部验证门禁。若在 [GitHub Issues](https://github.com/Latias94/baryx/issues) 上反馈重放失步问题，请附上固定输入序列、启用的 feature 集合以及首个出现分歧的 tick。

## 许可证

采用 [MIT](https://github.com/Latias94/baryx/blob/main/LICENSE-MIT) 或 [Apache-2.0](https://github.com/Latias94/baryx/blob/main/LICENSE-APACHE) 双重许可，可任选其一。
