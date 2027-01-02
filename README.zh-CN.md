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

以下全部结果均使用[对比框架](https://github.com/Latias94/baryx/tree/main/bench/compare)在空闲 Intel Core i7-11700（8C/16T，AVX2，Windows 11 x64，Rust 1.100.0，MSVC Release；Jolt 5.7.0 开启 `CROSS_PLATFORM_DETERMINISTIC=ON`）上实测。全部场景采用默认求解器参数、统一 C17 夹具与独立的 `f64` 稳定性验证器（`FAIL` 表示未过稳定性门禁，耗时越低越快）。所有运行均保持默认 `SolverConfig::enable_kinematic_containment = true`，为滚筒和压碎机提供 CCD 后的有界防穿出投影；开放式移动平台可将其关闭以获取更高吞吐。

### 稳定性汇总（七引擎对比）

| 套件 | Baryx 0.8 | Box3D / Box2D | Rapier | PhysX（3D） | Jolt（3D） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 空间查询（核心，7 项） | **7 / 7** *（7/7 第 1）* | 7 / 7 | 7 / 7 | 4 / 4 | 4 / 4 |
| 空间查询（全量，9 项） | **9 / 9** *（8/9 第 1）* | 9 / 9 | 9 / 9 | 5 / 6 | 6 / 6 |
| 3D 核心仿真（22 项） | **22 / 22** | 11 / 22 | 8 / 22 | 8 / 22 | 6 / 22 |
| 2D 核心仿真（12 项） | **12 / 12** | 5 / 12 | 2 / 12 | — | — |
| **合并核心仿真（34 项）** | **34 / 34（100%）** | 16 / 34 | 10 / 34 | 8 / 22 | 6 / 22 |
| 全量 40 场景仿真（57 次运行） | **55 / 57** | 31 / 57 | 29 / 57 | 18 / 42 | 16 / 42 |

在全部 40 个场景（涵盖 1T 与 8T 的 57 次仿真运行）中，Baryx 通过 **55 / 57**——仅 1T 与 8T 的 `3D-ConvexHullPile-2k` 未过，且全部五款 3D 引擎在该场景均超过 `2 m/s` 滚动速度门禁。

### 空间查询（1T，ns/次）

| 负载 | Baryx 0.8 | PhysX | Rapier | Jolt | Box3D / Box2D |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3D-Raycast-50k` *（核心）* | **231.3** | 423.7 | 301.1 | 410.9 | 722.1 |
| `3D-RayMesh-128k` *（核心）* | **224.1** | 290.9 | 344.2 | 419.6 | 552.9 |
| `3D-CapsuleSweep-50k` *（核心）* | **577.8** | 696.3 | 1426.5 | 794.5 | 1016.0 |
| `3D-BoxOverlap-50k` *（核心）* | **170.0** | 412.2 | 428.6 | 1236.5 | 905.3 |
| `2D-Raycast-10k` *（核心）* | **207.0** | — | 404.8 | — | 532.1 |
| `2D-CapsuleSweep-10k` *（核心）* | **221.9** | — | 741.8 | — | 659.0 |
| `2D-BoxOverlap-10k` *（核心）* | **146.3** | — | 229.0 | — | 351.1 |
| `3D-RayDiagonal-50k` | **292.7** | FAIL | 360.5 | 328.1 | 917.9 |
| `3D-RayMeshDiag-128k` | 455.7 | **333.6** | 642.4 | 426.4 | 488.2 |

Baryx 在核心查询中 **7 / 7** 居首、全量查询 **8 / 9** 居首——在 `3D-RayMesh-128k`（`224.1` vs `290.9 ns`，较 v0.7 降 `-56.7%`）与 `3D-CapsuleSweep-50k`（`577.8` vs `696.3 ns`，较 v0.7 降 `-27.8%`）上超越 PhysX，`3D-BoxOverlap-50k` 降至 `170.0 ns`（较 v0.7 降 `-32.2%`）。

### 精选仿真（每步 p50，ms）

成对数值按 `1T / 8T` 排列（休眠、小场景与 CCD 行仅列 `1T`）。加粗表示表中通过验证的最快成绩。

#### 3D 仿真

| 负载 | Baryx 0.8 | PhysX | Rapier | Jolt | Box3D |
| --- | ---: | ---: | ---: | ---: | ---: |
| `3D-ManyIslands-4k` | 5.34 / **1.11** | 4.26 / 1.33 | 4.90 / 1.78 | **4.25** / 1.15 | 4.71 / 1.37 |
| `3D-OneIsland-4k` | **4.92 / 1.35** | FAIL | 18.25 / 2.83 | FAIL | 15.98 / 3.04 |
| `3D-JointGrid-10k` | **11.12 / 3.82** | FAIL | FAIL | FAIL | 15.93 / 4.08 |
| `3D-Pyramid-5k` | 14.32 / 4.15 | 9.90 / 2.44 | 14.05 / 3.96 | 14.85 / 3.56 | **5.18 / 1.95** |
| `3D-Stacks-5k` | **7.48 / 2.42** | FAIL | FAIL | FAIL | FAIL |
| `3D-Sleeping-50k` | 0.335 | 0.508 | FAIL | 0.524 | **0.104** |
| `3D-MeshDrop-4k` | 10.38 / 2.83 | 4.83 / 1.90 | 5.92 / 2.22 | FAIL | **2.45 / 0.82** |
| `3D-MixedMesh-2k` | **18.47 / 5.85** | FAIL | FAIL | FAIL | FAIL |
| `3D-IrregularTerrain-2k` | 18.48 / 4.76 | FAIL | 11.05 / 3.68 | **5.66 / 1.47** | FAIL |
| `3D-RainChurn-2k` | **3.19 / 1.15** | FAIL | FAIL | FAIL | FAIL |
| `3D-HeavyOnLight-100` | **0.622 / 0.324** | FAIL | FAIL | FAIL | FAIL |
| `3D-RagdollPile-100` | **7.99 / 3.74** | FAIL | FAIL | FAIL | FAIL |
| `3D-CCD-Wall` | 15.02 | 26.48 | FAIL | **11.41** | FAIL |

`3D-MixedMesh-2k` 作为唯一通过验证的引擎，收尾穿透降至 `6.80 mm`（v0.7 为 `12.19 mm`）；`3D-CCD-Wall` 较 v0.7 提速 `-52.0%`（`15.02` vs `31.31 ms`）；`3D-ManyIslands-4k` 8T（`1.11 ms`）在五款 3D 引擎中排名第 1。

#### 2D 仿真

| 负载 | Baryx 0.8 | Rapier | Box2D |
| --- | ---: | ---: | ---: |
| `2D-JointGrid-10k` | **2.74 / 0.96** | FAIL | 5.54 / 1.55 |
| `2D-Pyramid-500` | 0.294 / 0.267 | 0.341 / 0.318 | **0.173 / 0.077** |
| `2D-Sleeping-10k` | 0.069 | FAIL | **0.050** |
| `2D-SmallScene-100` | 0.041 | 0.055 | **0.015** |
| `2D-HeavyOnLight-100` | **0.167 / 0.192** | FAIL | FAIL |
| `2D-RainChurn-1k` | **1.69 / 1.53** | FAIL | FAIL |
| `2D-Tumbler-1k` | **4.13 / 3.79** | FAIL | FAIL |
| `2D-CCD-Wall` | **13.78** | FAIL | FAIL |

`2D-CCD-Wall` 较 v0.7 提速 `-58.4%`（`13.78` vs `33.14 ms`）且是唯一通过验证的 2D 引擎；`2D-JointGrid-10k`（`2.74 / 0.96 ms`）在 1T 下比 Box2D 快 `2.02×`，8T 下快 `1.62×`。

### 扩展、长时压测与独立数学库 `verim`

- **全量扩展（`E1–E15, V1`，16 / 16 PASS）**：全部 13 项运行时负载（`E1–E8`、`E11–E15`）维持 **0 稳态堆分配** 与 0 比特重放一致（`E1` 256 角色 `3.68 ms`、`E2` 24 载具 `5.46 ms`、`E3` 24 布娃娃 `5.61 ms`、`E4` 布料 `1.13 ms`、`E5` 1,296 四面体 FEM `3.42 ms`、`E7` 64 刚体浮力 `1.34 ms`、`E11` 二次元长发/裙 `1.82 ms`、`E13` 铰接体 IK `2.68 ms`、`E14` 36 槽回滚 `1.41 ms`）；`E10` `BARYXWLD` v1 编解码速率 `330.0 / 255.1 MiB/s`（`0` 差异），`V1` `baryx-vhacd` 零误穿孔洞通过。
- **长时浸泡压测（`b1` / `b5` / `b6`，3 / 3 PASS）**：3,600 帧 `b1` 8T 堆叠（`p50 = 4.55 ms`、`p99 = 5.85 ms`、尾部漂移 `0.16 mm`）、`b5` 50k 休眠/唤醒（`p50 = 0.39 ms`、`0` 次全量 BVH 重建）与 3,600 帧 `b6` 10k 关节网格 8T（`p50 = 5.76 ms`、`p99 = 7.52 ms`、`3.56 mm` RMS）全部通过。
- **独立数学库 `verim`（`verim-bench`，`Scalar4 == Auto` 一致）**：16,384 项批处理在 AVX2 下达 `sin_cos 1.235 ns`、`atan2 1.449 ns`、`exp 1.143 ns`、`ln 1.237 ns`、`powf 2.487 ns`、`f64 distance 0.762 ns` 与 `f64 slab_aabb 0.807 ns`（零 FMA、零 `libm`）；完整线性代数与量化表格见 [`crates/verim/README.md`](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md#performance)。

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
