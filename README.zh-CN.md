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

- **回滚期间全程保持 SIMD 开启。** 在相同的固定输入与配置下，跨 `Scalar4`、`Sse2`、`Avx2`（8 路宽）、`Neon` 与 `Wasm128` 以及 1–16 个工作线程保持逐比特一致仿真——已通过 **3,098** 项工作区测试、**118/118** 项 Miri 零 UB 检查（`verim` + `baryx-core`）、Windows x86-64 AVX2 与 Apple Silicon AArch64 NEON 之间 **26/26** 项逐比特一致的 `parity_v1` BLAKE3 摘要校验、`verim` 三平台实机硬件一致校验（`x86_64`、Apple Silicon `aarch64`、`wasm32-wasip1 +simd128` via `wasmtime`）、53 项真实工作室问题回归测试、**256 KiB** 未优化 Debug 线程栈预算门禁，以及 **18/18** 个 WebAssembly 场景验证。
- **只为你发布的 crate 付费。** `baryx-2d` 与 `baryx-3d` 按维度严格隔离（`#![no_std]` + `alloc`），13 个工作区库中有 11 个强制启用 `#![forbid(unsafe_code)]`（由 CI 中的 `ci/check_boundaries.py` 强制门禁；库代码中的 `unsafe` 仅严格收口于 `verim` 的 SIMD/`fp_guard` 以及 `baryx-core` 的 `disjoint` 图着色散射写入与常驻线程池，并通过 Miri 零 UB 审计），零内部自旋锁与隐蔽镜像（`ADR-0021`），核心结构全堆化瘦身（`World3d` 仅 920 B、`World3dSnapshot` 仅 56 B），无 C++ 工具链依赖，也无强制 ECS 绑定。
- **零分配回滚、无锁步进期并发查询、网络纠偏与二进制持久化。** 两级写时复制（CoW）快照（`capture_snapshot`、`restore_snapshot`、`recycle_snapshot`、`RollbackRing` 与通过 `reserve_rollback_capacity` 自动计算的动态 CoW 目录池预算）在三大桌面平台共享未变更页并维持 0 稳态分配；`ReadOnlyQuerySnapshot3d` 支持步进期间完全无锁的并发射线/扫掠查询；宿主持有控制器（`CharacterVirtual`、`RagdollPool3d`、`ArticulatedRagdoll3d`、`SoftBodyController3d`）通过无锁 `RollbackParticipant<P>` 接入回滚；非破坏性 `reconcile_body_state` + `BodyChangeFlags` 在不重置接触热启动的前提下平滑纠偏；`BARYXDLT` 量化帧用于低带宽增量同步；扁平规范二进制 `BARYXWLD` v1 `encode_binary_state` / `decode_binary_state`（默认自动启用安全 `BinaryLimits` 预算；`E10` Full 约 314 MiB/s 编码、约 236 MiB/s 解码）配合 `BARYXREC`/`BARYXSTR` 离线双端 1-ULP 回放与双向二进制 `BARYXLI1` 浏览器实时 WebSocket 调试器闭环解决中途加入与失步排查。
- **一流的 2D / 3D 几何体、地形与宽 SIMD 求解器。** `baryx-2d` 与 `baryx-3d` 均提供 8 路宽 SIMD 接触与刚体关节求解器、统一 RAII 拉取步进（`WorldStep2d` / `WorldStep3d`，通过 `begin_step`/`continue_step`/`continue_step_batched`/`finish_step` 推进并在提前 `drop` 时自动回滚）、无世界纯几何工具套件（`StaticScene2d`/`3d`、`PolylineBvh2d`、`TriangleBvh3d`、`try_project_point`、`shape_distance`、`split_mesh_by_plane_3d`）、`ContactEventKind::Hit` 速度阈值事件、径向爆炸 `explode`、`CoefficientCombineRule` 与自定义材质组合回调、`enable_restitution_propagation`、`enable_dynamic_ccd`、可断裂关节（`JointBrokenEvent`）、浮力与可变复合体。`baryx-2d` 新增 `Wheel`/`Filter`/`Mover`/`Pogo` 关节、统一 `JointSpring2d`、`UserConstraint2d`、`ChainDesc2d`、`decompose_polygon_2d` 与 `apply_wind`；`baryx-3d` 新增 `PathConstraint3d`、`TaperedCylinder3d`、`OffsetCenterOfMassShape3d`、`EmptyShape3d`、支持局部热更新的 `HeightField3d`/`VoxelGrid3d`、QBVH4 `TriMesh3d`、`HalfSpace3d`、`TaperedCapsule3d`、Featherstone RNEA/IK 铰接树以及支持 `Voxel` + CoACD 级 `MeshCut` 与 `BARYXVHC` 缓存的纯 Rust `baryx-vhacd`。
- **兼顾开放世界超大坐标与 SIMD 性能。** 既可使用统一的相对 `shift_origin(delta)` 对 `f32` / `f64` 世界执行原点平移，也可启用 `f64-world`（`World2dF64` / `World3dF64`）获得双精度位置、横跨刚体与铰接体的 `f64` 空间查询（`cast_ray_f64_all_targets`）、后台地形/体素区块流式加载以及内置相对原点读回。
- **玩法扩展、二次元柔体次级运动与成熟引擎可观测性。** 提供可组合的 `baryx-character`（完整接触回调、击退、攀爬边缘探测、姿态切换与游泳）、`baryx-vehicle`（轮式/摩托/履带、Pacejka/自定义轮胎曲线、三阶段钩子、ABS/TCS/ESC、空动、自回正与拖车耦合）、`baryx-ragdoll`（RNEA/IK 铰接、双空间控制、闭环约束、局部布娃娃与断肢分离）与 `baryx-softbody`（局部空间惯性缩放、Cosserat 弹性杆双马尾/头发、`LocalCollider3d` 身体代理、各向异性多层布料、`ClothProxySkinning3d`、`WindZone3d`、`TearMode::VertexSplit`、塑性形变、Neo-Hookean FEM 与 LOD）——并配套 `DebugColorMode`、`DebugShapeMode`、`StepProfile2d`/`StepProfile3d`、`BARYXREC` 1-ULP 诊断与实时 WebSocket 调试器。
- **独立的确定性数学库（`verim`）。** [verim](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md) 通过 `verim-vX.Y.Z` 独立发版：`#![no_std]`、零堆分配、零强制依赖、MSRV 1.85，支持可选零分配 `serde`、5 后端 `f32`/`f64` SIMD、虚拟 8 通道切片归约与安全域切片映射、领域无关 `_eps` 阈值重载、宽 SIMD 超越函数、4 字节四元数量化、二进 `i64` 大世界晶格量化以及三平台实机硬件一致校验（`0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`）。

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
baryx = "0.6"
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

以下数据来自 [跨引擎基准测试套件](https://github.com/Latias94/baryx/tree/main/bench/compare) 的顺序 Release 实测（`v0.6.0`，Intel Core i7-11700 8C/16T AVX2，Windows 11 x64，Rust 1.100.0，MSVC；Jolt 5.7.0 开启 `CROSS_PLATFORM_DETERMINISTIC=ON`）。全部 7 个引擎列共享同一套 C17 场景生成器、默认求解参数（未做单场景特调）与独立的 `f64` 稳定性判据（oracle）。**数值越低越快**；**`FAIL`** 表示引擎违反了共享的穿透、漂移、关节误差、穿隧或休眠门禁（并非崩溃），不参与优胜统计。

### 稳定性门禁通过率总览（`physics-compare --suite core`，默认参数）

| 套件 | 场景行 | Baryx 0.6 | Box3D / Box2D | PhysX 5.1.3 TGS | Rapier 0.36.1 | Jolt 5.7.0 (Det) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **3D 仿真**（12×1T + 10×8T） | 22 | **20 / 22（第 1）** | 8 / 22（Box3D 0.2.0） | 8 / 22 | 8 / 22 | 6 / 22 |
| **2D 仿真**（1T + 8T） | 12 | **10 / 12（第 1）** | 5 / 12（Box2D 3.3.0） | — | 2 / 12 | — |
| **空间查询**（4×3D + 3×2D） | 7 | **7 / 7** | **7 / 7** | **4 / 4**（3D） | **7 / 7** | **4 / 4**（3D） |

`3D-HeavyOnLight-100`、`3D-MixedMesh-2k`、`3D-RainChurn-2k` 与 `3D-Stacks-5k` 在默认配置下仅 Baryx 0.6 全部通过。

### 精选 `v0.6.0` 物理仿真与空间查询负载（每步 `p50 ms` / 单次查询 `ns`）

| 负载 | 线程数 | Baryx 0.6 | 同机通过引擎对照（同一套 Oracle） |
| --- | ---: | ---: | --- |
| `3D-OneIsland-4k`（4k 耦合孤岛） | 1T / 8T | **6.28 / 1.86 ms** | **1T 与 8T 双项第 1**（Box3D 16.45 / 2.75，Rapier3D 16.94 / 2.84；PhysX 与 Jolt FAIL） |
| `3D-JointGrid-10k`（19.8k 关节） | 1T / 8T | 17.68 / 4.87 ms | Box3D **17.17 / 3.81**；Rapier3D、PhysX 与 Jolt 均 FAIL |
| `3D-Pyramid-5k`（5k 盒体） | 1T / 8T | 13.18 / 3.63 ms | 快于 Rapier3D（14.64 / 4.33）；PhysX 11.83 / 3.11，Jolt 15.70 / 3.48，Box3D **5.48 / 1.76** |
| `3D-Sleeping-50k`（50k 休眠刚体） | 1T | 0.319 ms | **比 PhysX（0.508）与 Jolt（0.547）快 1.6–1.7×**；Box3D **0.107**；Rapier3D FAIL |
| `3D-ManyIslands-4k`（4k 刚体） | 1T / 8T | 6.85 / 1.54 ms | 8T 快于 Rapier3D（1.77）；PhysX 1.46，Box3D 1.08，Jolt **0.89** |
| `3D-MeshDrop-4k`（32k 三角面网格） | 1T / 8T | 24.79 / 5.06 ms | 0 逃逸（Jolt FAIL）；Rapier3D 8.45 / 2.58，PhysX 4.78 / 1.55，Box3D **2.66 / 0.73** |
| `3D-CCD-Wall`（10k 子弹） | 1T | 30.99 ms | 接近 PhysX（27.83）；Jolt **7.08**；Rapier3D 与 Box3D 均 FAIL |
| `2D-JointGrid-10k`（19.8k 关节） | 1T / 8T | **4.75** / 2.88 ms | **1T 比 Box2D（10.80）快 2.27×**；Box2D 8T **1.58**；Rapier2D FAIL |
| `2D-CCD-Wall`（10k 子弹） | 1T | **26.68 ms** | **比 `v0.5.1` 快 3.0×**，唯一通过的 2D 引擎（Box2D 与 Rapier2D 均 FAIL） |
| `2D-Sleeping-10k`（10k 休眠刚体） | 1T | 0.131 ms | Box2D **0.050**；Rapier2D FAIL |
| `3D-CapsuleSweep-50k`（10k 扫掠） | 1T | **526 ns** | **全场第 1**（空载对比 PhysX 794、Jolt 827、Box3D 1,081、Rapier3D 1,563 ns；带载 `552 ns` 对比 PhysX 723 / Rapier 1,614） |
| `2D-Raycast-10k` / `BoxOverlap-10k` | 1T | 391 / 304 ns* | 延迟批量 SAH 建树（`2D-RainChurn-1k` `mut = 79.1 us`；`*` 采自 ~22% 后台 CPU 负载） |

### 全量扩展、持久化与长时压测（`baryx-bench`，**16/16 PASS**）

全部 16 项全规模门禁（`--suite extensions --scale full`）均通过，全部运行时扩展负载（`E1–E8`、`E11–E15`）维持 **0 稳态堆分配** 与跨 ISA / 1–16 线程 0 比特偏差：

- **玩法与柔体运行时（`p50 ms`，0 稳态分配）**：`E1` 256 个 `CharacterVirtual3d` **2.85 ms**、`E2` 24 辆混合载具 **5.04 ms**、`E3` 24 具布娃娃 **6.83 ms**、`E4` 900 质点布料 **1.13 ms**、`E5` 1,296 四面体 Neo-Hookean FEM **3.37 ms**（0 翻转）、`E6` 4 片布料+动球 **0.865 ms**、`E7` 64 刚体浮力 **1.29 ms**（空载，比 `v0.5.1` 快 **3.19×**）、`E11` 二次元长发+双层裙 **2.01 ms**（空载，0 穿模）、`E13` 16 具主动 `PhysicsControl` 铰接布娃娃 **2.88 ms**、`E14` 36 槽深度回滚环 **1.29 ms**（0 分歧）。
- **持久化、VHACD 与长时浸泡压测**：`E10` `BARYXWLD` v1 编码 **314.3 MiB/s** / 解码 **235.9 MiB/s**（`186.5 KiB`，0 重编码差异 / 0 回放偏差）；`V1` `baryx-vhacd` `MeshCut` 较 `v0.5.1` 减少 55% 分配量；`B1`/`B5`/`B6` 3,600 帧长时压测 **3/3 PASS**，其中 `B5` 50k 休眠/唤醒活跃树与休眠树全量 BVH 重建均降至 **0 次**（`v0.5.1` 为 140 次），`B6` 10k 关节网格 8T 空载 `p99 = 9.24 ms`（`3.56 mm` RMS）。

### 独立数学库 `verim`（`verim-bench`，ns/op，3 次中位数，16,384 项/批）

`verim` 强制保障跨指令集逐比特一致（`Scalar4 == Sse2 == Avx2 == Neon == Wasm128`，零 FMA、零 `libm`；已于 Windows x86-64、Apple Silicon `aarch64` 及 `wasm32-wasip1 +simd128` via `wasmtime` 三平台实机验证：`0x3c70ddd09aecfda7` / `0xaa2e6373e1605cbe`）。下方 3 次空闲运行中位数与 [`crates/verim/README.md`](https://github.com/Latias94/baryx/blob/main/crates/verim/README.md#performance) 完全同步（Intel Core i7-11700 Windows x86-64，Rust 1.100.0，Release + thin LTO，Tier A + Tier B 优化内核）：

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
baryx = { version = "0.6", default-features = false, features = ["3d"] }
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

在运行时将 `SolverConfig::enable_determinism_log` 设为 `true` 即可记录最近一步的检查点。确定性始终默认开启。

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
| [delta_netcode_and_live_inspector](https://github.com/Latias94/baryx/blob/main/examples/delta_netcode_and_live_inspector.rs) | `3d` | `BARYXREC` v1 + `BXLZ` + `RecordingStepProfile`、`BARYXSTR` v1 流式录制、`BARYXDLT` 量化增量（92 字节静默帧）与 `LiveInspectorServer` |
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
