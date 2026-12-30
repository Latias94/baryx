# 宿主引擎集成最佳实践

将 Baryx（`baryx-2d`、`baryx-3d` 及玩法扩展模块）集成至自研游戏引擎、ECS 调度器、动画/IK 管线或回滚网络同步（rollback netcode）主循环的实用工程规范。除非另有说明，下文示例以 3D 类型展示；`baryx-2d` 遵循完全对称的固定步长、查询、拉取步进、命令缓冲与回滚契约（`World2d`、`World2dF64`、`QueryView2d`、`CommandBuffer2d`、`WorldStep2d`）。

## 标准固定步长帧序与步进模型

将所有物理写操作集中在单一确定性固定步长阶段（`dt = 1.0 / 60.0`）内执行，对可变帧增量做上限裁剪，并限制追帧子步（catch-up sub-ticks）次数。所有世界、控制器与对象池类型均实现 `Send + Sync + 'static`，可直接作为 ECS 资源存放。

```text
1. 固定步长累加器（dt = 1/60，限制追帧步数）
2. 暂存运动学平台目标位姿、批量增删刚体波次并提交到期的静态地形区块
3. 若上一步之后发生过拓扑或目标变更，统一调用一次 sync_queries()
4. 只读并发查询阶段（&QueryView2d / &QueryView3d）：
   - AI / 玩法射线检测与形状扫掠
   - 动画足部 IK（foot-IK）探针
   - CharacterVirtual::extended_update(..., &query_view, &mut commands)
   （在修改世界之前释放 QueryView 借用）
5. apply_batch_ordered(&mut command_buffers)
6. 推进仿真：
   - 可选（3D）：调用 capture_query_snapshot_into(&mut read_snap) 支持步进期无锁并发查询
   - 共享世界扩展：按固定顺序调用各扩展的 prepare_step(...)
   - step_with_scheduler / step_with_filter / step_with_hooks，或 RAII 拉取步进 begin_step(...)
   - 共享世界扩展：按相同固定顺序调用各扩展的 finish_step(...)
7. 稀疏宿主写回：
   - 读取 moved_bodies()（在 prev_pose -> pose 间插值；若 record.teleported 为真则立即重置）
   - 消费确定性有序的 world.events()（包含 events.quarantined）
   - 按 render_origin 相对坐标读回布娃娃姿态，随后执行次级动画（头发/布料）
```

- **延迟批量 BVH 发布与查询纪元规范（`2d` & `3d`）**：`World2d` 与 `World3d` 均将静/动态 BVH 发布和规范形状排序推迟到 `sync_queries()` 或 `step()` 执行。批量加载场景、地形区块或刚体波次时，应先集中写入再统一调用一次 `world.sync_queries()?`，让静态 BVH 一次性构建最优 SAH 树（流式增量插入静态地形时也会通过几何倍增 SAH 重建自动自愈，同步后的 `diff_world_state_*` 与 `state_digest` 保持稳态零分配）。即便尚未同步，直接调用 `&self` 查询也会通过 pending 回退路径看到最新修改，但先调 `sync_queries()?` 才能跑满 BVH 吞吐。可在多个并行只读系统间自由共享返回的 `QueryView2d<'_, P>` / `QueryView3d<'_, P>`，并在调用任何修改世界的方法前释放。在 3D 中，若 AI 或渲染线程需要在 `step()` 推进物理的**同一时间**并发查询，请在步进前调用 `capture_query_snapshot()` 或稳态零分配的 `capture_query_snapshot_into(&mut snap)` 捕获独立的 `ReadOnlyQuerySnapshot3d<P>`。
- **统一 RAII 拉取步进与对称求解器缝**：若需将物理计算编排进纤程或任务窃取（work-stealing）调度图而不阻塞线程，2D（`WorldStep2d` / `WorldStep2dF64`）与 3D（`WorldStep3d` / `WorldStep3dF64`）共享完全一致的 RAII 步进契约：`begin_step`、`begin_step_with_hooks`、`begin_step_with_options`、`continue_step`、`continue_step_batched` 与 `finish_step`，提前 `drop` 即逐比特回滚。自定义用户约束（`register_user_constraint` / `user_constraint` / `user_constraint_mut` / `remove_user_constraint` / `user_constraint_count`）与可断裂关节限位（`set_joint_break_limits` / `joint_break_limits`）在 2D/3D 之间命名完全一致；在 3D 自定义约束或扩展中可调用 `world.body_mobility_world(id)` 以 O(1) 获取含轴锁的 `(com, inv_mass_vec3, world_inv_inertia)`。
- **原子批处理生命周期与持久隔离标记**：批量生成或销毁刚体波次时优先使用 `world.create_bodies_batch(&items)` 与 `world.destroy_bodies_batch(&ids)`，按调用顺序原子发布；每步之后检查 `world.events().quarantined`（`QuarantineEvent`），及时记录或回收出现数值异常的刚体与铰接树，避免异常对象静默停摆。2D 与 3D 都会在回滚快照及 `BARYXWLD` 编解码往返中保留 `QUARANTINED` 标记，直到宿主显式移除或重建该刚体。
- **稀疏写回、插值与瞬移处理**：遍历 `world.moved_bodies()` 而非世界中的全部刚体——休眠刚体与静态刚体不会产生任何移动记录。将完整的宿主实体句柄存入 `BodyDesc::user_data`，写回前校验实体存活。使用累加器余数 `alpha` 在 `record.prev_pose` 与 `record.pose` 之间平滑插值，遇到 `record.teleported == true` 或刚完成回滚恢复时立即贴合目标位姿，避免拖影。
- **运动学边界防挤压（`SolverConfig::enable_kinematic_containment`）** 默认开启（`true`）。移动的运动学边界将动态刚体堆挤压超过 `linear_slop` 时，引擎会在 CCD 后执行有界的 NGS 位置投影，优先处理墙面，再沿受影响的接触传播。没有超限挤压时立即退出。压碎机、狭窄电梯和密集旋转容器需要防止刚体逃逸，建议保留默认值。开放场地有大量移动平台且更看重吞吐量时，可设为 `false`，只运行 TGS Soft 与高速物体 CCD。此时可加厚墙体、提高 `substeps` 或改用马达驱动的动态刚体承压。

## 大世界、流式地形与相对渲染原点桥接

根据地图半径预先选定一种坐标系策略：

| 策略 | 权威世界类型 | 适用场景 | 宿主边界规则 |
| --- | --- | --- | --- |
| **双精度世界 + 渲染原点** | `World3dF64` / `World2dF64`（`f64-world`） | 无缝开放世界（> 约 2 km）、流式地形区块 | 将 `render_origin: DVec3`（或 `DVec2`）对齐到 2 的整数次幂米级网格（如 256 m）；先在 `f64` 中做减法，再收窄为 `f32`。 |
| **浮动原点重定位（Rebase）** | `World3d` / `World2d`（`f32`） | 偏好 `f32` 存储的单区世界 | 在共享固定 tick 调用 `world.shift_origin(delta)?`，并在同一 tick 事务中同步平移角色、载具、布娃娃、软体、渲染器与导航目标。 |

将 `World3dF64` 桥接到 `f32` 渲染器或接入流式开放世界几何时：

- **将 `render_origin` 对齐至 2 的幂**（如 `256.0` 或 `512.0` m），因为 2 的幂在 IEEE-754 浮点数中可精确表示，重定位原点不会引入亚毫米级舍入漂移。
- **跨边界查询全程保持 `f64`**：调用 `cast_ray_f64` 或 `cast_shape` 前在 `f64` 中加上 `render_origin`；拿到命中结果后先在 `f64` 中从 `hit.point` / `hit.witness_target` 减去 `render_origin`，再收窄到 `f32`。
- **优先使用内置相对原点读取接口**：调用 `RagdollInstance3d::read_world_poses_relative_to`、`RagdollInstance3d::read_local_bone_poses_relative_to`（以及 `ArticulatedRagdoll3d` 对应接口）与 `world.debug_draw_relative_to(render_origin, flags, &mut sink)`，不要将原始 `DVec3` 直接强转为 `Vec3`。
- **脏美术网格离线烘焙与带 Halo 流式分块**：外部或美术导出的三角网格先离线经 `baryx_vhacd::sanitize_mesh` 清理，并离线烘焙为 `CookedMeshBlob`（`BARYXMSH` v1）/ `CookedCompoundBlob`（`BARYXVHC` v1），避免在仿真线程执行烘焙。开放世界的静态网格分块应在后台线程预备跨区块边界邻接信息，再原子调用 `apply_prepared_halo_patches` / `commit_static_chunks_with_halos`，消除区块接缝处的幽灵边绊脚。
- **`VoxelGrid3d` 地形接缝与薄子形状的厚度限制**
  - 通过 `VoxelGrid3d::try_new_with_boundary_halo`、`World3dCore::modify_voxel_cells_with_halo` 或 `set_voxel_boundary_halo` 传入只读的单格邻域 `VoxelBoundaryHalo3d`。它包含 6 个面的位图，还可带上来自对角相邻区块的 12 条棱带。每个区块都能独立剔除接缝内面，精确计算共面（`-1`）或内凹二面角，无需修改邻块。
  - 全空气区块（`is_empty()`）和被六面邻域完全封住的地下区块（`!has_exposed_surface()`）都是合法的空表面，满足 `local_aabb() == Aabb3::EMPTY`。BVH、查询和窄相都能以 O(1) 跳过它们。挖掉最后一个实心格、回填或回滚均保留原 `ShapeId`。若 `materials` 缺省或所有材质编号均为零，`BARYXWLD` 会省略逐格 `u16` 材质数组，也不扣除对应的 `Vertices` 预算。一个 `16^3` 区块由约 `8.7 KiB` 缩至约 `550 B`。
  - `Box3d` 和 `Compound` 子形状须满足 `MIN_SHAPE_THICKNESS_3D = 0.005 m`（5 mm），以保证 8 位 Zero-EPA SAT 的数值稳定性。遇到厚度不足 5 mm 的台阶或薄板，请在宿主侧合并盒体或烘焙成带斜面的凸楔体。
- **四种世界共用泛型适配层**。`World2dCore<Pos: WorldPos2>`（`World2d` / `World2dF64`）与 `World3dCore<P: WorldPos3>`（`World3d` / `World3dF64`）提供对称的步进、查询、`SyncTransactionScratch`、`DeltaEncoder` / `DeltaDecoder` 和 `WorldRecorder` / `WorldReplayer` 接口。`cast_ray`、`project_point`、`query_aabb` 和 `overlap_point` 均返回 `Result`。宿主或回滚库可用一个泛型 trait 驱动四种世界，复用两种精度的适配代码。

## 空间查询与碰撞过滤语义

以下 5 类容易被忽略的查询与过滤边界行为若未妥善处理，往往会在宿主适配层埋下隐患：

| 查询 / 过滤情形 | Baryx 契约 | 推荐宿主处理方式 |
| --- | --- | --- |
| **射线起点位于实体内部** | `cast_ray` / `cast_ray_f64` 返回 `started_inside == true`、`t == 0.0`、`point == origin`，以及回退法线 `-dir`。 | 对于在台阶边缘可能轻微嵌入地面的足部 IK 或坡度探针，检查 `hit.started_inside` 并调用 `view.project_point(origin, radius, filter)?` 以恢复真实的外向表面点与法线。 |
| **形状扫掠比例与状态** | `cast_shape` 接收位移 `d = unit_dir * max_dist`，返回 `[0, 1]` 区间内的 `precise_fraction` 与 5 种 `ShapeCastStatus` 枚举之一。 | 先防卫 `max_dist == 0.0`。将 `Hit`、`InitialOverlap` 与 `ZeroMotion` 视为阻挡命中；将 `Separating` 视为未命中；对 `IterationCap` 采取保守处理。坡度对齐优先使用 `hit.surface_normal` 而非 `hit.contact_normal` 以免台阶棱角把脚向外踢偏，并在薄双面几何上检查 `hit.back_face`。 |
| **排除多刚体自身骨架** | `QueryFilter3d<'a>` 支持 1 个 `exclude_body` 外加任意长度的借用切片 `excluded_bodies: &'a [BodyId]`（通过不会失败的 `.exclude_bodies(&ids)`）。 | 可直接将角色或布娃娃自身的 `body_ids()` 切片传给 `.exclude_bodies(&ids)`。对密集骨架仍建议将受击盒隔离到专用的 `CollisionFilter` 层级位以便 BVH 剪枝，并在密集场景（> 16 个有效命中）中通过 `cast_shape_with_scratch` 复用 `ShapeCastScratch3d` 实现稳态零分配。 |
| **刚体 vs `ArticulationTree`** | `cast_ray` 与 `cast_shape` 仅查询刚体；约化坐标铰接体位于独立的查询通道。 | 默认查询会自动忽略 `ArticulatedRagdoll3d` 连杆。当射线或扫掠需要同时命中铰接桥、起重机或铰接布娃娃连杆时，使用 `cast_ray_articulation` / `cast_shape_articulation` 或统一接口 `cast_ray_all_targets` / `cast_shape_all_targets`（`QueryTarget3d`）。 |
| **`GroupFilterTable` 与多过滤器组合** | `GroupFilterTable` 从 **`ShapeDesc::user_data`**（而非 `BodyDesc::user_data`）解码 **`GroupFilterTag::encode(group_id, sub_group_id)`**（`group_id == 0` 跳过组过滤）。多个 `PureParallelContactFilter` 通过 `FilterAnd(a, b)` 或 `AllFilters(&[...])` 组合。 | 把宿主实体 ID 留在 `BodyDesc::user_data`，将 `(group_id, sub_group_id)` 编码写入 `ShapeDesc::user_data`；在 `step_with_filter` / `begin_step_with_options` 中用 `FilterAnd` / `AllFilters` 将 `GroupFilterTable` 与 `RagdollPool3d::collision_filter()` 或玩法过滤规则自由组合。 |

下面这份自包含适配器示例组合了 `256 m` 二次幂对齐的 `render_origin`、`started_inside` 投影回退、`ShapeCastStatus` 分流处理以及可复用的扫掠暂存缓冲区：

```rust
use baryx::d3::*;
use baryx::geom3d::ShapeCastStatus;

struct RenderOriginBridge {
    origin: DVec3,
    scratch: ShapeCastScratch3d,
}

impl RenderOriginBridge {
    fn rebase_if_needed(&mut self, focus_world: DVec3, snap_meters: f64) -> Option<Vec3> {
        let next = DVec3::new(
            (focus_world.x / snap_meters).floor() * snap_meters,
            (focus_world.y / snap_meters).floor() * snap_meters,
            (focus_world.z / snap_meters).floor() * snap_meters,
        );
        let delta = next - self.origin;
        if delta == DVec3::ZERO {
            return None;
        }
        self.origin = next;
        Some(Vec3::new(delta.x as f32, delta.y as f32, delta.z as f32))
    }

    fn probe_ground(
        &self,
        view: &QueryView3d<'_, DVec3>,
        local_origin: Vec3,
        max_dist: f32,
        exclude: &[BodyId],
    ) -> Result<Option<(Vec3, Vec3)>, PhysicsError> {
        let filter = QueryFilter3d::ALL.exclude_bodies(exclude);
        let world_origin = self.origin + local_origin.to_dvec3();
        let Some(hit) = view.cast_ray_f64(world_origin, -Vec3::Y, max_dist as f64, filter)? else {
            return Ok(None);
        };
        if hit.started_inside {
            if let Some(proj) = view.project_point(world_origin, 0.5, filter)? {
                let d = proj.point - self.origin;
                return Ok(Some((Vec3::new(d.x as f32, d.y as f32, d.z as f32), proj.normal)));
            }
        }
        let d = hit.point - self.origin;
        Ok(Some((Vec3::new(d.x as f32, d.y as f32, d.z as f32), hit.normal)))
    }

    fn sweep_foot(
        &mut self,
        view: &QueryView3d<'_, DVec3>,
        radius: f32,
        local_origin: Vec3,
        delta: Vec3,
        exclude: &[BodyId],
    ) -> Result<Option<(f32, Vec3)>, PhysicsError> {
        let shape = Shape3d::Sphere(Sphere3d::try_new(radius)?);
        let world_origin = self.origin + local_origin.to_dvec3();
        let filter = QueryFilter3d::ALL.exclude_bodies(exclude);
        let hit = view.cast_shape_with_scratch(
            &shape,
            BodyPose3d::new(world_origin, Quat::IDENTITY),
            delta,
            filter,
            &mut self.scratch,
            |_| true,
        )?;
        Ok(hit.and_then(|h| match h.status {
            ShapeCastStatus::Hit | ShapeCastStatus::InitialOverlap | ShapeCastStatus::ZeroMotion => {
                Some(((h.precise_fraction * delta.length() as f64) as f32, h.surface_normal))
            }
            ShapeCastStatus::Separating | ShapeCastStatus::IterationCap => None,
        }))
    }
}

fn main() -> Result<(), PhysicsError> {
    let mut world = World3dF64::new();
    let ground = world.create_body(BodyDesc3d::static_at(DVec3::new(50_000.0, -0.5, 0.0)))?;
    world.attach_shape(
        ground,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(20.0, 0.5, 20.0))?)),
    )?;
    let mut bridge = RenderOriginBridge {
        origin: DVec3::ZERO,
        scratch: ShapeCastScratch3d::default(),
    };
    let shift = bridge.rebase_if_needed(DVec3::new(50_000.0, 0.0, 0.0), 256.0);
    assert!(shift.is_some());

    let view = world.sync_queries()?;
    let local_probe = Vec3::new((50_000.0 - bridge.origin.x) as f32, 1.0, 0.0);
    let (p, n) = bridge.probe_ground(&view, local_probe, 2.0, &[])?.expect("ground hit");
    assert!(p.y.abs() < 1e-3 && n.y > 0.99);
    let (dist, surf_n) = bridge
        .sweep_foot(&view, 0.15, local_probe, -Vec3::Y * 2.0, &[])?
        .expect("sweep hit");
    assert!((dist - 0.85).abs() < 1e-2 && surf_n.y > 0.99);
    Ok(())
}
```

## 玩法扩展所有权、组合步进与动画交接

Baryx 内部不保留任何自旋锁或隐蔽扩展镜像（`ADR-0021`）。在同一物理世界上组合运行多个玩法扩展时，请按固定确定性顺序遵循以下所有权与生命周期契约：

| 扩展模块 | 所有权与回滚模型 | 共享世界帧序 | 二进制持久化（`BARYXWLD` v1） | 原点平移 |
| --- | --- | --- | --- | --- |
| `CharacterVirtual2d` / `3d` | 宿主持有 `RollbackParticipant` | `extended_update(&view, &mut cmd)` -> `apply_batch_ordered` -> `world.step` | 宿主随世界帧封装参与者字节流 | `character.shift_origin(delta)` |
| `VehicleController3d` / 摩托 / 履带 | 世界持有 `UserConstraint3d`（`VEH3`） | `prepare_step` -> `world.step` -> `finish_step` | 注册 `VehicleCodec3d`，按序号取回句柄并调用 `rebind` | `vehicle.shift_origin(&mut world, delta)` |
| `RagdollPool3d` / `ArticulatedRagdoll3d` | 宿主持有 `RollbackParticipant`（刚体/树在世界内） | `prepare_step` -> `world.step` -> `finish_step` | 先恢复世界，再调用 `restore_with_world` / `restore_state` | `ragdoll.shift_origin(delta)` |
| `SoftBodyController3d` | 宿主持有 `RollbackParticipant` | `prepare_step` -> `world.step` | 宿主随世界帧封装参与者字节流 | `softbody.shift_origin(delta)` |

保持玩法物理与视觉动画的职责边界清晰解耦：

- **不要将 `CharacterVirtual3d::ground_position()` 直接用作足部 IK 目标。** 在楼梯与陡峭台阶边缘处，胶囊体底部悬于踏板之上。应改用 `character.ground_state()`（`GroundState::OnGround` 对比 `InAir` / `NotSupported`）控制锁脚开关，并通过上方的查询桥接投射专用的足部射线或球体扫掠。
- **将 `character.relative_velocity()` 输入移动状态机与动作匹配（motion matching）。** `relative_velocity()` 已自动扣除脚下支撑平台的携带速度，因此站在移动电梯或甲板上的角色会自然保持待机，而不会原地播放奔跑循环。
- **使用 `BodyId::raw()` 作为承载物键值。** `BodyId::raw()` 以规范布局将 `(index, generation)` 打包为 `u64`，可与 `world.body_type(id)`（`Static` 对比 `Kinematic` / `Dynamic`）自然配合。若承载系统还需搭乘 `ArticulationLinkId`，请通过一张轻量的宿主承载映射表统一映射 `QueryTarget3d` 的两种变体，不要复用或魔改 `BodyId` 原始比特位。
- **将视觉骨架映射到更精简的布娃娃骨骼子集。** 在渲染骨架（60–150 根骨骼）与布娃娃（12–20 根骨骼）之间维护一张双向索引映射表。将 `read_local_bone_poses_relative_to` 写回动画姿态时，仅应用子骨骼旋转并保留绑定态（rest）骨长，避免细微的关节柔度把蒙皮网格拉长变形。
- **闭环布娃娃状态切换**：
  1. *动画 → 布娃娃*：将连续两帧动画世界姿态采样 `(previous, current, dt)` 传入 `RagdollPool3d::spawn` 或 `activate`，使四肢准确继承线速度与角速度。
  2. *主动布娃娃（Active Ragdoll）*：通过 `set_active_target` 写入 IK 后的局部目标姿态，步进对象池，按相对 `render_origin` 读回姿态，并将布娃娃骨骼胶囊作为外部碰撞体交给次级弹簧/头发/布料解算器。
  3. *布娃娃 → 动画*：捕获最终物理姿态作为宿主惯性化（inertialization）/混合的起始姿态，随后调用 `pool.park(&mut world, slot)` 回收槽位，实现零堆内存抖动。
- **瞬移时重置次级运动参考系**：当头发或百褶裙运行在角色局部参考系（`LocalSpaceConfig3d` + `set_reference_frame`）中时，凡遇过场切镜、重生传送或闪现瞬移，务必调用 `controller.on_teleport(new_pose)?` 剥离残留的冲刺与旋转携带速度，防止粒子拉丝爆飞。

## 数学库互操作、Cargo 特性、栈预算与线程规范

- **干净的 `glam` 与 `serde` Feature 统一**：`baryx` 的可选 `glam` feature 仅以 `default-features = false, features = ["nostd-libm", "f64"]` 拉入 `glam`，因此启用 `baryx/glam` 不会把 `libm` 传染给渲染器侧对 `glam` 的使用。宿主既可启用 `baryx/glam` 获得 `From`/`Into` 转换，也可在边界直接拷贝字段。启用 `baryx/serde` 会向全工作区透传 `verim` 数学类型的 `#![no_std]` 零分配 `Serialize`/`Deserialize` 支持。
- **MSRV 与 `no_std`**：`verim` 支持 Rust `1.85+`，零强制依赖且无堆分配器需求（非常适合用于共享网络同步或动画数学 crate）。完整的 `baryx` 工作区在 `#![no_std]` + `alloc` 下支持 Rust `1.88+`。
- **Debug 栈安全（Windows 默认 1 MiB 主线程）**：CoW 分页（`PagedCowVec`）、`ConstraintGraph`、`MeshContactScratch3d`、`World3dCore`、`World2dCore`、快照、检查点以及四大扩展草稿均已堆化，内联体积极小（`World3d <= 1 KiB`、`World3dSnapshot <= 64 B`）。CI 已纳入 **256 KiB** 未优化 Debug 线程门禁（`tests/contracts/debug_stack_budget.rs`），全量 2D/3D/f64 初始化、CoW 预留、网格步进、二进制往返与全部扩展均可直接在主线程运行，无需额外开 8 MiB 初始化线程规避。
- **将 `DeterministicFpGuard` 作用域收窄到最小**：Baryx 在内部通过 RAII 守卫管理浮点控制标志。不要在无关的渲染、音频或第三方数学代码期间一直持有 `DeterministicFpGuard`。
- **自定义 `TaskScheduler` 不变量**：确保每个逻辑工作索引 `0..n` 恰好执行一次，在返回前 join 全部工作线程，避免可能导致线程池饥饿的嵌套阻塞派发，并按确定性键 `(tick, phase, producer)` 对每份 `CommandBuffer` 排序——绝不能依赖工作线程的完成顺序。
- **内存安全与 Unsafe 隔离**：工作区 13 个库中的 11 个——包括 `baryx`、`baryx-foundation`、两个几何 crate、两个物理引擎、`baryx-vhacd` 以及全部 4 个玩法扩展——均强制开启 `#![forbid(unsafe_code)]`，并由 CI 中的 `ci/check_boundaries.py` 持续校验。库代码中的 `unsafe` 仅严格收口于 `verim`（`simd/` 与 `fp_guard/`）以及 `baryx-core`（在 `DisjointVerifier` 唯一性证明之后的 `disjoint` 图着色 `&[UnsafeCell<T>]` 原始指针散射写入与 `ResidentThreadPool`），并持续在 Miri 下接受审计（`cargo +nightly miri test --locked --lib -p verim -p baryx-core`）。

## 回滚、网络纠偏与二进制持久化清单

在场景加载阶段预先分配 `World3dSnapshot` / `World2dSnapshot` 槽位（或 `RollbackRing`）、`RagdollPool3d` 容量、`CharacterVirtual` 状态缓冲区以及 `ShapeCastScratch3d`，从而确保稳态步进、快照捕获、状态恢复与空间查询全程零堆分配。

- **预先保留深度回滚池并校验导入后的候选对预算**：在场景加载期调用 `world.reserve_rollback_capacity(bodies, shapes, pairs, pages)?` 预先保留热缓冲区、宽相候选对与动态 CoW 目录池，使 16–64+ 帧的深度格斗/RTS 回滚环维持稳态零分配。`BARYXWLD` 检查点仅恢复持久接触。导入后，在下一步之前调用 `world.validate_rollback_capacity(bodies, shapes, pairs, pages)?`，或单独调用 `count_awake_candidate_pairs_up_to(limit)?`，按引擎实际的宽相与 `HalfSpace` 配对规则验证候选对预算。在联机帧同步/回滚会话中，各端应协商一致的初始预留容量与实体创建顺序，保证第 0 帧起 `DigestMode::ExactInternal` 逐比特一致。
- **组合宿主摘要并在恢复前全量校验**：通过 `RollbackParticipant` 在同一帧捕获世界快照和宿主持有的角色、布娃娃及软体状态。角色内存回滚使用零分配的强类型 `CharacterSnapshot2d` / `CharacterSnapshot3d`（`capture_snapshot` / `restore_snapshot`），网络检查点使用 `encode_binary_state` / `decode_binary_state`。做联机失步校验时，将 `world.state_digest(DigestMode::ExactInternal)` 与全部参与者的 `state_digest()` 以及宿主侧实体绑定元数据按固定顺序折叠成复合摘要，避免漏检适配层状态。恢复前先校验所有参与者载荷；绑定世界句柄的参与者（如 `RagdollPool3d::restore_with_world`）须在世界恢复之后再恢复。
- **及时回收被淘汰的 CoW 快照并复用事务缓冲区**：向 `RollbackRing::capture_slot_for_step_with` 与 `truncate_after_with` 传入 `|old| world.recycle_snapshot(old)`，立即归还独占 CoW 页与休眠内存块（sleeping slabs）。导入检查点、平移原点或批量销毁等多步原子操作可调用 `world.try_sync_transaction_with_scratch(&mut scratch, ...)`，通过 `SyncTransactionScratch2d` / `SyncTransactionScratch3d` 复用快照，稳态零分配。`TransactionError::Operation(E)` 表示操作失败且已回滚，`TransactionError::RescueFailed { cause, rescue }` 表示恢复也失败，须停止使用已受损的状态。业务错误类型无需满足 `E: From<PhysicsError>`。
- **保留热启动，按策略拒绝过大的纠偏**。调用 `world.reconcile_body_state_with_sleep(id, pose, lin_vel, ang_vel, policy, auth_sleeping)` 同步权威状态及可选的休眠决定。小幅纠偏可保留接触热启动（`ReconcileOutcome::SoftReconciled`），大幅纠偏默认触发瞬移（`Teleported`）。载具使用 `VehicleController3d::reconcile_state_with_sleep(..., wheel_tolerance)`，通过 `WheelReconcileTolerance` 设置车轮容差。若宿主要在超限时整体回滚重演，设置 `policy.on_exceed_threshold = OverThresholdAction::RejectWithoutMutation`。此时超限返回 `Ok(ReconcileOutcome::ExceededThreshold)`，世界、角色和载具均保持原状，无需预先复刻浮点判断或备份整个世界。用 `snapshot.body_change_flags(&world, id)`（`BodyChangeFlags`）比对保留的检查点。
- **按需启用六阶段日志定位失步**。正常运行时关闭 `enable_determinism_log`，保留静态场景快速路径。二分定位失步时，用 `world.set_determinism_log_enabled(true)` 开启日志，重放可疑帧后传入 `false` 关闭，切换耗时为 O(1)。2D 与 3D 的 `BARYXWLD` 帧均省略临时的 `DeterminismLog` 条目，并在解码时清空日志。
- **低带宽 `BARYXDLT` v1 增量同步与安全的 `BARYXWLD` v1 中途加入**：高频状态复制使用 `DeltaEncoder2d`/`3d` 与 `DeltaDecoder2d`/`3d`（`BARYXDLT` v1，休眠场景自动收敛为精确 92 字节帧头）；中途加入全量同步使用 `encode_binary_state` / `decode_binary_state`（`BARYXWLD` v1）。所有不可信解码入口（`decode_binary_state`、`CookedMeshBlob::load_bytes`/`from_bytes`、`CookedCompoundBlob::decode_bytes`/`from_bytes`、`WorldReplayer::from_bytes`）均默认强制安全上限 `BinaryLimits::default()`（`32 MiB`、`65,536` 刚体/关节、`131,072` 形状、`1,048,576` 顶点/三角形、`64` 节区，配合累计 `BinaryBudget` 及 `RecordingLimits::max_command_bytes`），超限即返回 `PhysicsError::BinaryLimitExceeded`；仅对受信任的大型归档使用 `*_with_limits` 或 `*_unchecked`。
- **回滚后缓存清理与确定性输入**：在 `restore_snapshot` 之后丢弃陈旧的 `moved_bodies()` 增量，重置视觉插值基准（`prev_pose = pose`），绝不复用已废弃推测时间线上的 `BodyId`；玩法输入生成全程使用 `verim::math` 并避免依赖 `HashMap` 遍历顺序。

```rust
use baryx::character::{
    CharacterSettings3d, CharacterSnapshot3d, CharacterVirtual3d, UpdateSettings,
};
use baryx::core::{OverThresholdAction, ReconcileOutcome, ReconcilePolicy, TransactionError};
use baryx::d3::*;

fn main() -> Result<(), PhysicsError> {
    let mut world = World3d::new();
    let floor = world.create_body(BodyDesc3d::static_at(Vec3::new(0.0, -0.5, 0.0)))?;
    world.attach_shape(
        floor,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::new(10.0, 0.5, 10.0))?)),
    )?;
    let crate_id = world.create_body(BodyDesc3d::dynamic_at(Vec3::new(2.0, 0.5, 0.0)))?;
    world.attach_shape(
        crate_id,
        ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.5))?)),
    )?;
    world.validate_rollback_capacity(64, 64, 128, 64)?;
    world.reserve_rollback_capacity(64, 64, 128, 64)?;

    // Host owns CharacterVirtual3d and checkpoints it with typed zero-alloc CharacterSnapshot3d.
    let mut player = CharacterVirtual3d::new(
        CharacterSettings3d::default(),
        Vec3::new(0.0, 1.0, 0.0),
    )?;
    let mut commands = CommandBuffer3d::new(0, 0, 1);
    let mut world_snap = World3dSnapshot::default();
    let mut player_snap = CharacterSnapshot3d::default();
    let mut tx_scratch = SyncTransactionScratch3d::default();

    // 1. Capture world and host-owned controller together at the exact same tick.
    let _ = world.sync_queries()?;
    world.capture_snapshot(&mut world_snap);
    player.capture_snapshot(&mut player_snap);

    // 2. Advance one canonical tick: query -> drop view -> submit -> step.
    let dt = 1.0 / 60.0;
    let step_once = |world: &mut World3d,
                     player: &mut CharacterVirtual3d,
                     commands: &mut CommandBuffer3d,
                     tick: u64|
     -> Result<(), PhysicsError> {
        commands.clear(tick);
        player.set_relative_velocity(Vec3::new(3.0, 0.0, 0.0))?;
        {
            let view = world.query_view()?;
            player.extended_update(dt, -Vec3::Y * 9.81, UpdateSettings::default(), &view, commands)?;
        }
        world.apply_batch_ordered(std::slice::from_mut(commands))?;
        world.step(dt)
    };

    step_once(&mut world, &mut player, &mut commands, 1)?;
    let predicted_pos = player.position();
    let predicted_digest = world.state_digest(DigestMode::ExactInternal)?;

    // 3. Verify BARYXWLD v1 late-join binary state round-trip parity.
    let mut wire = Vec::new();
    world.encode_binary_state(&mut wire)?;
    assert_eq!(&wire[..8], b"BARYXWLD");

    // 4. Soft-reconcile small deltas, or reject oversized deltas with zero mutation.
    let pose = world.body_transform(crate_id).unwrap();
    let (v, w) = world.body_velocity(crate_id).unwrap();
    let soft = world.reconcile_body_state_with_sleep(
        crate_id,
        BodyPose3d::new(pose.p + Vec3::new(0.02, 0.0, 0.0), pose.q),
        v,
        w,
        ReconcilePolicy::default(),
        None,
    )?;
    assert_eq!(soft, ReconcileOutcome::SoftReconciled);

    let strict = ReconcilePolicy {
        on_exceed_threshold: OverThresholdAction::RejectWithoutMutation,
        ..Default::default()
    };
    let rejected = world.reconcile_body_state_with_sleep(
        crate_id,
        BodyPose3d::new(pose.p + Vec3::new(5.0, 0.0, 0.0), pose.q),
        v,
        w,
        strict,
        Some(true),
    )?;
    assert_eq!(rejected, ReconcileOutcome::ExceededThreshold);

    // 5. Atomic scratch transaction cleanly separates host aborts from rescue failures.
    let aborted = world.try_sync_transaction_with_scratch(&mut tx_scratch, |w| {
        w.set_determinism_log_enabled(true);
        w.step(dt).map_err(|_| "step_failed")?;
        Err::<(), _>("discard_speculative")
    });
    assert_eq!(aborted, Err(TransactionError::Operation("discard_speculative")));

    // 6. Rewind world and typed character snapshot together, re-sync queries, and replay.
    world.restore_snapshot(&world_snap)?;
    player.restore_snapshot(&player_snap)?;
    let _ = world.sync_queries()?;
    step_once(&mut world, &mut player, &mut commands, 1)?;

    assert_eq!(player.position(), predicted_pos);
    assert_eq!(world.state_digest(DigestMode::ExactInternal)?, predicted_digest);
    Ok(())
}
```

## 诊断、调试绘制、离线录制与实时遥测

- **分色、实体/线框与视锥裁剪调试叠加层**：在 `DebugDrawFlags` 上选择 `DebugColorMode::{MotionType, SleepState, Island, ShapeType}` 与 `DebugShapeMode::{Wireframe, Solid, SolidWithWireframe}`（实现默认空操作的 `DebugDraw2d::triangle` / `DebugDraw3d::triangle` 回调，即可渲染外向逆时针绕序 CCW 着色几何体），并按需启用诊断图层（`center_of_mass`、`velocities`、`joint_limits`、`contact_impulses`、`graph_colors`、`articulations`）。通过 `debug_draw_relative_to_in_bounds(render_origin, Some(visible_aabb), flags, &mut sink)` 传入相对相机原点与可见视锥包围盒（在 `World2dF64`、`World3d` 和 `World3dF64` 上接口对称），在大世界下依然保持清晰且复杂度为 O(visible)；并通过各扩展的零分配 `debug_draw_relative_to` 将玩法控制器与刚体世界同屏绘制。
- **零分配统计、耗时剖析与原地调参**：读取 `world.stats()`（`WorldStats2d` / `WorldStats3d`）与 `world.step_profile()`（`StepProfile2d` / `StepProfile3d`，可配合 `set_profile_clock`），全程不改动任何仿真比特。`World2d` 与 `World3d` 均支持原地 `set_shape_material(shape, friction, restitution, rolling_resistance)`（更新摩擦、恢复系数和滚动阻力，保持接触连续）、`set_shape_tangent_speed(shape, speed)`（更新传送带表面速度）及 `set_joint_collide_connected(joint, enabled)`。注意：零质量的动态刚体（未挂载实体形状，或仅挂载零密度传感器且未调用 `set_body_mass_properties`）不会在重力下产生加速度。
- **离线 1-ULP 失步定位、`BARYXREC`/`BARYXSTR` 与 `LiveInspectorServer`**：当两个节点在 `DigestMode::ExactInternal` 上出现分歧时，离线调用 `diff_world_state_2d(&a, &b)` / `diff_world_state_2d_f64(&a, &b)` / `diff_world_state_3d(&a, &b)`（或对 `BARYXREC` v1 / 流式 `BARYXSTR` v1 录制归档调用 `diff_recordings_2d`/`3d`），精确定位首个出现差异的刚体、坐标轴、速度、形状、关节、接触点或忽略配对直至 `a_bits` / `b_bits`。实时调试时可挂载非阻塞 `LiveInspectorServer::bind("127.0.0.1:9001")`（`capture_live_frame_3d` + `accept_pending()` + `broadcast_frame(&frame)`，基于双向二进制 `BARYXLI1` v1 协议并在 `LiveInspectorSession` 内置 4 MiB 单帧入站保护上限），在浏览器回放器中实时查看桌面端或服务端物理状态。

```rust
use baryx::{AllFilters, GroupFilterTable, GroupFilterTag};
use baryx::d2::World2d;
use baryx::d3::*;
use baryx::delta::{DELTA_HEADER_LEN, DeltaDecoder3d, DeltaEncoder3d, DeltaQuantConfig};
use baryx::live_inspector::{LiveInspectorServer, capture_live_frame_3d};
use baryx::softbody::{
    HairStrandDesc3d, LocalSpaceConfig3d, SoftBodyAsset3d, SoftBodyConfig3d, SoftBodyController3d,
};

fn main() -> Result<(), PhysicsError> {
    // 1. 2D transactional RAII pull-stepping (early drop rolls back bit-for-bit).
    let mut w2 = World2d::new();
    let d2_before = w2.state_digest(DigestMode::ExactInternal)?;
    {
        let mut step = w2.begin_step(1.0 / 60.0)?;
        let _ = step.continue_step()?;
    }
    assert_eq!(w2.state_digest(DigestMode::ExactInternal)?, d2_before);
    {
        let mut step = w2.begin_step(1.0 / 60.0)?;
        while step.continue_step()? {}
        step.finish_step()?;
    }

    // 2. 3D RAII pull-stepping, Read-During-Step snapshot, GroupFilterTable & rollback reserve.
    let mut w3 = World3d::new();
    w3.reserve_rollback_capacity(64, 64, 128, 128)?;
    let mut groups = GroupFilterTable::try_new(4)?;
    groups.disable_collision(0, 1);
    let mut shape_desc = ShapeDesc3d::new(Shape3d::Box(Box3d::try_new(Vec3::splat(0.4))?));
    shape_desc.user_data = GroupFilterTag::encode(1, 0);
    let box_id = w3.create_body(BodyDesc3d::dynamic_at(Vec3::new(0.0, 2.0, 0.0)))?;
    w3.attach_shape(box_id, shape_desc)?;
    let _ = w3.sync_queries()?;
    let mut read_snap = w3.capture_query_snapshot();
    w3.capture_query_snapshot_into(&mut read_snap);
    let composed_filter = AllFilters(&[&groups]);
    {
        let mut step = w3.begin_step_with_options(
            1.0 / 60.0,
            &InlineScheduler,
            &composed_filter,
            None,
        )?;
        // `read_snap` stays valid and lock-free while the writer steps `w3`.
        let ray = Ray3d { origin: Vec3::new(0.0, 5.0, 0.0), dir: -Vec3::Y, max_t: 10.0 };
        assert!(read_snap.cast_ray(ray, QueryFilter3d::ALL)?.is_some());
        while step.continue_step()? {}
        step.finish_step()?;
    }

    // 3. `BARYXDLT` quantized delta sync + non-blocking `LiveInspectorServer` telemetry.
    let mut enc = DeltaEncoder3d::try_new(DeltaQuantConfig::default())?;
    let dec = DeltaDecoder3d::new();
    let mut peer = World3d::new();
    let mut full = Vec::new();
    w3.encode_binary_state(&mut full)?;
    peer.decode_binary_state(&full)?;
    let mut wire = Vec::new();
    enc.sync_baseline(&w3);
    w3.set_body_sleeping(box_id, true)?;
    w3.step(1.0 / 60.0)?;
    let _ = enc.encode_delta(&w3, &mut wire)?;
    let _ = dec.apply_delta(&mut peer, &wire)?;
    w3.step(1.0 / 60.0)?;
    let idle = enc.encode_delta(&w3, &mut wire)?;
    assert!(idle.bodies.is_empty() && wire.len() == DELTA_HEADER_LEN);

    let frame = capture_live_frame_3d(&w3, "host-demo", 1.0 / 60.0)?;
    let mut ws = LiveInspectorServer::bind("127.0.0.1:0")
        .map_err(|_| PhysicsError::InvalidParameter)?;
    let _ = ws.accept_pending();
    let _ = ws.broadcast_frame(&frame);

    // 4. Secondary motion `LocalSpaceConfig3d` + `on_teleport()` reset.
    let strand = HairStrandDesc3d::new(
        vec![Vec3::new(0.0, 1.5, 0.0), Vec3::new(0.0, 1.3, -0.05), Vec3::new(0.0, 1.1, -0.1)],
        0.015,
    );
    let mut hair = SoftBodyController3d::new(
        SoftBodyAsset3d::hair_strands(&[strand])?,
        BodyPose3d::new(Vec3::ZERO, Quat::IDENTITY),
        SoftBodyConfig3d {
            enable_rigid_coupling: false,
            local_space: LocalSpaceConfig3d {
                linear_inertia_scale: 0.4,
                angular_inertia_scale: 0.4,
                induced_wind_scale: 0.5,
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    hair.set_reference_frame(BodyPose3d::new(Vec3::new(0.2, 0.0, 0.0), Quat::IDENTITY), 1.0 / 60.0)?;
    hair.step(&mut w3, 1.0 / 60.0)?;
    hair.on_teleport(BodyPose3d::new(Vec3::new(50.0, 0.0, 0.0), Quat::IDENTITY))?;
    Ok(())
}
```
