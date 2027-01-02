# 宿主引擎集成最佳实践

将 Baryx（`baryx-2d`、`baryx-3d` 及玩法扩展模块）集成至自研游戏引擎、ECS 调度器、动画/IK 管线或回滚网络同步（rollback netcode）主循环的实用工程规范。除非另有说明，下文示例以 3D 类型展示；`baryx-2d` 遵循完全对称的固定步长、查询、拉取步进、命令缓冲与回滚契约（`World2d`、`World2dF64`、`QueryView2d`、`CommandBuffer2d`、`WorldStep2d`）。

## 标准固定步长帧序与步进模型

将所有物理写操作集中在单一确定性固定步长阶段（`dt = 1.0 / 60.0`）内执行，对可变帧增量做上限裁剪，并限制追帧子步（catch-up sub-ticks）次数。所有世界、控制器与对象池类型均实现 `Send + Sync + 'static`，可直接作为 ECS 资源存放。

```text
1. 固定步长累加器（dt = 1/60，限制追帧步数）
2. 暂存运动学平台目标位姿、批量增删刚体批次并提交到期的静态地形区块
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

- **延迟批量 BVH 发布（`2d` & `3d`）**：`World2d` 与 `World3d` 均将静/动态 BVH 发布和规范形状排序推迟到 `sync_queries()` 或 `step()` 执行。批量加载场景、地形区块或刚体时，先集中写入再统一调用一次 `world.sync_queries()?`，让静态 BVH 一次性构建最优 SAH 树，流式增量插入也会通过几何倍增 SAH 重建自动自愈。
- **查询视图与步进期并发读**：未同步时直接调用 `&self` 查询仍会经回退路径看到最新修改，但先调 `sync_queries()?` 才能跑满 BVH 吞吐并保持 `diff_world_state_*` / `state_digest` 稳态零分配。返回的 `QueryView2d<'_, P>` / `QueryView3d<'_, P>` 可在并行只读系统间共享并在修改世界前释放；3D 若需在 `step()` 执行**期间**并发查询，步进前调用 `capture_query_snapshot()` 或零分配的 `capture_query_snapshot_into(&mut snap)` 捕获独立的 `ReadOnlyQuerySnapshot3d<P>`。
- **统一 RAII 拉取步进与对称求解器缝**：2D（`WorldStep2d` / `WorldStep2dF64`）与 3D（`WorldStep3d` / `WorldStep3dF64`）共享一致的 `begin_step`、`begin_step_with_hooks`、`begin_step_with_options`、`continue_step`、`continue_step_batched` 与 `finish_step` 契约，提前 `drop` 即逐比特回滚。自定义用户约束（`register_user_constraint` / `user_constraint` / `user_constraint_mut` / `remove_user_constraint` / `user_constraint_count`）与可断裂关节限位（`set_joint_break_limits` / `joint_break_limits`）在 2D/3D 命名完全对称；3D 中可调用 `world.body_mobility_world(id)` 以 O(1) 获取含轴锁的 `(com, inv_mass_vec3, world_inv_inertia)`。
- **被动关节摩擦（`2d` & `3d`）**：在关节描述符（`JointDesc2d`、`JointDesc3d`、`RevoluteJoint3d`、`SwingTwistJoint3d`）上通过 `with_max_friction_torque(torque)` 配置铰链与球摆扭转阻力，或在运行时调用 `world.set_joint_max_friction_torque(joint_id, torque)` 调整。被动摩擦在对应马达通道未激活时生效，可稳定阻尼门扇或松弛肢体而避免马达过冲。
- **原子批处理生命周期与持久隔离标记**：批量生成或销毁刚体时优先使用 `world.create_bodies_batch(&items)` 与 `world.destroy_bodies_batch(&ids)`，按调用顺序原子发布。每步后检查 `world.events().quarantined`（`QuarantineEvent`）以及时记录或回收数值异常刚体与铰接树；`QUARANTINED` 标记会在回滚快照和 `BARYXWLD` 往返中持续保留，直到宿主移除或重建该刚体。
- **稀疏写回、插值与瞬移处理**：遍历 `world.moved_bodies()` 而非全部刚体——休眠与静态刚体零输出。将宿主实体句柄存入 `BodyDesc::user_data`，写回前校验存活，按累加器余数 `alpha` 在 `record.prev_pose` 与 `record.pose` 间插值，遇 `record.teleported == true` 或回滚恢复后立即贴合位姿。
- **运动学边界防挤压（`SolverConfig::enable_kinematic_containment`）**：默认开启（`true`），移动的运动学边界将动态刚体堆挤压超过 `linear_slop` 时在 CCD 后执行有界的墙面优先脏前沿 NGS 位置投影（空闲时立即退出）。压碎机、狭窄电梯和旋转容器需要防逃逸时保留默认值；多移动平台的高吞吐开放场景可设为 `false`，改用纯 TGS Soft + 高速物体 CCD 并辅以加厚墙体、更高 `substeps` 或马达驱动动态刚体。

## 大世界、流式地形与相对渲染原点桥接

根据地图半径预先选定一种坐标系策略：

| 策略 | 权威世界类型 | 适用场景 | 宿主边界规则 |
| --- | --- | --- | --- |
| **双精度世界 + 渲染原点** | `World3dF64` / `World2dF64`（`f64-world`） | 无缝开放世界（> 约 2 km）、流式地形区块 | 将 `render_origin: DVec3`（或 `DVec2`）对齐到 2 的整数次幂米级网格（如 256 m）；先在 `f64` 中做减法，再收窄为 `f32`。 |
| **浮动原点重定位（Rebase）** | `World3d` / `World2d`（`f32`） | 偏好 `f32` 存储的单区世界 | 在共享固定 tick 调用 `world.shift_origin(delta)?`，并在同一 tick 事务中同步平移角色、载具、布娃娃、软体、渲染器与导航目标。 |

将 `World3dF64` 桥接到 `f32` 渲染器或接入流式开放世界几何时：

- **将 `render_origin` 对齐至 2 的幂**（如 `256.0` 或 `512.0` m），使 IEEE-754 重定位不引入亚毫米级舍入漂移。
- **跨边界查询全程保持 `f64`**：调用 `cast_ray_f64` 或 `cast_shape` 前在 `f64` 中加上 `render_origin`；拿到命中结果后先在 `f64` 中从 `hit.point` / `hit.witness_target` 减去 `render_origin`，再收窄到 `f32`。
- **优先使用内置相对原点读取接口**：调用 `RagdollInstance3d::read_world_poses_relative_to`、`RagdollInstance3d::read_local_bone_poses_relative_to`（及 `ArticulatedRagdoll3d` 对应接口）与 `world.debug_draw_relative_to(render_origin, flags, &mut sink)`，不要将原始 `DVec3` 直接强转为 `Vec3`。
- **脏美术网格离线烘焙与带 Halo 流式分块**：外部或美术导出的三角网格先离线经 `baryx_vhacd::sanitize_mesh` 清理，并离线烘焙为 `CookedMeshBlob`（`BARYXMSH` v1）/ `CookedCompoundBlob`（`BARYXVHC` v1），避免在仿真线程执行烘焙。开放世界静态网格分块在后台线程预备边界邻接信息后，原子调用 `apply_prepared_halo_patches` / `commit_static_chunks_with_halos` 消除区块接缝幽灵边绊脚。
- **`VoxelGrid3d` 地形接缝与薄子形状厚度限制**：
  - 通过 `VoxelGrid3d::try_new_with_boundary_halo`、`World3dCore::modify_voxel_cells_with_halo` 或 `set_voxel_boundary_halo` 传入只读单格邻域 `VoxelBoundaryHalo3d`（6 个面位图及可选 12 条对角棱带），让相邻区块独立剔除接缝内面并精确计算共面（`-1`）或内凹二面角，无需修改邻块。
  - 全空气区块（`is_empty()`）与被六面邻域封住的地下区块（`!has_exposed_surface()`）均为合法空表面（`local_aabb() == Aabb3::EMPTY`，BVH/查询/窄相 O(1) 跳过）。挖空最后一格、回填或回滚均保留原 `ShapeId`，且省略逐格 `materials` 时 `BARYXWLD` 会跳过 `u16` 材质数组与 `Vertices` 预算扣减（`16^3` 区块由约 `8.7 KiB` 缩至约 `550 B`）。
  - `Box3d` 与 `Compound` 子形状强制 `MIN_SHAPE_THICKNESS_3D = 0.005 m`（5 mm）以保证 8 位 Zero-EPA SAT 数值稳健；厚度不足 5 mm 的台阶或薄板请在宿主侧合并盒体或烘焙成带斜面的凸楔体。
- **四种世界共用泛型适配层**：`World2dCore<Pos: WorldPos2>`（`World2d` / `World2dF64`）与 `World3dCore<P: WorldPos3>`（`World3d` / `World3dF64`）提供对称的泛型步进、返回 `Result` 的查询（`cast_ray` / `project_point` / `query_aabb` / `overlap_point`）、`SyncTransactionScratch`、`DeltaEncoder`/`DeltaDecoder` 与 `WorldRecorder`/`WorldReplayer`。宿主引擎或回滚库可用单个泛型 trait 驱动全部四种世界，无需重复编写 `f32`/`f64` 胶水代码。

## 空间查询与碰撞过滤语义

以下 5 类容易被忽略的查询与过滤边界行为若未妥善处理，往往会在宿主适配层埋下隐患：

| 查询 / 过滤情形 | Baryx 契约 | 推荐宿主处理方式 |
| --- | --- | --- |
| **射线起点位于实体内部** | `cast_ray` / `cast_ray_f64` 返回 `started_inside == true`、`t == 0.0`、`point == origin`，以及回退法线 `-dir`。 | 对于在台阶边缘可能轻微嵌入地面的足部 IK 或坡度探针，检查 `hit.started_inside` 并调用 `view.project_point(origin, radius, filter)?` 以恢复真实的外向表面点与法线。 |
| **形状扫掠比例与状态** | `cast_shape` 接收位移 `d = unit_dir * max_dist`，返回 `[0, 1]` 区间内的 `precise_fraction` 与 5 种 `ShapeCastStatus` 枚举之一。 | 先防卫 `max_dist == 0.0`。将 `Hit`、`InitialOverlap` 与 `ZeroMotion` 视为阻挡命中；将 `Separating` 视为未命中；对 `IterationCap` 采取保守处理。坡度对齐优先使用 `hit.surface_normal` 而非 `hit.contact_normal` 以免台阶棱角把脚向外踢偏，并在薄双面几何上检查 `hit.back_face`。 |
| **排除多刚体自身骨架** | `QueryFilter3d<'a>` 支持 1 个 `exclude_body` 外加任意长度的借用切片 `excluded_bodies: &'a [BodyId]`（通过不会失败的 `.exclude_bodies(&ids)`）。 | 可直接将角色或布娃娃自身的 `body_ids()` 切片传给 `.exclude_bodies(&ids)`。对密集骨架仍建议将受击盒隔离到专用的 `CollisionFilter` 层级位以便 BVH 剪枝，并在密集场景（> 16 个有效命中）中通过 `cast_shape_with_scratch` 复用 `ShapeCastScratch3d` 实现稳态零分配。 |
| **刚体 vs `ArticulationTree`** | `cast_ray` 与 `cast_shape` 仅查询刚体；约化坐标铰接体位于独立的查询通道。 | 默认查询自动忽略 `ArticulatedRagdoll3d` 连杆。需要命中或遍历铰接连杆碰撞体时，使用 `cast_ray_articulation` / `cast_shape_articulation`、统一接口 `cast_ray_all_targets` / `cast_shape_all_targets`（`QueryTarget3d`）或 `visit_articulation_shapes` / `visit_articulation_shapes_in_aabb`。 |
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

## 按需启用的接触钩子（v0.8 破坏性默认变更）

自 `v0.8` 起，`PhysicsHooks2d::hook_scope()` 与 `PhysicsHooks3d::hook_scope()` 默认返回 `ContactHookScope::OptInShapes`，不再对全世界的每个实体接触对触发修改钩子。并行配对过滤器 `pair_filter()`（`PureParallelContactFilter`）不受该范围限制，仍始终作用于所有候选对。

- **显式标记形状或切回全局范围**：通过 `ShapeDesc2d::with_contact_hooks(true)` / `ShapeDesc3d::with_contact_hooks(true)`、`ChainDesc2d::with_contact_hooks(true)` 或运行时 `world.set_shape_contact_hooks(shape_id, true)` 为需要接触回调的形状开启钩子。仅当所有实体接触对均需自定义逻辑时，才覆写 `fn hook_scope(&self) -> ContactHookScope { ContactHookScope::All }`。
- **求解后冲量回调（`on_contact_solved`）**：在 `modify_solver_contacts` 或 `ordered_pre_solve` 中设置 `contact.report_solved = true`，以接收对应接触对的最终求解冲量。零冲量的非接触推测流形保持静默，实际接触与连续碰撞在提交后按规范顺序调用 `on_contact_solved(pair, impulse)`。
- **响应模式（`ContactResponseMode`）**：将 `contact.mode` 设为 `ContactResponseMode::Solve`（默认）、`ContactResponseMode::Sensor`（仅上报重叠事件而不产生求解冲量）或 `ContactResponseMode::Ignore`（本帧忽略该对）。将 `contact.enabled = false` 会把 `Solve` 转为 `Ignore`，同时保留显式设置的 `Sensor` 模式。
- **单接触质量缩放与热启动隔离**：通过 `contact.mass_scale`（`ContactMassScale`）单独缩放单个接触对两侧的逆质量与逆惯量，无需修改刚体本身质量属性。凡使用非单位 `ContactMassScale` 的接触均自动隔离跨帧热启动缓存，防止缩放冲量泄漏到下一帧。
- **严格的 `1e6` 编辑上限**：钩子修改的摩擦系数、切向速度、滚阻/扭阻、表面运动、间隙与逆质量倍率均受 `1e6`（`CONTACT_EDIT_LIMIT`）约束，`restitution` 限制在 `[0.0, 1.0]`。任何非有限值或越界修改都会原子拒绝当前步进，不污染世界状态。

## 玩法扩展所有权、组合步进与动画交接

Baryx 内部不保留任何自旋锁或隐蔽扩展镜像（`ADR-0021`）。在同一物理世界上组合运行多个玩法扩展时，请按固定确定性顺序遵循以下所有权与生命周期契约：

| 扩展模块 | 所有权与回滚模型 | 共享世界帧序 | 二进制持久化（`BARYXWLD` v1） | 原点平移 |
| --- | --- | --- | --- | --- |
| `CharacterVirtual2d` / `3d` | 宿主持有 `RollbackParticipant` | `extended_update(&view, &mut cmd)` -> `apply_batch_ordered` -> `world.step` | 宿主随世界帧封装参与者字节流 | `character.shift_origin(delta)` |
| `VehicleController3d` / 摩托 / 履带 | 世界持有 `UserConstraint3d`（`VEH3`） | `prepare_step` -> `world.step` -> `finish_step` | 注册 `VehicleCodec3d`，按序号取回句柄并调用 `rebind` | `vehicle.shift_origin(&mut world, delta)` |
| `RagdollPool3d` / `ArticulatedRagdoll3d` | 宿主持有 `RollbackParticipant`（刚体/树在世界内） | `prepare_step` -> `world.step` -> `finish_step` | 先恢复世界，再调用 `restore_with_world` / `restore_state` | `ragdoll.shift_origin(delta)` |
| `SoftBodyController3d` | 宿主持有 `RollbackParticipant` | `prepare_step` -> `world.step` | 宿主随世界帧封装参与者字节流 | `softbody.shift_origin(delta)` |

保持玩法物理与视觉动画的职责边界清晰解耦：

- **不要将 `CharacterVirtual3d::ground_position()` 直接用作足部 IK 目标**：在楼梯与陡峭台阶边缘处，胶囊体底部悬于踏板之上。改用 `character.ground_state()`（`GroundState::OnGround` 对比 `InAir` / `NotSupported`）控制锁脚开关，并通过上方的查询桥接投射专用足部射线或球体扫掠。
- **使用 `character.relative_velocity()` 驱动移动并处理挤压检测**：`relative_velocity()` 已扣除支撑平台的携带速度，让站在移动甲板上的角色保持待机。在每次提交步进后检查 `character.is_crushed()`（或实现 `CharacterContactListener::on_crushed()`），响应未解除的多平面封闭挤压与对向活塞夹击，同时不误报可逃逸的开放楔角。
- **使用 `BodyId::raw()` 作为承载物键值**：`BodyId::raw()` 以规范布局将 `(index, generation)` 打包为 `u64`，可与 `world.body_type(id)`（`Static` 对比 `Kinematic` / `Dynamic`）自然配合。若承载系统还需搭乘 `ArticulationLinkId`，请通过轻量宿主承载表映射 `QueryTarget3d` 的两种变体，不要魔改 `BodyId` 原始比特位。
- **载具车轮探针选型**：使用带正 `shoulder_radius` 的 `WheelProbeMode::CylinderCast` 扫掠圆角胎肩，避免压马路牙子时尖锐轮缘卡顿；或选用 `WheelProbeMode::MultiRayPatch` 每帧采样中心、双胎肩与两处胎面弧共 5 条射线并融合同表面共面命中。
- **将视觉骨架映射到精简布娃娃子集并启用被动摩擦**：在渲染骨架（60–150 根骨骼）与布娃娃（12–20 根骨骼）间维护双向索引表，写回局部旋转时保留绑定骨长。链式调用 `RagdollAsset3d::with_passive_joint_friction(base_torque)` 按各关节驱动上限比例施加被动阻尼，抑制松弛肢体抖动。
- **世界原生持有的铰接体闭环（`articulation`）**：通过 `World3dCore::create_articulation_loop` 搭配 `ArticulationLoopDesc3d::spherical(...)` 或 `ArticulationLoopDesc3d::weld(...)` 直接将约化坐标闭环注册进子步求解器，或在 `baryx-ragdoll` 中调用 `ClosedLoopJoint3d::attach_native(&mut world)`。已原生挂载的闭环**切勿**再重复调用 `ClosedLoopJoint3d::solve`，否则会在同一子步内施加双倍约束冲量。
- **闭环布娃娃状态切换**：
  1. *动画 → 布娃娃*：将连续两帧动画世界姿态采样 `(previous, current, dt)` 传入 `RagdollPool3d::spawn` 或 `activate`，使四肢准确继承线速度与角速度。
  2. *主动布娃娃（Active Ragdoll）*：通过 `set_active_target` 写入 IK 后的局部目标姿态，步进对象池，按相对 `render_origin` 读回姿态，并将布娃娃骨骼胶囊作为外部碰撞体交给次级弹簧/头发/布料解算器。
  3. *布娃娃 → 动画*：捕获最终物理姿态作为宿主惯性化（inertialization）/混合的起始姿态，随后调用 `pool.park(&mut world, slot)` 回收槽位，实现零堆内存抖动。
- **软体测地线 LRA 限伸与瞬移重置**：在布料网格上链式调用 `SoftBodyAsset3d::with_default_geodesic_lra()`，将锚定粒子的最大拉伸限制在静止网格最短测地路径的 102% 以内，同时保持无锚点连通分量自由运动。当头发或百褶裙运行在角色局部参考系（`LocalSpaceConfig3d` + `set_reference_frame`）中时，过场切镜、重生传送或闪现瞬移务必调用 `controller.on_teleport(new_pose)?` 剥离残留携带速度。

## 数学库互操作、Cargo 特性、栈预算与线程规范

- **干净的 `glam` 与 `serde` Feature 统一**：`baryx` 的可选 `glam` feature 仅以 `default-features = false, features = ["nostd-libm", "f64"]` 拉入 `glam`，因此启用 `baryx/glam` 不会把 `libm` 传染给渲染器侧对 `glam` 的使用。宿主可启用 `baryx/glam` 获得 `From`/`Into` 转换或在边界直接拷贝字段；启用 `baryx/serde` 向全工作区透传 `verim` 数学类型的 `#![no_std]` 零分配 `Serialize`/`Deserialize` 支持。
- **MSRV 与 `no_std`**：`verim` 支持 Rust `1.85+`，零强制依赖且无堆分配器需求（适合共享网络同步或动画数学 crate）。完整的 `baryx` 工作区在 `#![no_std]` + `alloc` 下支持 Rust `1.88+`。
- **Debug 栈安全（Windows 默认 1 MiB 主线程）**：CoW 分页（`PagedCowVec`）、`ConstraintGraph`、`MeshContactScratch3d`、`World3dCore`、`World2dCore`、快照、检查点及四大扩展草稿均已堆化，内联体积极小（`World3d <= 1 KiB`、`World3dSnapshot <= 64 B`）。CI 已在 **256 KiB** 未优化 Debug 线程内验证全量 2D/3D/f64 初始化、CoW 预留、网格步进、二进制往返与全部扩展，无需额外开 8 MiB 初始化线程。
- **将 `DeterministicFpGuard` 作用域收窄到最小**：Baryx 在内部通过 RAII 守卫管理浮点控制标志。不要在无关的渲染、音频或第三方数学代码期间一直持有 `DeterministicFpGuard`。
- **自定义 `TaskScheduler` 不变量**：确保每个逻辑工作索引 `0..n` 恰好执行一次，返回前 join 全部工作线程，并避免可能导致线程池饥饿的嵌套阻塞派发。按确定性键 `(tick, phase, producer)` 对每份 `CommandBuffer` 排序——绝不依赖工作线程完成顺序。
- **内存安全与 Unsafe 隔离**：工作区 13 个库中的 11 个（含 `baryx`、`baryx-foundation`、两个几何 crate、两个物理引擎、`baryx-vhacd` 与全部 4 个玩法扩展）均强制开启 `#![forbid(unsafe_code)]`，由 CI 中的 `ci/check_boundaries.py` 校验。库代码 `unsafe` 严格收口于 `verim`（`simd/` 与 `fp_guard/`）和 `baryx-core`（`DisjointVerifier` 唯一性证明之后的 `disjoint` 图着色 `&[UnsafeCell<T>]` 原始指针散射写入与 `ResidentThreadPool`），并持续通过 Miri 验证（`cargo +nightly miri test --locked --lib -p verim -p baryx-core`）。

## 回滚、网络纠偏与二进制持久化清单

在场景加载阶段预先分配 `World3dSnapshot` / `World2dSnapshot` 槽位（或 `RollbackRing`）、`RagdollPool3d` 容量、`CharacterVirtual` 状态缓冲区以及 `ShapeCastScratch3d`，从而确保稳态步进、快照捕获、状态恢复与空间查询全程零堆分配。

- **预先保留深度回滚池并校验导入后的候选对预算**：在场景加载期调用 `world.reserve_rollback_capacity(bodies, shapes, pairs, pages)?`，使 16–64+ 帧深度回滚环保持稳态零分配。导入仅恢复持久接触的 `BARYXWLD` 检查点后，在下一步前调用 `world.validate_rollback_capacity(bodies, shapes, pairs, pages)?`（或 `count_awake_candidate_pairs_up_to(limit)?`）校验宽相与 `HalfSpace` 候选对预算；联机会话中各端应协商一致的初始预留容量与创建顺序，保证第 0 帧起 `DigestMode::ExactInternal` 逐比特一致。
- **组合宿主摘要并使用零分配强类型角色快照**：通过 `RollbackParticipant` 在同一帧捕获世界快照与宿主持有的角色（内存回滚用 `CharacterSnapshot2d` / `CharacterSnapshot3d` 的 `capture_snapshot` / `restore_snapshot`；网络检查点用 `encode_binary_state` / `decode_binary_state`）、布娃娃与软体状态。按固定规范顺序折叠 `world.state_digest(DigestMode::ExactInternal)`、全部参与者的 `state_digest()` 与宿主实体绑定元数据，恢复前先全量校验参与者载荷，且先恢复世界再恢复绑定世界句柄的参与者（如 `RagdollPool3d::restore_with_world`）。
- **及时回收被淘汰的 CoW 快照并复用事务缓冲区**：向 `RollbackRing::capture_slot_for_step_with` 与 `truncate_after_with` 传入 `|old| world.recycle_snapshot(old)`，立即归还独占 CoW 页与休眠内存块。多步原子操作（导入检查点、平移原点、批量销毁）优先使用 `world.try_sync_transaction_with_scratch(&mut scratch, ...)`（`SyncTransactionScratch2d` / `SyncTransactionScratch3d`），零分配复用快照并区分 `TransactionError::Operation(E)`（干净回滚）与 `TransactionError::RescueFailed { cause, rescue }`（失败封闭毒化），无需 `E: From<PhysicsError>`。
- **保留热启动或按策略零修改拒绝超限纠偏**：小幅权威纠偏调用 `world.reconcile_body_state_with_sleep(id, pose, lin_vel, ang_vel, policy, auth_sleeping)`（载具用 `VehicleController3d::reconcile_state_with_sleep(..., wheel_tolerance)` 搭配 `WheelReconcileTolerance` 死区），保留接触热启动（`ReconcileOutcome::SoftReconciled` 对比 `Teleported`）。若外层回滚宿主希望超限时整体回滚重演，设置 `policy.on_exceed_threshold = OverThresholdAction::RejectWithoutMutation` 使超限返回 `Ok(ReconcileOutcome::ExceededThreshold)` 且零修改，并用 `snapshot.body_change_flags(&world, id)`（`BodyChangeFlags`）比对保留检查点。
- **按需启用六阶段日志定位失步**：正常运行时保持 `enable_determinism_log` 关闭以走静态快速路径。二分定位失步时通过 `world.set_determinism_log_enabled(true)` / `(false)` 以 O(1) 切换重放可疑帧；2D 与 3D 均在 `BARYXWLD` 帧中省略临时 `DeterminismLog` 条目并在解码时清空。
- **低带宽 `BARYXDLT` v1 增量同步与向后兼容的 `BARYXWLD` v1**：高频状态复制使用 `DeltaEncoder2d`/`3d` 与 `DeltaDecoder2d`/`3d`（`BARYXDLT` v1，休眠场景自动收敛为精确 92 字节帧头）；中途加入全量同步使用 `encode_binary_state` / `decode_binary_state`（`BARYXWLD` v1）。`BARYXWLD` v1 保持对 `v0.7.0` 检查点的向后兼容，历史存档可在 `v0.8` 中直接无损解码。
- **不可信解码默认强制 `BinaryLimits`**：所有不可信解码入口（`decode_binary_state`、`CookedMeshBlob::load_bytes`/`from_bytes`、`CookedCompoundBlob::decode_bytes`/`from_bytes`、`WorldReplayer::from_bytes`）自动强制 `BinaryLimits::default()`（`160 MiB`、`65,536` 刚体/关节、`131,072` 形状、`16,785,409` 顶点、`16,777,216` 三角形、`64` 节区；配合累计 `BinaryBudget` 及 `RecordingLimits::max_command_bytes`），超限即返回 `PhysicsError::BinaryLimitExceeded`。仅对受信任的大型归档使用 `*_with_limits` 或 `*_unchecked`。
- **回滚后缓存清理与确定性输入**：在 `restore_snapshot` 后丢弃陈旧的 `moved_bodies()` 增量，重置视觉插值基准（`prev_pose = pose`），绝不复用已废弃推测时间线上的 `BodyId`。玩法输入生成全程使用 `verim::math` 并避免依赖平台 `libm` 与 `HashMap` 遍历顺序。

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

- **分色、实体/线框与视锥裁剪调试叠加层**：在 `DebugDrawFlags` 上选择 `DebugColorMode::{MotionType, SleepState, Island, ShapeType}` 与 `DebugShapeMode::{Wireframe, Solid, SolidWithWireframe}`（实现可选 `DebugDraw2d::triangle` / `DebugDraw3d::triangle` 回调以渲染外向逆时针 CCW 着色几何体），并按需启用诊断图层（`center_of_mass`、`velocities`、`joint_limits`、`contact_impulses`、`graph_colors`、`articulations`）。通过 `debug_draw_relative_to_in_bounds(render_origin, Some(visible_aabb), flags, &mut sink)` 传入相对相机原点与可见视锥包围盒——该接口在全部四种世界（`World2d`、`World2dF64`、`World3d`、`World3dF64`）上完全对称——保持大世界清晰与 O(visible) 复杂度，并配合各扩展的零分配 `debug_draw_relative_to` 同屏绘制玩法控制器。
- **零分配统计、耗时剖析与原地调参**：读取 `world.stats()`（`WorldStats2d` / `WorldStats3d`）与 `world.step_profile()`（`StepProfile2d` / `StepProfile3d`，可配合 `set_profile_clock`），全程不改动仿真比特。`World2d` 与 `World3d` 均支持原地 `set_shape_material(shape, friction, restitution, rolling_resistance)`、`set_shape_tangent_speed(shape, speed)` 及 `set_joint_collide_connected(joint, enabled)`；注意零质量的动态刚体（未挂载实体形状或仅挂载零密度传感器且未调用 `set_body_mass_properties`）不会在重力下加速。
- **离线 1-ULP 失步定位、`BARYXREC`/`BARYXSTR` 与 `LiveInspectorServer`**：节点在 `DigestMode::ExactInternal` 分歧时，离线调用 `diff_world_state_2d(&a, &b)` / `diff_world_state_2d_f64(&a, &b)` / `diff_world_state_3d(&a, &b)`（或对 `BARYXREC` v1 / 流式 `BARYXSTR` v1 归档调用 `diff_recordings_2d`/`3d`），精确定位首个差异字段直至 `a_bits` / `b_bits`。实时调试可挂载非阻塞 `LiveInspectorServer::bind("127.0.0.1:9001")`（`capture_live_frame_3d` + `accept_pending()` + `broadcast_frame(&frame)`，基于双向二进制 `BARYXLI1` v1 协议）：`LiveInspectorSession::ingest_binary` 默认强制 `BinaryLimits::default()`（`160 MiB`），浏览器回放器施加 `4 MiB` 单消息上限（`MAX_LIVE_MESSAGE_BYTES`），而 `LiveInspectorServer` 将入站 WebSocket 控制帧限制在 `16 KiB`、单客户端出站队列限制在 `2 MiB`。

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
