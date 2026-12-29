use super::*;

impl<P: WorldPos3 + 'static> SoftBodyController3d<P> {
    /// Teleports a particle to a fixed world-space pin, clears its velocity, and wakes the soft body.
    pub fn set_particle_pin(&mut self, i: usize, position: P) -> Result {
        self.transaction(|this| {
            require(i < this.frame.active_particles)?;
            let p = this.frame.world_to_local(position);
            finite(p.is_finite())?;
            this.frame.pins[i] = Pin::Fixed(p);
            this.frame.x[i] = p;
            this.frame.velocity[i] = Vec3::ZERO;
            this.frame.wake();
            this.frame.validate()?;
            if this.asset.weights.get(i) == Some(&0.) {
                this.frame.manual_pins[i / 32] |= 1 << (i % 32);
            }
            Ok(())
        })
    }

    /// Releases either pin type and wakes the soft body.
    /// Initially pinned vertices inherit the asset's default particle inverse mass.
    pub fn clear_particle_pin(&mut self, i: usize) -> Result {
        self.pin(i, Pin::Free)
    }

    /// Connects a vertex to a rigid local anchor and wakes the soft body.
    /// Body liveness is checked at the next solve.
    /// Place the vertex near the anchor first to avoid a large initial impulse.
    pub fn attach_particle_to_body(
        &mut self,
        i: usize,
        body: BodyId,
        local_anchor: Vec3,
    ) -> Result {
        finite(local_anchor.is_finite())?;
        require(self.config.enable_rigid_coupling && crate::state::valid_pin_body(body))?;
        self.pin(i, Pin::Body(body, local_anchor.flush_subnormal()))
    }

    fn pin(&mut self, i: usize, pin: Pin) -> Result {
        require(i < self.frame.active_particles)?;
        if self.asset.weights.get(i) == Some(&0.) {
            self.frame.manual_pins[i / 32] &= !(1 << (i % 32));
        }
        self.frame.pins[i] = pin;
        self.frame.wake();
        Ok(())
    }

    /// Publishes an asset-space bone palette in this controller's current frame.
    /// Authored fixed vertices follow the interpolated skin targets. Released
    /// vertices, body attachments and explicit fixed pins retain their modes.
    /// Collider history is preserved across successive matching bindings.
    pub fn apply_skeleton_binding(&mut self, binding: &crate::SkeletonBinding3d) -> Result {
        require(
            binding.is_initialized()
                && binding.skinned_targets().len() == self.asset.particle_count(),
        )?;
        if binding.local_colliders().len() > self.frame.max_local_colliders {
            return Err(baryx_3d::PhysicsError::CapacityExceeded);
        }
        for c in binding.local_colliders() {
            self.collider_to_sim(c.shape)?;
        }
        let n = self.asset.particle_count();
        let mut points = core::mem::take(&mut self.positions);
        for (dst, &p) in points.iter_mut().zip(binding.skinned_targets()) {
            let offset = if self.frame.local_frame_active {
                self.frame.ref_rot.rotate(p)
            } else {
                self.frame.initial_rot.rotate(p) - self.frame.recenter_offset
            };
            *dst = self.frame.origin.add_f32(offset);
        }
        let result = self.apply_skinned_targets_atomic(
            &points[..n],
            &[],
            true,
            Some(SkinTargetLayout3d::VertexOrder),
            true,
        );
        self.positions = points;
        result?;
        self.set_local_colliders(binding.local_colliders())
    }

    /// Updates animated world-space skinned targets and outward normals for `SkinnedConstraint3d`,
    /// `AnimDrive` ([`crate::VertexWeightMap3d::anim_drive_stiffness`]), and [`SoftBodyLod3d`].
    ///
    /// Constraint order takes precedence when both lengths match.
    /// Atomically validates ALL incoming targets and normals before mutating live state, and keeps
    /// skinned-row and full-mesh animation target buffers synchronized across mixed calls.
    pub fn set_skinned_targets(&mut self, targets: &[P], normals: &[Vec3]) -> Result {
        self.apply_skinned_targets_atomic(targets, normals, true, None, false)
    }

    /// Sets world-space targets and optional normals in the same explicit layout.
    pub fn set_skinned_targets_with_layout(
        &mut self,
        targets: &[P],
        normals: Option<&[Vec3]>,
        layout: SkinTargetLayout3d,
    ) -> Result {
        if let Some(values) = normals {
            require(values.len() == targets.len())?;
        }
        self.apply_skinned_targets_atomic(
            targets,
            normals.unwrap_or_default(),
            true,
            Some(layout),
            false,
        )
    }

    /// Updates animated world-space skinned targets and outward normals for linear `prev -> curr`
    /// substep interpolation across the next tick.
    ///
    /// `targets` may match either `asset.skinned_constraints().len()` (indexed by skinned row) or
    /// `asset.particle_count()` (indexed by vertex ID). `normals` may match the same length, or be
    /// empty to derive averaged normals from `SkinnedConstraint3d::normal_face_indices` when
    /// `targets` supplies all mesh vertices.
    pub fn update_skinned_targets(&mut self, targets: &[P], normals: &[Vec3]) -> Result {
        require(!self.asset.skinned.is_empty())?;
        self.apply_skinned_targets_atomic(targets, normals, false, None, false)
    }

    fn apply_skinned_targets_atomic(
        &mut self,
        targets: &[P],
        normals: &[Vec3],
        populate_full_anim: bool,
        layout: Option<SkinTargetLayout3d>,
        skeleton_bound: bool,
    ) -> Result {
        self.transaction(|this| {
            let skin_n = this.asset.skinned.len();
            let part_n = this.asset.particle_count();
            let by_row = layout != Some(SkinTargetLayout3d::VertexOrder)
                && skin_n > 0
                && targets.len() == skin_n;
            let by_vertex =
                layout != Some(SkinTargetLayout3d::ConstraintOrder) && targets.len() == part_n;
            require(by_row || by_vertex)?;
            let normals_empty = normals.is_empty();
            let normals_by_row = layout != Some(SkinTargetLayout3d::VertexOrder)
                && skin_n > 0
                && normals.len() == skin_n;
            let normals_by_vertex = normals.len() == part_n;
            require(normals_empty || normals_by_row || normals_by_vertex)?;
            if skin_n == 0 {
                require(by_vertex && (normals_empty || normals_by_vertex))?;
            }

            // A complete row set is a permutation of the mesh. Use its inverse for
            // both derived face normals and the LOD/AnimDrive vertex buffer.
            let full = targets.len() == part_n;

            let source = |i: usize| {
                if by_row {
                    this.asset.skinned_row(i).unwrap_or(i)
                } else {
                    i
                }
            };
            // Pre-validate EVERY incoming target and normal before mutating ANY live state.
            for &t in targets {
                let local = this.frame.world_to_local(t);
                finite(
                    t.to_dvec3().is_finite()
                        && local.is_finite()
                        && this.frame.origin.add_f32(local).to_dvec3().is_finite(),
                )?;
            }
            for &n in normals {
                finite(n.is_finite())?;
            }

            let lod_pending = this.frame.lod_tick_accum > 0;
            let mut moved = false;

            if skin_n > 0 {
                let was_init = this.frame.skinned_initialized;
                if !was_init {
                    moved = true;
                }
                for k in 0..skin_n {
                    let src_idx = if by_row {
                        k
                    } else {
                        this.asset.skinned[k].vertex
                    };
                    let local = this.frame.world_to_local(targets[src_idx]);
                    if was_init {
                        if !lod_pending {
                            let prev = this.frame.skinned_curr[k];
                            this.frame.skinned_prev[k] = prev;
                        }
                        if this.frame.skinned_prev[k] != local {
                            moved = true;
                        }
                    } else {
                        this.frame.skinned_prev[k] = local;
                    }
                    this.frame.skinned_curr[k] = local;

                    let n = if !normals_empty {
                        let n_idx = if normals_by_row {
                            k
                        } else {
                            this.asset.skinned[k].vertex
                        };
                        let raw = normals[n_idx].normalize_or_zero();
                        if this.frame.local_frame_active {
                            this.frame.ref_rot.inv_rotate(raw)
                        } else {
                            raw
                        }
                    } else if full && this.asset.skinned[k].normal_face_count > 0 {
                        let row = this.asset.skinned[k];
                        let mut sum = Vec3::ZERO;
                        for &fi in &row.normal_face_indices[..row.normal_face_count as usize] {
                            let face = fi as usize;
                            if is_bit_set(&this.frame.torn_faces, face) {
                                continue;
                            }
                            let [a, b, c] = this.asset.faces[face];
                            let p0 = this.frame.world_to_local(targets[source(a)]);
                            let p1 = this.frame.world_to_local(targets[source(b)]);
                            let p2 = this.frame.world_to_local(targets[source(c)]);
                            sum += (p1 - p0).cross(p2 - p0).normalize_or_zero();
                        }
                        sum.normalize_or_zero()
                    } else {
                        Vec3::ZERO
                    };
                    this.frame.skinned_normals[k] = n.flush_subnormal();
                }
                this.frame.skinned_initialized = true;
                this.frame.skinned_has_prev = was_init;
            }

            // Keep full-mesh animation target buffer synchronized with skinned rows.
            if full && (populate_full_anim || this.frame.anim_targets_active) {
                if populate_full_anim {
                    moved |= this.frame.skeleton_bound != skeleton_bound;
                    this.frame.skeleton_bound = skeleton_bound;
                }
                let was_init = this.frame.anim_targets_active;
                if !was_init {
                    moved = true;
                }
                for i in 0..part_n {
                    let local = this.frame.world_to_local(targets[source(i)]);
                    if was_init {
                        if !lod_pending {
                            let prev = this.frame.anim_targets_curr[i];
                            this.frame.anim_targets_prev[i] = prev;
                        }
                        if this.frame.anim_targets_prev[i] != local {
                            moved = true;
                        }
                    } else {
                        this.frame.anim_targets_prev[i] = local;
                    }
                    this.frame.anim_targets_curr[i] = local;
                }
                this.frame.anim_targets_active = true;
                this.frame.anim_targets_has_prev = was_init;
            } else if by_row && this.frame.anim_targets_active {
                // Sync updated skinned rows into the active full-mesh animation buffer so
                // AnimDrive never reads stale targets when callers switch from full to row updates.
                if !lod_pending {
                    this.frame
                        .anim_targets_prev
                        .copy_from_slice(&this.frame.anim_targets_curr);
                }
                for k in 0..skin_n {
                    let vi = this.asset.skinned[k].vertex;
                    let local = this.frame.skinned_curr[k];
                    if this.frame.anim_targets_prev[vi] != local {
                        moved = true;
                    }
                    this.frame.anim_targets_curr[vi] = local;
                }
                this.frame.anim_targets_has_prev = true;
            }

            if moved {
                this.frame.wake();
            }
            this.frame.validate()?;
            Ok(())
        })
    }

    /// Sets a global multiplier (`>= 0.0`, default `1.0`) applied to every
    /// [`crate::SkinnedConstraint3d::max_distance`]. Setting `0.0` hard-skins all constrained vertices.
    pub fn set_skinned_max_distance_multiplier(&mut self, scale: f32) -> Result {
        let scale = flush_subnormal_f32(scale);
        finite(scale.is_finite())?;
        require(scale >= 0.0)?;
        if self.frame.skinned_scale != scale {
            self.frame.skinned_scale = scale;
            self.frame.wake();
        }
        Ok(())
    }
}
