use super::*;

impl<Pos: WorldPos2> storage::World2d<Pos> {
    /// Replace targets, offsets, motor budgets and compliance on an existing joint.
    /// The kind, endpoints and collision policy must match.
    pub fn set_joint_parameters(&mut self, id: JointId, joint: JointDesc2d) -> Res {
        self.edit_joint(id, joint, true, true)
    }
    /// Update frequency in Hz and dimensionless damping ratio.
    pub fn set_joint_softness(&mut self, id: JointId, hertz: f32, damping_ratio: f32) -> Res {
        let mut d = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        d.hertz = hertz;
        d.damping_ratio = damping_ratio;
        self.set_joint_parameters(id, d)
    }
    /// Configures or clears a unified damped [`crate::joint::JointSpring2d`] on a live
    /// `Revolute`, `Prismatic`, or `Distance` joint without altering its limits or motor.
    pub fn set_joint_spring(
        &mut self,
        id: JointId,
        spring: Option<crate::joint::JointSpring2d>,
    ) -> Res {
        let old = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        let is_distance = match old.kind {
            JointKind2d::Revolute { .. } | JointKind2d::Prismatic { .. } => false,
            JointKind2d::Distance { .. } => true,
            _ => return Err(PhysicsError::InvalidParameter),
        };
        if let Some(sp) = spring {
            sp.validate(is_distance)?;
        }
        let j = &mut self.joints[id.index as usize];
        j.spring = spring;
        j.spring_impulse = 0.0;
        self.wake_body_internal(old.body_a.index as usize);
        self.wake_body_internal(old.body_b.index as usize);
        self.joints_dirty = true;
        Ok(())
    }

    /// Returns the unified [`crate::joint::JointSpring2d`] configured on `id`, if any.
    pub fn joint_spring(&self, id: JointId) -> Option<crate::joint::JointSpring2d> {
        if !self.joint_ids.is_valid(id.index, id.generation) {
            return None;
        }
        self.joints
            .get(id.index as usize)
            .filter(|j| j.alive)
            .and_then(|j| j.spring)
    }

    /// Updates the target angle (rad), translation (m), or length (m) of an active
    /// [`crate::joint::JointSpring2d`] on `id`, preserving its warm-start impulse.
    pub fn set_joint_spring_target(&mut self, id: JointId, target: f32) -> Res {
        let old = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        let is_distance = matches!(old.kind, JointKind2d::Distance { .. });
        let mut sp = self.joints[id.index as usize]
            .spring
            .ok_or(PhysicsError::InvalidParameter)?;
        sp.target = target;
        sp.validate(is_distance)?;
        self.joints[id.index as usize].spring = Some(sp);
        self.wake_body_internal(old.body_a.index as usize);
        self.wake_body_internal(old.body_b.index as usize);
        Ok(())
    }

    /// Updates the optional maximum force/torque cap of an active [`crate::joint::JointSpring2d`].
    pub fn set_joint_spring_limits(&mut self, id: JointId, max_effort: Option<f32>) -> Res {
        let old = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        let is_distance = matches!(old.kind, JointKind2d::Distance { .. });
        let mut sp = self.joints[id.index as usize]
            .spring
            .ok_or(PhysicsError::InvalidParameter)?;
        sp.max_effort = max_effort;
        sp.validate(is_distance)?;
        self.joints[id.index as usize].spring = Some(sp);
        self.wake_body_internal(old.body_a.index as usize);
        self.wake_body_internal(old.body_b.index as usize);
        Ok(())
    }

    /// Sets passive hinge friction in N*m. A powered motor takes precedence.
    pub fn set_joint_max_friction_torque(&mut self, id: JointId, torque: f32) -> Res {
        let mut d = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        let JointKind2d::Revolute {
            max_friction_torque,
            ..
        } = &mut d.kind
        else {
            return Err(PhysicsError::InvalidParameter);
        };
        if !torque.is_finite() {
            return Err(PhysicsError::NonFinite);
        }
        if torque < 0. {
            return Err(PhysicsError::InvalidParameter);
        }
        let torque = flush_subnormal_f32(torque);
        if *max_friction_torque == torque {
            return Ok(());
        }
        *max_friction_torque = torque;
        // The same edit path clears the shared impulse on every motor mode switch.
        self.edit_joint(id, d, true, false)
    }

    /// Set a hinge, slider, or wheel motor. Pass None to disable it.
    pub fn set_joint_drive(&mut self, id: JointId, drive: Option<JointDrive2d>) -> Res {
        let mut d = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        match &mut d.kind {
            JointKind2d::Revolute {
                enable_motor,
                motor_speed,
                max_motor_torque: budget,
                ..
            }
            | JointKind2d::Prismatic {
                enable_motor,
                motor_speed,
                max_motor_force: budget,
                ..
            }
            | JointKind2d::Wheel {
                enable_motor,
                motor_speed,
                max_motor_torque: budget,
                ..
            } => {
                *enable_motor = drive.is_some();
                if let Some(v) = drive {
                    *motor_speed = v.speed;
                    *budget = v.max_effort;
                }
            }
            _ => return Err(PhysicsError::InvalidParameter),
        }
        self.edit_joint(id, d, true, false)
    }
    /// Update distance bounds or optional hinge/slider/wheel limits. Equal distance bounds set a rest length.
    pub fn set_joint_limits(&mut self, id: JointId, limits: Option<(f32, f32)>) -> Res {
        let mut d = *self.joint_desc(id).ok_or(PhysicsError::InvalidHandle)?;
        match &mut d.kind {
            JointKind2d::Revolute {
                enable_limit,
                lower_angle: l,
                upper_angle: u,
                ..
            }
            | JointKind2d::Prismatic {
                enable_limit,
                lower_translation: l,
                upper_translation: u,
                ..
            }
            | JointKind2d::Wheel {
                enable_limit,
                lower_translation: l,
                upper_translation: u,
                ..
            } => {
                *enable_limit = limits.is_some();
                if let Some(pair) = limits {
                    (*l, *u) = pair;
                }
            }
            JointKind2d::Distance {
                length,
                min_length,
                max_length,
                ..
            } => {
                (*min_length, *max_length) = limits.ok_or(PhysicsError::InvalidParameter)?;
                if min_length == max_length {
                    *length = *min_length;
                }
            }
            _ => return Err(PhysicsError::InvalidParameter),
        }
        self.edit_joint(id, d, false, true)
    }
}

#[test]
fn hinge_edits_clear_shared_impulses_only_on_change() {
    let mut w = World2d::try_with_config(Vec2::ZERO, SolverConfig::default()).unwrap();
    let a = w.create_body(BodyDesc2d::static_at(Vec2::ZERO)).unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    w.attach_shape(
        b,
        ShapeDesc2d::new(Shape2d::Circle(
            baryx_geom2d::Circle2d::try_new(1.).unwrap(),
        )),
    )
    .unwrap();
    let desc = JointDesc2d::revolute(a, b, Vec2::ZERO, Vec2::ZERO);
    let id = w.create_joint(desc).unwrap();
    for (value, error) in [
        (-1.0e-30, PhysicsError::InvalidParameter),
        (-1., PhysicsError::InvalidParameter),
        (f32::INFINITY, PhysicsError::NonFinite),
        (f32::NAN, PhysicsError::NonFinite),
    ] {
        assert_eq!(w.set_joint_max_friction_torque(id, value), Err(error));
        assert_eq!(
            w.create_joint(desc.with_max_friction_torque(value)),
            Err(error)
        );
    }
    w.set_body_sleeping(b, true).unwrap();
    for value in [-0., 1.0e-30] {
        w.set_joint_max_friction_torque(id, value).unwrap();
        assert_eq!(w.is_body_awake(b), Some(false));
    }
    w.set_joint_max_friction_torque(id, 1.).unwrap();
    assert_eq!(w.is_body_awake(b), Some(true));
    w.set_body_angular_velocity(b, 3.).unwrap();
    let dt = 1. / 60.;
    w.step(dt).unwrap();
    let passive = w.joint_warm_start(id).unwrap();
    assert!(passive.motor < 0.);
    w.set_joint_max_friction_torque(id, 1.).unwrap();
    assert_eq!(w.joint_warm_start(id), Some(passive));
    for (drive, sign) in [
        (
            Some(JointDrive2d {
                speed: 5.,
                max_effort: 2.,
            }),
            1.,
        ),
        (None, -1.),
        (
            Some(JointDrive2d {
                speed: 5.,
                max_effort: 0.,
            }),
            -1.,
        ),
    ] {
        w.set_joint_drive(id, drive).unwrap();
        assert_eq!(w.joint_warm_start(id).unwrap().motor, 0.);
        w.step(dt).unwrap();
        assert!(w.joint_warm_start(id).unwrap().motor * sign > 0.);
    }
    w.set_joint_max_friction_torque(id, 0.).unwrap();
    assert_eq!(w.joint_warm_start(id).unwrap().motor, 0.);
    let weld = w
        .create_joint(JointDesc2d::weld(a, b, Vec2::ZERO, Vec2::ZERO))
        .unwrap();
    assert_eq!(
        w.set_joint_max_friction_torque(weld, 1.),
        Err(PhysicsError::InvalidParameter)
    );
}

#[test]
fn automatic_sleep_preserves_quiet_time_until_wake() {
    let dt = 1. / 60.;
    let mut w = World2d::try_with_config(
        Vec2::ZERO,
        SolverConfig {
            sleep_time_threshold: 1.5 * dt,
            ..Default::default()
        },
    )
    .unwrap();
    let b = w.create_body(BodyDesc2d::dynamic_at(Vec2::ZERO)).unwrap();
    for _ in 0..3 {
        w.step(dt).unwrap();
    }
    assert_eq!(w.is_body_awake(b), Some(false));
    assert_eq!(w.body_sleep_time(b), Some(2. * dt));
    assert_eq!(w.bodies[b.index as usize].sleep_drift, [Vec2::ZERO; 2]);
    w.set_body_sleeping(b, false).unwrap();
    assert_eq!(w.body_sleep_time(b), Some(0.));
}
