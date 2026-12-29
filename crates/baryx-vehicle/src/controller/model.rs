//! Typed registration and driver commands. Only the wheel solver sees the common descriptor.
use super::*;

pub trait DriveTrainModel: Sized {
    type Input;
    fn into_parts(self) -> Result<(Kind, VehicleDesc3d, Controls)>;
    fn from_binding(binding: &Binding) -> Result<Arc<Self>>;
    fn command(&self, input: Self::Input) -> Drive<'_>;
}

pub trait StoredCommand: DriveTrainModel {
    fn input(controls: Controls) -> Result<Self::Input>;
    fn store(controls: &mut Controls, input: Self::Input) -> Result;
}

impl DriveTrainModel for VehicleDesc3d {
    type Input = VehicleInput;
    fn into_parts(self) -> Result<(Kind, VehicleDesc3d, Controls)> {
        Ok((Kind::Car, self, Controls::Car))
    }
    fn from_binding(binding: &Binding) -> Result<Arc<Self>> {
        require(matches!(binding.kind, Kind::Car))?;
        Ok(binding.desc.clone())
    }
    fn command(&self, input: VehicleInput) -> Drive<'_> {
        Drive::Car(input)
    }
}

impl DriveTrainModel for MotorcycleDesc3d {
    type Input = MotorcycleInput3d;
    fn into_parts(self) -> Result<(Kind, VehicleDesc3d, Controls)> {
        let wheels = self.vehicle()?;
        Ok((
            Kind::Motorcycle(Arc::new(self)),
            wheels,
            Controls::Motorcycle(Default::default(), Default::default()),
        ))
    }
    fn from_binding(binding: &Binding) -> Result<Arc<Self>> {
        match &binding.kind {
            Kind::Motorcycle(desc) => Ok(desc.clone()),
            _ => Err(PhysicsError::InvalidParameter),
        }
    }
    fn command(&self, input: Self::Input) -> Drive<'_> {
        Drive::Motorcycle(self, input)
    }
}
impl StoredCommand for MotorcycleDesc3d {
    fn input(controls: Controls) -> Result<Self::Input> {
        match controls {
            Controls::Motorcycle(input, ..) => Ok(input),
            _ => Err(PhysicsError::InvalidParameter),
        }
    }
    fn store(controls: &mut Controls, value: Self::Input) -> Result {
        let Controls::Motorcycle(input, ..) = controls else {
            return Err(PhysicsError::InvalidParameter);
        };
        let value = value.canonical();
        value.validate()?;
        *input = value;
        Ok(())
    }
}

impl DriveTrainModel for TrackedVehicleDesc3d {
    type Input = TrackedVehicleInput3d;
    fn into_parts(self) -> Result<(Kind, VehicleDesc3d, Controls)> {
        let wheels = self.vehicle()?;
        Ok((
            Kind::Tracked(Arc::new(self)),
            wheels,
            Controls::Tracked(Default::default()),
        ))
    }
    fn from_binding(binding: &Binding) -> Result<Arc<Self>> {
        match &binding.kind {
            Kind::Tracked(desc) => Ok(desc.clone()),
            _ => Err(PhysicsError::InvalidParameter),
        }
    }
    fn command(&self, input: Self::Input) -> Drive<'_> {
        Drive::Tracked(self, input)
    }
}
impl StoredCommand for TrackedVehicleDesc3d {
    fn input(controls: Controls) -> Result<Self::Input> {
        match controls {
            Controls::Tracked(input, ..) => Ok(input),
            _ => Err(PhysicsError::InvalidParameter),
        }
    }
    fn store(controls: &mut Controls, value: Self::Input) -> Result {
        let Controls::Tracked(input, ..) = controls else {
            return Err(PhysicsError::InvalidParameter);
        };
        let value = value.canonical();
        value.validate()?;
        *input = value;
        Ok(())
    }
}
#[derive(Clone, Copy)]
pub enum Drive<'a> {
    Car(VehicleInput),
    Motorcycle(&'a MotorcycleDesc3d, MotorcycleInput3d),
    Tracked(&'a TrackedVehicleDesc3d, TrackedVehicleInput3d),
}

impl Drive<'_> {
    pub(super) fn validated(self, desc: &VehicleDesc3d, input: VehicleInput) -> Result<Self> {
        Ok(match self {
            Drive::Car(_) => {
                input.validate(&desc.transmission)?;
                Drive::Car(input)
            }
            Drive::Motorcycle(desc, input) => {
                let input = input.canonical();
                input.validate()?;
                Drive::Motorcycle(desc, input)
            }
            Drive::Tracked(desc, input) => {
                let input = input.canonical();
                input.validate()?;
                Drive::Tracked(desc, input)
            }
        })
    }

    // Cars require both contact epochs before applying engine torque. Bikes and
    // tracks advance their axes now, before the balance and tread probes.
    pub(super) fn begin<P: WorldPos3>(
        self,
        desc: &VehicleDesc3d,
        drivetrain: &mut Drivetrain,
        frame: &mut Frame<P>,
    ) -> Result<(Option<VehicleInput>, [f32; 2], bool)> {
        let dt = frame.drive.dt;
        let mut car_input = None;
        let (grip, active) = match self {
            Drive::Car(mut input) => {
                if desc.transmission.auto_reverse && input.gear.is_none() && input.throttle != 0. {
                    input.gear = Some(if input.throttle < 0. {
                        crate::Gear::Reverse
                    } else {
                        crate::Gear::Forward(1)
                    });
                    input.throttle = abs_f32(input.throttle);
                }
                car_input = Some(input);
                for (&d, w) in desc.wheels.iter().zip(&mut frame.wheels) {
                    w.steer_angle = patch::steer(d, desc.steering, input.steer);
                }
                ([1., 1.], input.throttle > 0.)
            }
            Drive::Motorcycle(bike, input) => {
                bike.drive(drivetrain, frame, input, dt)?;
                ([1., 1.], input.throttle > 0.)
            }
            Drive::Tracked(tracks, input) => {
                tracks.drive(drivetrain, frame, input, dt)?;
                let turn = abs_f32(input.left_drive - input.right_drive);
                let lateral = tracks.lateral_grip / (1. + 0.18 * turn * turn);
                (
                    [tracks.longitudinal_grip, lateral],
                    input.left_drive != 0. || input.right_drive != 0.,
                )
            }
        };
        frame.drive.drive_active = active as u8 as f32;
        Ok((car_input, grip, active))
    }
}
