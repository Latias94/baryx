use super::*;
use baryx_foundation::{bvh::CollisionFilter, id::BodyId};

pub(super) const COMMAND_VERSION: u8 = 1;

pub(super) fn write_commands<T>(
    magic: &[u8; 4],
    commands: &[T],
    out: &mut Vec<u8>,
    mut write_command: impl FnMut(&mut BinaryWriter<'_>, &T) -> Result<(), PhysicsError>,
) -> Result<(), PhysicsError> {
    if commands.len() > MAX_COMMANDS_PER_FRAME {
        return Err(PhysicsError::CapacityExceeded);
    }
    let mut bytes = Vec::new();
    let mut writer = BinaryWriter::new(&mut bytes);
    writer.bytes(magic)?;
    writer.u8(COMMAND_VERSION)?;
    writer.u32(commands.len() as u32)?;
    for command in commands {
        write_command(&mut writer, command)?;
        if writer.len() > MAX_COMMAND_BYTES_PER_FRAME {
            return Err(PhysicsError::CapacityExceeded);
        }
    }
    *out = bytes;
    Ok(())
}

pub(super) fn read_commands<T>(
    magic: &[u8; 4],
    bytes: &[u8],
    max_bytes: usize,
    mut read_command: impl FnMut(&mut BinaryReader<'_>) -> Result<T, PhysicsError>,
) -> Result<Vec<T>, PhysicsError> {
    check_limit(BinaryLimitKind::CommandBytes, bytes.len(), max_bytes)?;
    let mut reader = BinaryReader::new(bytes);
    if reader.bytes(magic.len())? != magic {
        return Err(PhysicsError::BinaryMalformed);
    }
    if reader.u8()? != COMMAND_VERSION {
        return Err(PhysicsError::BinarySchema);
    }
    let count = reader.u32()? as usize;
    if count > MAX_COMMANDS_PER_FRAME {
        return Err(PhysicsError::CapacityExceeded);
    }
    if count > reader.remaining() {
        return Err(PhysicsError::BinaryMalformed);
    }
    let commands = read_items(&mut reader, count, &mut read_command)?;
    if reader.remaining() != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok(commands)
}

fn read_items<T>(
    reader: &mut BinaryReader<'_>,
    count: usize,
    mut read: impl FnMut(&mut BinaryReader<'_>) -> Result<T, PhysicsError>,
) -> Result<Vec<T>, PhysicsError> {
    let mut items = Vec::new();
    items
        .try_reserve(count)
        .map_err(|_| PhysicsError::CapacityExceeded)?;
    for _ in 0..count {
        items.push(read(reader)?);
    }
    Ok(items)
}

pub(super) fn write_creation<B, S>(
    writer: &mut BinaryWriter<'_>,
    body: &B,
    shapes: &[S],
    write_body: impl FnOnce(&mut BinaryWriter<'_>, &B) -> Result<(), PhysicsError>,
    mut write_shape: impl FnMut(&mut BinaryWriter<'_>, &S) -> Result<(), PhysicsError>,
) -> Result<(), PhysicsError> {
    if shapes.len() > MAX_SHAPES_PER_CREATE {
        return Err(PhysicsError::CapacityExceeded);
    }
    write_body(writer, body)?;
    writer.u16(shapes.len() as u16)?;
    for shape in shapes {
        write_shape(writer, shape)?;
    }
    Ok(())
}

pub(super) fn read_creation<B, S>(
    reader: &mut BinaryReader<'_>,
    read_body: impl FnOnce(&mut BinaryReader<'_>) -> Result<B, PhysicsError>,
    read_shape: impl FnMut(&mut BinaryReader<'_>) -> Result<S, PhysicsError>,
) -> Result<(B, Vec<S>), PhysicsError> {
    let body = read_body(reader)?;
    let count = reader.u16()? as usize;
    if count > MAX_SHAPES_PER_CREATE {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok((body, read_items(reader, count, read_shape)?))
}

pub(super) fn write_custom(
    writer: &mut BinaryWriter<'_>,
    tag: u32,
    payload: &[u8],
) -> Result<(), PhysicsError> {
    if payload.len() > MAX_CUSTOM_COMMAND_BYTES {
        return Err(PhysicsError::CapacityExceeded);
    }
    writer.u8(16)?;
    writer.u32(tag)?;
    writer.u32(payload.len() as u32)?;
    writer.bytes(payload)
}

pub(super) fn read_custom(reader: &mut BinaryReader<'_>) -> Result<(u32, Vec<u8>), PhysicsError> {
    let tag = reader.u32()?;
    let length = reader.u32()? as usize;
    if length > MAX_CUSTOM_COMMAND_BYTES {
        return Err(PhysicsError::CapacityExceeded);
    }
    Ok((tag, reader.bytes(length)?.to_vec()))
}

pub(super) fn write_vec<const N: usize>(
    writer: &mut BinaryWriter<'_>,
    values: [f32; N],
) -> Result<(), PhysicsError> {
    for value in values {
        writer.finite_f32(value)?;
    }
    Ok(())
}

pub(super) fn read_vec<const N: usize>(
    reader: &mut BinaryReader<'_>,
) -> Result<[f32; N], PhysicsError> {
    let mut values = [0.; N];
    for value in &mut values {
        *value = reader.finite_f32()?;
    }
    Ok(values)
}

pub(super) fn write_filter(
    writer: &mut BinaryWriter<'_>,
    filter: CollisionFilter,
) -> Result<(), PhysicsError> {
    writer.u32(filter.memberships)?;
    writer.u32(filter.filters)
}

pub(super) fn read_filter(reader: &mut BinaryReader<'_>) -> Result<CollisionFilter, PhysicsError> {
    Ok(CollisionFilter {
        memberships: reader.u32()?,
        filters: reader.u32()?,
    })
}

pub(super) fn write_flags(
    writer: &mut BinaryWriter<'_>,
    value: bool,
    extended: bool,
    extension_bit: u8,
) -> Result<(), PhysicsError> {
    writer.u8(u8::from(value) | if extended { extension_bit } else { 0 })
}

pub(super) fn read_flags(
    reader: &mut BinaryReader<'_>,
    extension_bit: u8,
) -> Result<(bool, bool), PhysicsError> {
    let flags = reader.u8()?;
    if flags & !(1 | extension_bit) != 0 {
        return Err(PhysicsError::BinaryMalformed);
    }
    Ok((flags & 1 != 0, flags & extension_bit != 0))
}

pub(super) fn write_joint_bodies(
    writer: &mut BinaryWriter<'_>,
    a: BodyId,
    b: BodyId,
) -> Result<(), PhysicsError> {
    write_body_id(writer, a)?;
    write_body_id(writer, b)
}

pub(super) fn read_joint_bodies(
    reader: &mut BinaryReader<'_>,
) -> Result<(BodyId, BodyId), PhysicsError> {
    Ok((read_body_id(reader)?, read_body_id(reader)?))
}

pub(super) fn write_body_motion(
    writer: &mut BinaryWriter<'_>,
    damping: [f32; 3],
    sleep: [bool; 2],
) -> Result<(), PhysicsError> {
    write_vec(writer, damping)?;
    write_bool(writer, sleep[0])?;
    write_bool(writer, sleep[1])
}

pub(super) fn read_body_motion(
    reader: &mut BinaryReader<'_>,
) -> Result<([f32; 3], [bool; 2]), PhysicsError> {
    Ok((read_vec(reader)?, [read_bool(reader)?, read_bool(reader)?]))
}
