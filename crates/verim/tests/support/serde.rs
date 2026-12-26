//! A stack-only format for checking tuple lengths, field order and floating-point bits.
use serde::de::{DeserializeOwned, DeserializeSeed, SeqAccess, Visitor, value::Error};
use serde::ser::{Impossible, SerializeTuple};
use serde::{Deserializer, Serialize, Serializer};
use verim::math::*;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Token {
    Tuple(usize),
    Single(u32),
    Double(u64),
}
struct Tape {
    tokens: [Token; 21],
    len: usize,
    pos: usize,
}
impl Tape {
    fn push(&mut self, t: Token) {
        self.tokens[self.len] = t;
        self.len += 1;
    }
}
macro_rules! unsupported {
    ($($name:ident($($arg:ty),*) -> $ret:ty;)*) => {$(
        fn $name(self,$(_: $arg),*) -> Result<$ret,Error> {unreachable!()}
    )*};
}
impl Serializer for &mut Tape {
    type Ok = ();
    type Error = Error;
    type SerializeTuple = Self;
    type SerializeSeq = Impossible<(), Error>;
    type SerializeTupleStruct = Impossible<(), Error>;
    type SerializeTupleVariant = Impossible<(), Error>;
    type SerializeMap = Impossible<(), Error>;
    type SerializeStruct = Impossible<(), Error>;
    type SerializeStructVariant = Impossible<(), Error>;
    fn serialize_f32(self, x: f32) -> Result<(), Error> {
        self.push(Token::Single(x.to_bits()));
        Ok(())
    }
    fn serialize_f64(self, x: f64) -> Result<(), Error> {
        self.push(Token::Double(x.to_bits()));
        Ok(())
    }
    fn serialize_tuple(self, n: usize) -> Result<Self, Error> {
        self.push(Token::Tuple(n));
        Ok(self)
    }
    fn collect_str<T: core::fmt::Display + ?Sized>(self, _: &T) -> Result<(), Error> {
        unreachable!()
    }
    unsupported! {
        serialize_i8(i8) -> ();
        serialize_i16(i16) -> ();
        serialize_i32(i32) -> ();
        serialize_i64(i64) -> ();
        serialize_u8(u8) -> ();
        serialize_u16(u16) -> ();
        serialize_u32(u32) -> ();
        serialize_u64(u64) -> ();
        serialize_bool(bool) -> ();
        serialize_char(char) -> ();
        serialize_str(&str) -> ();
        serialize_bytes(&[u8]) -> ();
        serialize_none() -> ();
        serialize_unit() -> ();
        serialize_unit_struct(&'static str) -> ();
        serialize_unit_variant(&'static str,u32,&'static str) -> ();
        serialize_seq(Option<usize>) -> Self::SerializeSeq;
        serialize_map(Option<usize>) -> Self::SerializeMap;
        serialize_tuple_struct(&'static str,usize) -> Self::SerializeTupleStruct;
        serialize_struct(&'static str,usize) -> Self::SerializeStruct;
        serialize_tuple_variant(&'static str,u32,&'static str,usize) -> Self::SerializeTupleVariant;
        serialize_struct_variant(&'static str,u32,&'static str,usize) -> Self::SerializeStructVariant;
    }
    fn serialize_some<T: Serialize + ?Sized>(self, _: &T) -> Result<(), Error> {
        unreachable!()
    }
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        _: &T,
    ) -> Result<(), Error> {
        unreachable!()
    }
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        _: &'static str,
        _: &T,
    ) -> Result<(), Error> {
        unreachable!()
    }
}
impl SerializeTuple for &mut Tape {
    type Ok = ();
    type Error = Error;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, x: &T) -> Result<(), Error> {
        x.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Error> {
        Ok(())
    }
}
impl<'de> SeqAccess<'de> for &mut Tape {
    type Error = Error;
    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Error> {
        if self.pos == self.len {
            return Ok(None);
        }
        seed.deserialize(&mut **self).map(Some)
    }
}
impl<'de> Deserializer<'de> for &mut Tape {
    type Error = Error;
    fn deserialize_tuple<V: Visitor<'de>>(self, n: usize, v: V) -> Result<V::Value, Error> {
        assert_eq!(self.tokens[self.pos], Token::Tuple(n));
        self.pos += 1;
        v.visit_seq(self)
    }
    fn deserialize_any<V: Visitor<'de>>(self, v: V) -> Result<V::Value, Error> {
        self.pos += 1;
        match self.tokens[self.pos - 1] {
            Token::Single(x) => v.visit_f32(f32::from_bits(x)),
            Token::Double(x) => v.visit_f64(f64::from_bits(x)),
            Token::Tuple(_) => unreachable!(),
        }
    }
    serde::forward_to_deserialize_any! {bool i8 i16 i32 i64 u8 u16 u32 u64 f32 f64 char str string bytes byte_buf option unit unit_struct newtype_struct seq tuple_struct map struct enum identifier ignored_any}
}
fn roundtrip<T: Serialize + DeserializeOwned + PartialEq + core::fmt::Debug>(value: T) -> Tape {
    let mut tape = Tape {
        tokens: [Token::Tuple(0); 21],
        len: 0,
        pos: 0,
    };
    core::hint::black_box(&value).serialize(&mut tape).unwrap();
    let decoded = T::deserialize(core::hint::black_box(&mut tape)).unwrap();
    assert_eq!(decoded, value);
    assert_eq!(tape.pos, tape.len);
    tape
}
pub fn check() {
    use Token::*;
    // Nested values exercise all component vector, rotation and quaternion types.
    roundtrip(Mat2::IDENTITY);
    roundtrip(Mat3::IDENTITY);
    roundtrip(Mat4::IDENTITY);
    roundtrip(DMat3::IDENTITY);
    roundtrip(DMat4::IDENTITY);
    roundtrip(DQuat::IDENTITY);
    roundtrip(Transform2::IDENTITY);
    roundtrip(Transform3::IDENTITY);
    roundtrip(WorldTransform3F64::IDENTITY);
    roundtrip(Aabb2::EMPTY);
    roundtrip(Aabb3::EMPTY);
    roundtrip(SymMat2 {
        xx: 1.,
        xy: 2.,
        yy: 3.,
    });
    let sym = roundtrip(SymMat3 {
        xx: 1.,
        yy: 2.,
        zz: 3.,
        xy: 4.,
        xz: 5.,
        yz: 6.,
    });
    assert_eq!(
        sym.tokens[1..7],
        [1_f32, 2., 3., 4., 5., 6.].map(|x| Single(x.to_bits()))
    );
    let x = 1e7 + 0.000_000_01;
    let pose = roundtrip(WorldTransform2F64 {
        p: DVec2 { x, y: -0. },
        q: Rot2 { cos: 0., sin: 1. },
    });
    assert_eq!(
        pose.tokens[..7],
        [
            Tuple(2),
            Tuple(2),
            Double(x.to_bits()),
            Double((-0_f64).to_bits()),
            Tuple(2),
            Single(0),
            Single(1_f32.to_bits())
        ]
    );
}
