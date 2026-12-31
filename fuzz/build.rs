// The shared recording source gates each codec on its facade dimension.
// Both engines are unconditional dependencies of this isolated harness.
fn main() {
    println!(r#"cargo::rustc-check-cfg=cfg(feature, values("2d", "3d", "std", "f64-world"))"#);
    println!(r#"cargo::rustc-cfg=feature="2d""#);
    println!(r#"cargo::rustc-cfg=feature="3d""#);
}
