fn main() {
    println!("cargo:rerun-if-changed=common/protocol.h");
    println!("cargo:rerun-if-changed=common/protocol.c");
    cc::Build::new()
        .file("common/protocol.c")
        .std("c17")
        .flag_if_supported("-ffp-contract=off")
        .compile("compare_protocol");
    if !std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|env| env == "msvc") {
        println!("cargo:rustc-link-lib=m");
    }
}
