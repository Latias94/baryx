fn main() {
    println!("cargo:rerun-if-changed=common");
    let mut build = cc::Build::new();
    for file in std::fs::read_to_string("common/sources.txt")
        .unwrap()
        .lines()
    {
        build.file(format!("common/{file}"));
    }
    build
        .file("common/tests.c")
        .std("c17")
        .flag_if_supported("-ffp-contract=off")
        .compile("compare_protocol");
    if !std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|env| env == "msvc") {
        println!("cargo:rustc-link-lib=m");
    }
}
