use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let kernels_dir = env::var_os("HALO_KERNELS_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.parent().expect("repository root").join("kernels"));
    let rocm_lib = env::var("HALO_ROCM_LIB").unwrap_or_else(|_| {
        "/usr/local/lib/python3.12/dist-packages/_rocm_sdk_devel/lib".to_owned()
    });

    println!("cargo:rerun-if-changed={}", kernels_dir.join("libhalo_breeze.a").display());
    println!("cargo:rerun-if-env-changed=HALO_KERNELS_DIR");
    println!("cargo:rerun-if-env-changed=HALO_ROCM_LIB");
    println!("cargo:rustc-link-search=native={}", kernels_dir.display());
    println!("cargo:rustc-link-search=native={rocm_lib}");
    println!("cargo:rustc-link-lib=static=halo_breeze");
    println!("cargo:rustc-link-lib=dylib=hipblaslt");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=z");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
