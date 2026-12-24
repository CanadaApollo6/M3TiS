use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let cxx = env::var("CXX").unwrap_or_else(|_| "g++".to_string());
    let build_unit = |rel_src: &str, obj_name: &str, lib_name: &str, extra: &[&str]| {
        let src = root.join(rel_src);
        let obj = out_dir.join(obj_name);
        let lib = out_dir.join(format!("lib{lib_name}.a"));
        println!("cargo:rerun-if-changed={}", src.display());

        let status = Command::new(&cxx)
            .args([
                "-O3",
                "-std=c++20",
                "-march=native",
                "-mavx2",
                "-mfma",
                "-mf16c",
                "-fno-math-errno",
                "-fno-exceptions",
                "-fno-rtti",
                "-pthread",
            ])
            .args(extra)
            .args([
                "-c",
                src.to_str().unwrap(),
                "-o",
                obj.to_str().unwrap(),
            ])
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke C++ compiler ({cxx}): {e}"));
        assert!(status.success(), "C++ compilation failed for {}", src.display());

        let ar_status = Command::new("ar")
            .args(["rcs", lib.to_str().unwrap(), obj.to_str().unwrap()])
            .status()
            .expect("failed to invoke ar");
        assert!(ar_status.success(), "ar failed building {}", lib.display());
        println!("cargo:rustc-link-lib=static={lib_name}");
    };

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rerun-if-changed={}", root.join("kernels/cpu_pool.h").display());
    // The MUL1 decoder's round-to-binary16 steps must not be fused into other operations.
    build_unit("kernels/exl3_cpu.cpp", "exl3_cpu.o", "m3tis_exl3_cpu", &["-ffp-contract=off"]);
    build_unit("kernels/mxfp4_cpu.cpp", "mxfp4_cpu.o", "m3tis_mxfp4_cpu", &[]);
    build_unit("kernels/ddr5_kv_cpu.cpp", "ddr5_kv_cpu.o", "m3tis_ddr5_kv_cpu", &[]);
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-lib=dylib=pthread");
}
