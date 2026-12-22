use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest_dir.parent().unwrap().parent().unwrap();
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let nvcc = env::var("NVCC").unwrap_or_else(|_| {
        if PathBuf::from("/opt/cuda/bin/nvcc").exists() {
            "/opt/cuda/bin/nvcc".to_string()
        } else {
            "nvcc".to_string()
        }
    });
    let arch = env::var("M3TIS_CUDA_ARCH").unwrap_or_else(|_| "sm_86".to_string());

    let headers = [
        root.join("kernels/tiered_kv_common.cuh"),
        root.join("kernels/qwen4_sparse_decode.cuh"),
        root.join("kernels/qwen4_rotary.cuh"),
        root.join("kernels/qwen4_routes.cuh"),
    ];
    for h in &headers {
        println!("cargo:rerun-if-changed={}", h.display());
    }

    for name in ["router_remap", "exl3_moe", "exl3_dense", "linear_q4", "glm_ops", "ernie55_ops", "mistral5_ops", "reap_pp_ops", "muse_glimmer_ops", "dflash2", "dflash_gen", "exl3_requant", "qwen35_ops", "qwen4_exp_ops", "nvfp4_moe", "inkling2_ops", "inkling2_dspark", "tiered_kv", "sparse_kv_pool", "vision_ops", "ark_gdn_ops", "dice_ops", "nemotron_h_ops", "deepseek_v4_ops"] {
        let src = root.join(format!("kernels/{name}.cu"));
        let cubin = out_dir.join(format!("{name}.cubin"));
        println!("cargo:rerun-if-changed={}", src.display());

        // ERNIE, Mistral 5, Muse-Glimmer, Ark-GDN, DICE, Nemotron-H, and DeepSeek V4 preserve FP32 subnormals / exact IEEE math.
        let math_mode = if name == "ernie55_ops" || name == "mistral5_ops" || name == "reap_pp_ops" || name == "muse_glimmer_ops" || name == "ark_gdn_ops" || name == "dice_ops" || name == "nemotron_h_ops" || name == "deepseek_v4_ops" { "--ftz=false" } else { "--use_fast_math" };
        let status = Command::new(&nvcc)
            .args([
                &format!("-arch={arch}"),
                "-O3",
                math_mode,
                "-cubin",
                src.to_str().unwrap(),
                "-o",
                cubin.to_str().unwrap(),
            ])
            .status()
            .unwrap_or_else(|e| panic!("failed to invoke nvcc ({nvcc}): {e}"));
        assert!(status.success(), "nvcc failed compiling {}", src.display());
    }
}
