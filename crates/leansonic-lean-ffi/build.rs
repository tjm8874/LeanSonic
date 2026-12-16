//! Build script for `leansonic-lean-ffi` (zero external Rust crates, pure `std::process::Command`).
//! Only invokes `lake` / C compiler / static Lean 4.36.0 linking when `--features lean-ffi` is set.

use std::env;
use std::path::PathBuf;
use std::process::Command;

#[cfg(feature = "lean-ffi")]
fn run_checked(cmd: &mut Command, label: &str) {
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to spawn {label}: {e}"));
    assert!(status.success(), "{label} failed with status {status}");
}

fn main() {
    println!("cargo:rerun-if-changed=csrc/lean_v3_init.c");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Axioms.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Core/HardwareAxioms.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Core/MathAndIsa.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Core/Hypotheses.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Core/LowRustIR.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Core/PerfBound.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Core/PlanIR.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Policy/ModelAndServingPolicy.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Proofs/V3Foundation/CoreDefs.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Proofs/V3Foundation/PlanDefs.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Proofs/V3Foundation.lean");
    println!("cargo:rerun-if-changed=../../spec/LeanSonic/Export/PlanFfi.lean");

    #[cfg(not(feature = "lean-ffi"))]
    {
        let _ = (env::var("OUT_DIR"), PathBuf::new(), Command::new("true"));
    }

    #[cfg(feature = "lean-ffi")]
    {
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let spec_dir = manifest_dir.join("../../spec");
        let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

        let prefix_out = Command::new("lean")
            .arg("--print-prefix")
            .current_dir(&spec_dir)
            .output()
            .expect("failed to execute `lean --print-prefix`");
        assert!(prefix_out.status.success(), "`lean --print-prefix` failed");
        let lean_prefix = PathBuf::from(String::from_utf8(prefix_out.stdout).unwrap().trim());
        let lean_include = lean_prefix.join("include");
        let lean_lib_lean = lean_prefix.join("lib/lean");
        let lean_lib = lean_prefix.join("lib");

        run_checked(
            Command::new("lake")
                .args(["build", "LeanSonic.Export.PlanFfi"])
                .current_dir(&spec_dir),
            "lake build LeanSonic.Export.PlanFfi",
        );

        let ir_dir = spec_dir.join(".lake/build/ir/LeanSonic");
        let c_sources = [
            ("Axioms", ir_dir.join("Axioms.c")),
            ("HardwareAxioms", ir_dir.join("Core/HardwareAxioms.c")),
            ("MathAndIsa", ir_dir.join("Core/MathAndIsa.c")),
            ("Hypotheses", ir_dir.join("Core/Hypotheses.c")),
            ("LowRustIR", ir_dir.join("Core/LowRustIR.c")),
            ("PerfBound", ir_dir.join("Core/PerfBound.c")),
            ("PlanIR", ir_dir.join("Core/PlanIR.c")),
            (
                "ModelAndServingPolicy",
                ir_dir.join("Policy/ModelAndServingPolicy.c"),
            ),
            (
                "V3Foundation_CoreDefs",
                ir_dir.join("Proofs/V3Foundation/CoreDefs.c"),
            ),
            (
                "V3Foundation_PlanDefs",
                ir_dir.join("Proofs/V3Foundation/PlanDefs.c"),
            ),
            ("V3Foundation", ir_dir.join("Proofs/V3Foundation.c")),
            ("PlanFfi", ir_dir.join("Export/PlanFfi.c")),
            ("lean_v3_init", manifest_dir.join("csrc/lean_v3_init.c")),
        ];

        let default_cc = if cfg!(target_os = "macos") {
            "clang"
        } else {
            "gcc"
        };
        let cc = env::var("CC").unwrap_or_else(|_| default_cc.to_string());
        let mut obj_paths = Vec::new();
        for (stem, src) in &c_sources {
            let obj = out_dir.join(format!("{stem}.o"));
            run_checked(
                Command::new(&cc)
                    .args([
                        "-O3",
                        "-c",
                        "-DNDEBUG",
                        "-Wno-unused-parameter",
                        "-Wno-unused-variable",
                        "-Wno-unused-but-set-variable",
                    ])
                    .arg(format!("-I{}", lean_include.display()))
                    .arg(src)
                    .arg("-o")
                    .arg(&obj),
                &format!("compile {stem}.c"),
            );
            obj_paths.push(obj);
        }

        let archive = out_dir.join("libleansonic_v3_ffi.a");
        let mut ar_cmd = Command::new("ar");
        ar_cmd.arg("rcs").arg(&archive);
        for obj in &obj_paths {
            ar_cmd.arg(obj);
        }
        run_checked(&mut ar_cmd, "ar libleansonic_v3_ffi.a");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-search=native={}", lean_lib_lean.display());
        println!("cargo:rustc-link-search=native={}", lean_lib.display());

        println!("cargo:rustc-link-lib=static=leansonic_v3_ffi");
        println!("cargo:rustc-link-lib=static=Init");
        println!("cargo:rustc-link-lib=static=leanrt");
        println!("cargo:rustc-link-lib=static=Leanc");
        println!("cargo:rustc-link-lib=static=cadical");
        println!("cargo:rustc-link-lib=static=gmp");
        println!("cargo:rustc-link-lib=static=uv");
        if cfg!(target_os = "macos") {
            println!("cargo:rustc-link-lib=c++");
        } else {
            // Linux x86_64 Lean 4.36.0 ships static LLVM libc++.a + libc++abi.a -> zero .so deps!
            println!("cargo:rustc-link-lib=static=c++");
            println!("cargo:rustc-link-lib=static=c++abi");
            println!("cargo:rustc-link-lib=pthread");
            println!("cargo:rustc-link-lib=dl");
            println!("cargo:rustc-link-lib=m");
        }
    }
}
