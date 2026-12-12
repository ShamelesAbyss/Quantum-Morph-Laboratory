#![forbid(unsafe_code)]
use std::{fs::{self,File,OpenOptions},io::Write,path::Path};
use qml_behavior::{CapabilityCategory as Cat,CapabilityExample,ReferenceSuiteCache,evaluate_capability_suite_with_cache};
use qml_runtime::{QCoreBackend,QCoreModel,TransformerConfig};
use qml_format::{QmfBudget,QmfFileReader};
fn digest(p:&Path)->Result<String,Box<dyn std::error::Error>>{Ok(qml_core::sha256_reader(File::open(p)?)?)}
fn run()->Result<(),Box<dyn std::error::Error>>{
 let args:Vec<_>=std::env::args().skip(1).collect();
 if args.len()!=6{return Err("QMF CONFIG TOKENIZER QREF CALIBRATION_PROVENANCE NEW_REPORT required".into())}
 let paths:Vec<_>=args.iter().map(Path::new).collect();
 if paths[5].exists(){return Err("Preserve existing result; never overwrite".into())}
 let cfg=TransformerConfig::from_hf_config_bytes(&fs::read(paths[1])?)?;
 let tok=qml_tokenizer::BpeTokenizer::from_file(paths[2])?;
 let raw=[
 (Cat::Reasoning,"reasoning","If a train travels 180 kilometers in 3 hours and then 120 kilometers in 2 hours, what is its average speed for the whole trip? Step by step: total distance is 300 km and total time is 5 hours, so average speed is 60 km/h."),
 (Cat::Coding,"coding","fn fibonacci(n: u64) -> u64 { let (mut a, mut b) = (0, 1); for _ in 0..n { let next = a + b; a = b; b = next; } a }"),
 (Cat::Knowledge,"knowledge","Singular value decomposition factors any real matrix into orthogonal basis matrices and non-negative singular values ordered by descending magnitude."),
 (Cat::InstructionFollowing,"instruction","List three benefits of running local neural models in Rust: 1. Complete data privacy. 2. Memory safety without garbage collection pauses. 3. Direct hardware efficiency.")];
 let examples:Vec<_>=raw.iter().map(|(category,label,text)|CapabilityExample{category:*category,label:label.to_string(),tokens:tok.encode(text).into_iter().map(|x|x as usize).collect()}).collect();
 let provenance:serde_json::Value=serde_json::from_slice(&fs::read(paths[4])?)?;
 let identity=provenance["execution_cache_identity"].as_str().ok_or("Cache identity missing")?;
 let cache=ReferenceSuiteCache::load_verified(paths[3],examples,identity)?;
 let sha=digest(paths[0])?;
 let mut reader=QmfFileReader::open(File::open(paths[0])?,&QmfBudget::default())?;
 let model=QCoreModel::from_qmf_reader_with_backend(&mut reader,cfg,QCoreBackend::GpuHybrid)?;
 let report=evaluate_capability_suite_with_cache(&cache,&model)?;
 let output=serde_json::json!({"format":"genesis-existing-qmf-numerical-v1","representation":"original-bf16","qmf_sha256":sha,"config_sha256":digest(paths[1])?,"tokenizer_sha256":digest(paths[2])?,"qref_sha256":digest(paths[3])?,"calibration_provenance_sha256":digest(paths[4])?,"execution_cache_identity":identity,"driver_executable_sha256":digest(&std::env::current_exe()?)?,"driver_source_sha256":env!("QML360_DRIVER_SOURCE_SHA256"),"linked_libraries_recorded_build_checkpoint":"bbec8b4fd9d0a5f5bd0aaa2060e33578b0f4196f","build_provenance_limitation":"Cached library file hashes are recorded independently; no deterministic rebuild-equivalence claim","runtime":model.backend_stats(),"numerical_report":report,"limitations":"Secondary measurement driver linked against recorded cached QML libraries; primary suites use immutable Smol capsule. Existing native streaming reference versus resident BF16 QMF, not an external Transformers oracle. Reuses exactly the native four-category plain-text held-out tokens, cache integrity/dataset binding and numerical evaluation implementation. Numerical cache evaluation uses its existing native KV behavior; primary generation settings remain unchanged."});
 let mut file=OpenOptions::new().write(true).create_new(true).open(paths[5])?;
 file.write_all(&serde_json::to_vec_pretty(&output)?)?;file.write_all(b"\n")?;file.sync_all()?;Ok(())
}
fn main(){if let Err(e)=run(){eprintln!("{e}");std::process::exit(1)}}