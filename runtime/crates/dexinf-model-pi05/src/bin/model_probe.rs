//! Fixed-input model probe. Arguments: vision weights weights_sha device case_dir...
use dexinf_model_pi05::model::Model;
use serde_json::json;
use std::{fs, path::Path, time::Instant};

fn bytes(path: &Path, count: usize) -> Result<Vec<u8>, String> {
    let data = fs::read(path).map_err(|e| e.to_string())?;
    if data.len() != count {
        return Err(format!("Unexpected bytes in {}", path.display()));
    }
    Ok(data)
}
fn floats(path: &Path, count: usize) -> Result<Vec<f32>, String> {
    Ok(bytes(path, count * 4)?
        .chunks_exact(4)
        .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
        .collect())
}
fn run() -> Result<(), String> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 6 {
        return Err("usage: probe vision weights sha256 device case_dir...".into());
    }
    let mut model = Model::load(
        Path::new(&args[1]),
        Path::new(&args[2]),
        &args[3],
        args[4].parse::<i32>().map_err(|e| e.to_string())?,
        None,
    )?;
    #[cfg(feature = "capture-failure-test")]
    let failure_mode = std::env::var("PI05_CAPTURE_FAILURE_TEST")
        .ok()
        .map(|s| s.parse::<i32>())
        .transpose()
        .map_err(|e| e.to_string())?;
    #[cfg(feature = "capture-failure-test")]
    if let Some(mode) = failure_mode {
        model.diagnostic_capture_failure(mode)?;
    }
    let mut mismatched = false;
    for (index, dir) in args[5..].iter().enumerate() {
        let dir = Path::new(dir);
        let images = floats(&dir.join("images.f32"), Model::IMAGE_ELEMENTS)?;
        let tokens = bytes(&dir.join("tokens.i32"), Model::TOKEN_COUNT * 4)?
            .chunks_exact(4)
            .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
            .collect::<Vec<_>>();
        let mask = bytes(&dir.join("mask.u8"), Model::TOKEN_COUNT)?;
        let noise = floats(&dir.join("noise.f32"), Model::ACTION_ELEMENTS)?;
        let expected = floats(&dir.join("expected.f32"), Model::ACTION_ELEMENTS)?;
        #[cfg(feature = "capture-failure-test")]
        if index == 0 && failure_mode.is_some() {
            let message = model
                .forward(&images, &tokens, &mask, &noise)
                .expect_err("injected failure must reject");
            if !message.contains("Injected PI0.5 capture-body failure") {
                return Err(format!("Unexpected injected error: {message}"));
            }
            let poisoned = model
                .forward(&images, &tokens, &mask, &noise)
                .expect_err("model must remain poisoned");
            if !poisoned.contains("poisoned-state") {
                return Err(poisoned);
            }
            drop(model);
            model = Model::load(
                Path::new(&args[1]),
                Path::new(&args[2]),
                &args[3],
                args[4].parse::<i32>().map_err(|e| e.to_string())?,
                None,
            )?;
            eprintln!(
                "recoverable capture-body failure rejected; poisoned model rejected; clean session loaded"
            );
        }
        let start = Instant::now();
        let output = model.forward(&images, &tokens, &mask, &noise)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let differences = output
            .iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        let max_abs = output
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        fs::write(
            dir.join(format!("actual-{index}.f32")),
            output
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .map_err(|e| e.to_string())?;
        println!(
            "{}",
            json!({"case":index,"elements":output.len(),"fp32_mismatches":differences,"max_abs":max_abs,"model_ms":elapsed})
        );
        mismatched |= differences != 0;
    }
    if mismatched {
        return Err("PI0.5 model parity differs".into());
    }
    Ok(())
}
fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}
