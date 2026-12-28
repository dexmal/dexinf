use dexinf_model_pi05::vision::Vision;
use std::{env, fs, path::Path};

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 4 || (args.len() - 2) % 2 != 0 {
        return Err(
            "Usage: dexinf-pi05-vision-probe artifact GPU image-f32 expected-bf16 [...]".into(),
        );
    }
    let mut vision = Vision::load(
        Path::new(&args[0]),
        args[1].parse().map_err(|_| "Invalid GPU")?,
    )?;
    for (index, pair) in args[2..].chunks_exact(2).enumerate() {
        let input = fs::read(&pair[0]).map_err(|e| e.to_string())?;
        let expected = fs::read(&pair[1]).map_err(|e| e.to_string())?;
        if input.len() != Vision::IMAGE_ELEMENTS * 4
            || expected.len() != Vision::OUTPUT_ELEMENTS * 2
        {
            return Err("PI0.5 fixture byte count differs".into());
        }
        let image: Vec<f32> = input
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect();
        let output = vision.forward(&image)?;
        let mismatches = output
            .iter()
            .zip(expected.chunks_exact(2))
            .filter(|(actual, bytes)| **actual != u16::from_le_bytes((*bytes).try_into().unwrap()))
            .count();
        println!(
            "{{\"case\":{index},\"elements\":{},\"bf16_mismatches\":{mismatches}}}",
            output.len()
        );
        if mismatches != 0 {
            return Err("PI0.5 Rust/LibTorch vision differs".into());
        }
    }
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
