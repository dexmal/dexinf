//! CPU-only measurement of the actual Rust prompt-cleaning/SentencePiece path.
use dexinf_model_pi05::tokenizer::Tokenizer;
use std::{fs, hint::black_box, path::Path, time::Instant};

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 5 {
        return Err(
            "usage: tokenizer-bench tokenizer.model prompts.json samples output.json".into(),
        );
    }
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&fs::read(&args[2])?)?;
    let prompts: Vec<_> = rows
        .iter()
        .map(|row| row["prompt"].as_str().ok_or("Prompt string missing"))
        .collect::<Result<_, _>>()?;
    let samples: usize = args[3].parse()?;
    if prompts.len() != 40 || samples < 1000 || samples % prompts.len() != 0 {
        return Err("Expected 40 task prompts and at least 1000 balanced samples".into());
    }
    if Path::new(&args[4]).exists() {
        return Err("Output already exists".into());
    }
    let mut tokenizer = Tokenizer::load(Path::new(&args[1]))?;
    let expected = prompts
        .iter()
        .map(|prompt| tokenizer.encode(prompt))
        .collect::<Result<Vec<_>, _>>()?;
    let warmups = 5 * prompts.len();
    for index in 0..warmups {
        black_box(tokenizer.encode(prompts[index % prompts.len()])?);
    }
    let mut times = Vec::with_capacity(samples);
    for index in 0..samples {
        let task = index % prompts.len();
        let start = Instant::now();
        let actual = black_box(tokenizer.encode(black_box(prompts[task]))?);
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.;
        if actual != expected[task] {
            return Err("Tokenizer output changed across repeated requests".into());
        }
        times.push(elapsed_ms);
    }
    let valid_counts: Vec<_> = expected
        .iter()
        .map(|(_, mask)| mask.iter().filter(|&&value| value != 0).count())
        .collect();
    let result = serde_json::json!({
        "scope": "actual-rust-tokenizer-encode-cpu-only",
        "boundary": "prompt str through clean/replace/native SentencePiece/200 ID+mask arrays",
        "samples_ms": times, "warmups": warmups,
        "balanced_prompt_count": prompts.len(), "valid_token_counts": valid_counts,
        "repeat_outputs_bitwise": true,
        "model_latency_claim": false, "quality_claim": false,
        "gpu_used": false,
    });
    fs::write(&args[4], serde_json::to_vec_pretty(&result)?)?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
