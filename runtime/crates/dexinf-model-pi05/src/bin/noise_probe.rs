//! CPU-only JSONL oracle: seed/request_id in, complete FP32 noise digest out.
use dexinf_model_pi05::noise::{PROTOCOL, fp32_hash, generate};
use std::io::{self, BufRead, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let row: serde_json::Value = serde_json::from_str(&line?)?;
        let request_id = row["request_id"].as_str().ok_or("missing request_id")?;
        let seed = row["seed"].as_u64().ok_or("invalid seed")?;
        let noise = generate(request_id, seed).map_err(io::Error::other)?;
        writeln!(
            output,
            "{}",
            serde_json::json!({
                "request_id":request_id,"seed":seed,"protocol":PROTOCOL,
                "noise_sha256":fp32_hash(&noise),"elements":noise.len()
            })
        )?;
    }
    Ok(())
}
