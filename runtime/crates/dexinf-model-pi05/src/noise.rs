//! Request-local CPU noise for explicitly matched PI0.5 evaluation.
//! No global RNG or cached spare variate. Validate actual CPU/libm equality
//! against the Python reference before accepting a new evaluation target.
use sha2::{Digest, Sha256};

pub const PROTOCOL: &str = "pi05-request-id-sha256-boxmuller-f32-v1";
pub const ENV_SEED: &str = "DEXINF_PI05_REQUEST_NOISE_SEED";

pub fn configured_seed() -> Result<Option<u64>, String> {
    match std::env::var(ENV_SEED) {
        Err(std::env::VarError::NotPresent) => Ok(None),
        Err(_) => Err(format!("{ENV_SEED} must be UTF-8 decimal digits")),
        Ok(value) => {
            if value.is_empty() || !value.bytes().all(|x| x.is_ascii_digit()) {
                return Err(format!("{ENV_SEED} must be unsigned decimal digits"));
            }
            value
                .parse::<u64>()
                .map(Some)
                .map_err(|_| format!("{ENV_SEED} exceeds u64"))
        }
    }
}

pub fn generate(request_id: &str, seed: u64) -> Result<Vec<f32>, String> {
    let encoded = request_id.as_bytes();
    if encoded.is_empty() || encoded.len() > 4096 {
        return Err("Request ID must contain 1..4096 UTF-8 bytes".into());
    }
    let mut prefix = Sha256::new();
    prefix.update(PROTOCOL.as_bytes());
    prefix.update([0]);
    prefix.update(seed.to_le_bytes());
    prefix.update([0]);
    prefix.update((encoded.len() as u32).to_le_bytes());
    prefix.update(encoded);
    let mut output = Vec::with_capacity(320);
    for counter in 0..80u32 {
        let mut block = prefix.clone();
        block.update(counter.to_le_bytes());
        let digest = block.finalize();
        for offset in [0, 16] {
            let first = u64::from_le_bytes(digest[offset..offset + 8].try_into().unwrap());
            let second = u64::from_le_bytes(digest[offset + 8..offset + 16].try_into().unwrap());
            let u1 = ((first >> 11) + 1) as f64 * (1.0 / 9007199254740992.0);
            let u2 = (second >> 11) as f64 * (1.0 / 9007199254740992.0);
            let radius = (-2.0 * u1.ln()).sqrt();
            let angle = std::f64::consts::TAU * u2;
            for value in [radius * angle.cos(), radius * angle.sin()] {
                let rounded = value as f32;
                if !rounded.is_finite() {
                    return Err("Nonfinite generated noise".into());
                }
                output.push(rounded);
            }
        }
    }
    Ok(output)
}

pub fn fp32_hash(values: &[f32]) -> String {
    let mut digest = Sha256::new();
    for value in values {
        digest.update(value.to_le_bytes());
    }
    format!("{:x}", digest.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_local_and_bounded() {
        let first = generate("rust-eval/libero_10/task09/episode49/replan103", 7).unwrap();
        assert_eq!(first.len(), 320);
        assert!(first.iter().all(|x| x.is_finite()));
        let other = generate("rust-eval/libero_10/task09/episode49/replan103", 17).unwrap();
        assert_ne!(fp32_hash(&first), fp32_hash(&other));
        assert_eq!(
            first,
            generate("rust-eval/libero_10/task09/episode49/replan103", 7).unwrap()
        );
        assert!(generate("", 7).is_err());
        assert!(generate(&"中".repeat(1366), 7).is_err());
        assert!(generate(&"x".repeat(4096), u64::MAX).is_ok());
    }
}
