pub mod bundle;
pub mod dm1_wire;
pub mod factory;
pub mod metadata;
pub mod robotwin_wire;
#[cfg(feature = "http-runtime")]
pub mod server;
#[cfg(feature = "native-runtime")]
pub mod session;
pub mod strict_json;

pub mod adapters;
pub mod device;
pub mod transport;
pub fn parse_device(device: &str) -> anyhow::Result<i32> {
    Ok(device.parse::<device::DeviceSelector>()?.cuda_ordinal())
}

/// Decode a local diagnostic override without changing the immutable bundle.
/// The returned digest binds the exact BF16 file bytes, not converted floats.
pub fn diagnostic_noise(
    bytes: &[u8],
    action_elements: usize,
) -> anyhow::Result<(Vec<f32>, String)> {
    use sha2::{Digest, Sha256};
    anyhow::ensure!(
        bytes.len()
            == action_elements
                .checked_mul(2)
                .ok_or_else(|| anyhow::anyhow!("noise size overflow"))?,
        "diagnostic noise must contain exactly {action_elements} BF16 values"
    );
    let values: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|v| half::bf16::from_bits(u16::from_le_bytes([v[0], v[1]])).to_f32())
        .collect();
    anyhow::ensure!(
        values.iter().all(|value| value.is_finite()),
        "diagnostic noise contains non-finite values"
    );
    Ok((values, hex::encode(Sha256::digest(bytes))))
}

#[cfg(test)]
mod tests {
    #[test]
    fn diagnostic_noise_binds_exact_finite_bf16_bytes() {
        let bytes = vec![0; 640];
        let (noise, hash) = super::diagnostic_noise(&bytes, 320).unwrap();
        assert_eq!(noise.len(), 320);
        assert_eq!(hash.len(), 64);
        let mut negative_zero = bytes.clone();
        negative_zero[1] = 0x80;
        let (same_values, different_hash) = super::diagnostic_noise(&negative_zero, 320).unwrap();
        assert_eq!(noise, same_values);
        assert_ne!(hash, different_hash);
        assert!(super::diagnostic_noise(&bytes, 1600).is_err());
        assert!(super::diagnostic_noise(&[0x80, 0x7f], 1).is_err());
    }
}
