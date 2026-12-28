//! Physical identities for DM1 validation. Keep in sync with tools/diagnostics/dm1_hardware.py.
use super::{native, parity};
use crate::bundle::Bundle;
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

fn host_hash() -> Result<String> {
    for path in [
        "/sys/class/dmi/id/product_uuid",
        "/etc/machine-id",
        "/proc/sys/kernel/random/boot_id",
    ] {
        let Ok(text) = std::fs::read_to_string(path) else {
            continue;
        };
        let id = text.trim().replace('-', "").to_ascii_lowercase();
        if id.len() != 32 || id.as_bytes().iter().all(|c| *c == id.as_bytes()[0]) {
            continue;
        }
        if let Ok(bytes) = hex::decode(id) {
            return Ok(hex::encode(Sha256::digest(bytes)));
        }
    }
    anyhow::bail!("cannot determine a stable DM1 host identity")
}

// Hash the worker's effective placement. A cpuset and the memory policy
// selected by numactl are independent on Linux.
fn thread_policy() -> Result<(i32, [u64; 64])> {
    let mut mode = 0i32;
    let mut mask = [0u64; 64];
    // SAFETY: the kernel writes one int and at most 4096 bits into our buffers.
    // A null address and zero flags query this thread, independent of any VMA.
    let result = unsafe {
        libc::syscall(
            libc::SYS_get_mempolicy,
            &mut mode as *mut i32,
            mask.as_mut_ptr(),
            4096usize,
            0usize,
            0usize,
        )
    };
    ensure!(
        result == 0,
        "cannot query worker NUMA policy: {}",
        std::io::Error::last_os_error()
    );
    Ok((mode, mask))
}

fn placement(routing: &mut Sha256, status: &str, policy: (i32, [u64; 64])) -> Result<()> {
    for label in ["Cpus_allowed_list:", "Mems_allowed_list:"] {
        let list = status
            .lines()
            .find_map(|line| line.strip_prefix(label))
            .context("missing worker affinity")?
            .trim();
        ensure!(!list.is_empty(), "empty worker affinity");
        routing.update(label.as_bytes());
        routing.update(list.as_bytes());
        routing.update([0]);
    }
    routing.update(policy.0.to_le_bytes());
    for nodes in policy.1 {
        routing.update(nodes.to_le_bytes());
    }
    Ok(())
}

fn hash_config(routing: &mut Sha256, path: &std::path::Path) -> Result<()> {
    ensure!(path.metadata()?.is_file(), "expected a regular NCCL file");
    let mut digest = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut digest)?;
    routing.update(digest.finalize());
    Ok(())
}

fn default_config(routing: &mut Sha256, key: &[u8], path: &std::path::Path) -> Result<()> {
    if path.try_exists()? {
        routing.update(key);
        hash_config(routing, path)?;
    }
    Ok(())
}

fn routing_key(routing: &mut Sha256, key: &str, value: &std::ffi::OsStr) -> Result<()> {
    routing.update(key.as_bytes());
    routing.update(b"=");
    routing.update(value.as_encoded_bytes());
    routing.update([0]);
    if matches!(key, "NCCL_TOPO_FILE" | "NCCL_CONF_FILE") && !value.is_empty() {
        hash_config(routing, std::path::Path::new(value))?;
    }
    Ok(())
}

fn collect(first: usize, tp: usize) -> Result<Value> {
    let catalog: Value = serde_json::from_str(parity::CATALOG)?;
    let mut routing = Sha256::new();
    placement(
        &mut routing,
        &std::fs::read_to_string("/proc/thread-self/status")?,
        thread_policy()?,
    )?;
    default_config(
        &mut routing,
        b"system\0",
        std::path::Path::new("/etc/nccl.conf"),
    )?;
    if std::env::var_os("NCCL_CONF_FILE").is_none()
        && let Some(home) = std::env::var_os("HOME")
    {
        default_config(
            &mut routing,
            b"user\0",
            &std::path::Path::new(&home).join(".nccl.conf"),
        )?;
    }
    for key in catalog["routing_keys"]
        .as_array()
        .context("missing DM1 routing keys")?
    {
        let key = key.as_str().context("invalid routing key")?;
        if let Some(value) = std::env::var_os(key) {
            routing_key(&mut routing, key, &value)?;
        }
    }
    let devices = native::gpu_uuids(first, tp)?
        .into_iter()
        .map(|uuid| hex::encode(Sha256::digest(uuid)))
        .collect::<Vec<_>>();
    let hardware = json!({"host_sha256":host_hash()?, "gpu_uuid_sha256":devices, "routing_sha256":hex::encode(routing.finalize())});
    parity::check_hardware(&hardware, &hardware, tp)?;
    Ok(hardware)
}

fn compare(expected: &Value, actual: &Value) -> Result<()> {
    ensure!(
        expected == actual,
        "DM1 host, ordered GPU UUIDs or routing settings differ from the validated native replay"
    );
    Ok(())
}

pub(super) fn for_session(bundle: &Bundle, first: usize, tp: usize) -> Result<Value> {
    let hardware = match collect(first, tp) {
        Err(e) if bundle.candidate => {
            eprintln!("DM1 candidate has no attachable hardware identity: {e}");
            return Ok(Value::Null);
        }
        result => result?,
    };
    if !bundle.candidate {
        let record = bundle.verified_parity_record("fixed_input")?;
        compare(&record["evidence"]["hardware"], &hardware)?;
    }
    Ok(hardware)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_tracks_cpu_and_memory_bindings() {
        let key = |cpus: &str, nodes: &str, mode: i32, mask: u64| {
            let mut hash = Sha256::new();
            let status = format!("Cpus_allowed_list:\t{cpus}\nMems_allowed_list:\t{nodes}\n");
            let mut bits = [0; 64];
            bits[0] = mask;
            placement(&mut hash, &status, (mode, bits)).unwrap();
            hash.finalize()
        };
        let first = key("4-7", "0-1", 2, 2);
        assert_ne!(first, key("4-7", "0-1", 3, 2));
        assert_ne!(first, key("4-7", "0-1", 2, 1));
        assert_ne!(first, key("0-3", "0-1", 2, 2));
        assert_ne!(first, key("4-7", "1", 2, 2));
        assert!(placement(&mut Sha256::new(), "", (0, [0; 64])).is_err());
    }

    #[test]
    fn production_requires_original_host_rank_order_and_route() {
        let hardware = json!({"host_sha256":"1".repeat(64),"gpu_uuid_sha256":["2".repeat(64),"3".repeat(64)],"routing_sha256":"4".repeat(64)});
        compare(&hardware, &hardware).unwrap();
        parity::check_hardware(&hardware, &hardware, 2).unwrap();
        for key in ["host_sha256", "gpu_uuid_sha256", "routing_sha256"] {
            let mut other = hardware.clone();
            other[key] = if key == "gpu_uuid_sha256" {
                json!(["3".repeat(64), "2".repeat(64)])
            } else {
                json!("5".repeat(64))
            };
            assert!(compare(&hardware, &other).is_err());
            assert_eq!(
                parity::check_hardware(&hardware, &other, 2).is_ok(),
                key == "routing_sha256"
            );
        }
        let mut duplicate = hardware.clone();
        duplicate["gpu_uuid_sha256"][1] = json!("2".repeat(64));
        assert!(parity::check_hardware(&duplicate, &duplicate, 2).is_err());
        assert!(parity::check_hardware(&hardware, &hardware, 1).is_err());
    }

    #[test]
    #[ignore = "requires a visible CUDA device and a direct engine identity"]
    fn matches_direct_engine_collector() {
        let expected: Value =
            serde_json::from_str(&std::env::var("DEXINF_DM1_TEST_HARDWARE").unwrap()).unwrap();
        compare(
            &expected,
            &collect(0, expected["gpu_uuid_sha256"].as_array().unwrap().len()).unwrap(),
        )
        .unwrap();
    }
}
