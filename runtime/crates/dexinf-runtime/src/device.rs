//! Execution location, independent of a bundle's compiled target and plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceSelector {
    cuda_ordinal: i32,
}

impl DeviceSelector {
    pub fn cuda(ordinal: i32) -> anyhow::Result<Self> {
        anyhow::ensure!(ordinal >= 0, "CUDA device index must be non-negative");
        Ok(Self {
            cuda_ordinal: ordinal,
        })
    }

    pub const fn cuda_ordinal(self) -> i32 {
        self.cuda_ordinal
    }
}

impl std::str::FromStr for DeviceSelector {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let ordinal = value
            .strip_prefix("cuda:")
            .ok_or_else(|| anyhow::anyhow!("device must be cuda:<index>"))?;
        anyhow::ensure!(
            !ordinal.is_empty() && ordinal.bytes().all(|v| v.is_ascii_digit()),
            "device must be cuda:<non-negative index>"
        );
        Self::cuda(ordinal.parse()?)
    }
}

impl std::fmt::Display for DeviceSelector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "cuda:{}", self.cuda_ordinal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cuda_selector_is_an_ordinal_not_a_target() {
        assert_eq!(
            "cuda:7".parse::<DeviceSelector>().unwrap().cuda_ordinal(),
            7
        );
        assert_eq!(DeviceSelector::cuda(0).unwrap().to_string(), "cuda:0");
        for value in [
            "cpu",
            "thor",
            "sm_110",
            "cuda",
            "cuda:",
            "cuda:-1",
            "cuda:+1",
            "cuda: 1",
            "cuda:2147483648",
        ] {
            assert!(value.parse::<DeviceSelector>().is_err(), "{value}");
        }
        assert!(DeviceSelector::cuda(-1).is_err());
    }
}
