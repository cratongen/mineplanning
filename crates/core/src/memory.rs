use crate::error::MineplanningError;

/// Compensated sum. Chunk totals are added in ascending chunk order so a
/// parallel reduction does not depend on how many threads rayon used.
#[derive(Clone, Copy, Debug, Default)]
pub struct NeumaierSum {
    sum: f64,
    c: f64,
}

impl NeumaierSum {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn add(&mut self, x: f64) {
        let t = self.sum + x;
        if self.sum.abs() >= x.abs() {
            self.c += (self.sum - t) + x;
        } else {
            self.c += (x - t) + self.sum;
        }
        self.sum = t;
    }

    #[inline]
    pub fn total(self) -> f64 {
        self.sum + self.c
    }

    #[inline]
    pub fn sum(iter: impl IntoIterator<Item = f64>) -> f64 {
        iter.into_iter().collect::<Self>().total()
    }
}

impl FromIterator<f64> for NeumaierSum {
    fn from_iter<I: IntoIterator<Item = f64>>(iter: I) -> Self {
        let mut s = Self::new();
        for x in iter {
            s.add(x);
        }
        s
    }
}

/// Working-set budget. There is no fixed cap: the default is 70% of the RAM
/// the OS currently reports as available.
#[derive(Clone, Copy, Debug)]
pub struct MemoryBudget {
    bytes: u64,
}

impl MemoryBudget {
    pub const fn new(bytes: u64) -> Self {
        Self { bytes }
    }

    /// `override_bytes` replaces the automatic budget. `None` uses 70% of
    /// available RAM, or no practical cap when the OS does not report it.
    pub fn resolve(override_bytes: Option<u64>) -> Self {
        if let Some(bytes) = override_bytes {
            return Self { bytes };
        }
        match available_bytes() {
            Some(available) => Self {
                bytes: available.saturating_mul(7) / 10,
            },
            None => Self { bytes: u64::MAX },
        }
    }

    pub fn bytes(self) -> u64 {
        self.bytes
    }

    pub fn ensure(
        self,
        required_bytes: u64,
        hint: impl Into<String>,
    ) -> Result<(), MineplanningError> {
        if required_bytes > self.bytes {
            Err(MineplanningError::MemoryLimitExceeded {
                required_bytes,
                budget_bytes: self.bytes,
                hint: hint.into(),
            })
        } else {
            Ok(())
        }
    }

    pub fn available_bytes() -> Option<u64> {
        available_bytes()
    }
}

fn available_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        linux_mem_available()
    }
    #[cfg(target_os = "windows")]
    {
        windows_mem_available()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        None
    }
}

#[cfg(target_os = "linux")]
fn linux_mem_available() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

#[cfg(target_os = "windows")]
fn windows_mem_available() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        length: u32,
        memory_load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }

    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        length: std::mem::size_of::<MemoryStatusEx>() as u32,
        memory_load: 0,
        total_phys: 0,
        avail_phys: 0,
        total_page_file: 0,
        avail_page_file: 0,
        total_virtual: 0,
        avail_virtual: 0,
        avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        None
    } else {
        Some(status.avail_phys)
    }
}

#[cfg(test)]
mod tests {
    use super::NeumaierSum;

    #[test]
    fn neumaier_keeps_small_terms_around_one() {
        let mut sum = NeumaierSum::new();
        sum.add(1.0);
        for _ in 0..1_000 {
            sum.add(1e-16);
        }
        sum.add(-1.0);
        let got = sum.total();
        assert!((got - 1e-13).abs() < 1e-15, "{got}");
    }
}
