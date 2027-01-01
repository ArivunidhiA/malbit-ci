//! Host RAM/CPU observations for shared model-fit policy. These observations do
//! not establish GPU availability or authorize any model artifact.

pub(crate) struct HostResources {
    pub memory_bytes: u64,
    pub cpu_cores: usize,
}

pub(crate) trait PlatformCompute {
    fn host_resources(&self) -> HostResources;
}

pub(crate) struct NativeCompute;

impl PlatformCompute for NativeCompute {
    fn host_resources(&self) -> HostResources {
        let mut system = sysinfo::System::new();
        system.refresh_memory();
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        HostResources {
            memory_bytes: system.total_memory(),
            cpu_cores: cores,
        }
    }
}
