#[cfg(not(target_os = "windows"))]
fn main() {
    eprintln!("malbit-hardware-inventory is only supported on Windows");
    std::process::exit(2);
}

#[cfg(target_os = "windows")]
fn main() -> anyhow::Result<()> {
    windows_inventory::run()
}

#[cfg(target_os = "windows")]
mod windows_inventory {
    use anyhow::{bail, Context, Result};
    use malbit_windows_runtime::{pci_vendor_name, WINDOWS_HARDWARE_AUTHORITY};
    use serde::Serialize;
    use std::mem::size_of;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIFactory1, DXGI_ADAPTER_FLAG_SOFTWARE, DXGI_ERROR_NOT_FOUND,
    };
    use windows::Win32::System::SystemInformation::{
        GetNativeSystemInfo, GlobalMemoryStatusEx, MEMORYSTATUSEX, SYSTEM_INFO,
    };
    use windows::Win32::System::Threading::GetActiveProcessorCount;

    const ALL_PROCESSOR_GROUPS: u16 = 0xFFFF;

    #[repr(C)]
    struct RtlOsVersionInfo {
        size: u32,
        major: u32,
        minor: u32,
        build: u32,
        platform_id: u32,
        service_pack: [u16; 128],
    }

    #[link(name = "ntdll")]
    extern "system" {
        fn RtlGetVersion(version: *mut RtlOsVersionInfo) -> i32;
    }

    #[derive(Serialize)]
    struct Cpu {
        name: String,
        logical_cores: u32,
    }

    #[derive(Serialize)]
    struct Gpu {
        name: String,
        vendor: &'static str,
        vendor_id: u32,
        device_id: u32,
        memory_bytes: u64,
        shared_memory_bytes: u64,
        luid: String,
        software: bool,
    }

    #[derive(Serialize)]
    struct Inventory {
        schema_version: u32,
        authority: &'static str,
        windows_build: u32,
        memory_bytes: u64,
        cpu: Cpu,
        gpus: Vec<Gpu>,
    }

    fn windows_build() -> Result<u32> {
        let mut version = RtlOsVersionInfo {
            size: size_of::<RtlOsVersionInfo>() as u32,
            major: 0,
            minor: 0,
            build: 0,
            platform_id: 0,
            service_pack: [0; 128],
        };
        let status = unsafe { RtlGetVersion(&mut version) };
        if status < 0 || version.build == 0 {
            bail!("RtlGetVersion failed closed with NTSTATUS {status:#x}");
        }
        Ok(version.build)
    }

    fn physical_memory() -> Result<u64> {
        let mut status = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        unsafe { GlobalMemoryStatusEx(&mut status) }
            .ok()
            .context("GlobalMemoryStatusEx")?;
        if status.ullTotalPhys == 0 {
            bail!("GlobalMemoryStatusEx reported zero physical memory");
        }
        Ok(status.ullTotalPhys)
    }

    fn cpu() -> Result<Cpu> {
        let mut system = SYSTEM_INFO::default();
        unsafe { GetNativeSystemInfo(&mut system) };
        let logical_cores = unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) };
        if logical_cores == 0 {
            bail!("GetActiveProcessorCount reported zero logical processors");
        }
        // This is intentionally a native numeric identity. Friendly CPU names
        // come from mutable registry/provider text and are not admission data.
        let architecture = unsafe { system.Anonymous.Anonymous.wProcessorArchitecture.0 };
        Ok(Cpu {
            name: format!(
                "windows-native-arch-{architecture}-level-{}-revision-{}",
                system.wProcessorLevel, system.wProcessorRevision
            ),
            logical_cores,
        })
    }

    fn adapter_name(description: &[u16]) -> String {
        let end = description
            .iter()
            .position(|value| *value == 0)
            .unwrap_or(description.len());
        String::from_utf16_lossy(&description[..end])
            .trim()
            .to_string()
    }

    fn gpus() -> Result<Vec<Gpu>> {
        let factory: IDXGIFactory1 =
            unsafe { CreateDXGIFactory1() }.context("CreateDXGIFactory1")?;
        let mut result = Vec::new();
        for index in 0..64 {
            let adapter = match unsafe { factory.EnumAdapters1(index) } {
                Ok(adapter) => adapter,
                Err(error) if error.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(error) => return Err(error).context("IDXGIFactory1::EnumAdapters1"),
            };
            let desc = unsafe { adapter.GetDesc1() }.context("IDXGIAdapter1::GetDesc1")?;
            let name = adapter_name(&desc.Description);
            if name.is_empty() {
                bail!("DXGI returned an adapter with an empty description");
            }
            result.push(Gpu {
                name,
                vendor: pci_vendor_name(desc.VendorId),
                vendor_id: desc.VendorId,
                device_id: desc.DeviceId,
                memory_bytes: desc.DedicatedVideoMemory as u64,
                shared_memory_bytes: desc.SharedSystemMemory as u64,
                luid: format!(
                    "{:08x}:{:08x}",
                    desc.AdapterLuid.HighPart as u32, desc.AdapterLuid.LowPart
                ),
                software: desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
            });
        }
        if result.is_empty() {
            bail!("DXGI returned no adapters");
        }
        Ok(result)
    }

    pub fn run() -> Result<()> {
        let arguments: Vec<_> = std::env::args_os().skip(1).collect();
        if arguments.len() != 1 || arguments[0] != "--json" {
            bail!("only --json is supported");
        }
        let inventory = Inventory {
            schema_version: 1,
            authority: WINDOWS_HARDWARE_AUTHORITY,
            windows_build: windows_build()?,
            memory_bytes: physical_memory()?,
            cpu: cpu()?,
            gpus: gpus()?,
        };
        serde_json::to_writer(std::io::stdout(), &inventory)?;
        println!();
        Ok(())
    }
}
