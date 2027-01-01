#[cfg(not(target_os = "windows"))]
fn main() {
    eprintln!("malbit-resource-monitor is only supported on Windows");
    std::process::exit(2);
}

#[cfg(target_os = "windows")]
fn main() -> anyhow::Result<()> {
    windows_monitor::run()
}

#[cfg(target_os = "windows")]
mod windows_monitor {
    use anyhow::{Context, Result};
    use serde_json::{json, Value};
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::fs;
    use std::io::{self, Write};
    use std::mem::size_of;
    use std::path::{Path, PathBuf};
    use std::ptr;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
    use windows::core::{HSTRING, PWSTR};
    use windows::Win32::Foundation::{CloseHandle, FILETIME, HANDLE};
    use windows::Win32::System::JobObjects::{
        JobObjectBasicAccountingInformation, JobObjectBasicProcessIdList,
        JobObjectExtendedLimitInformation, OpenJobObjectW, QueryInformationJobObject,
        JOBOBJECT_BASIC_ACCOUNTING_INFORMATION, JOBOBJECT_BASIC_PROCESS_ID_LIST,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    };
    use windows::Win32::System::Power::{GetSystemPowerStatus, SYSTEM_POWER_STATUS};
    use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows::Win32::System::Threading::{
        GetProcessTimes, OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32,
        PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_VM_READ,
    };

    const JOB_OBJECT_QUERY: u32 = 0x0004;
    const MAX_JOB_PROCESSES: usize = 256;

    struct JobHandle(HANDLE);

    impl Drop for JobHandle {
        fn drop(&mut self) {
            unsafe {
                let _ = CloseHandle(self.0);
            }
        }
    }

    #[derive(Default)]
    struct JobSample {
        total_cpu_100ns: u64,
        active_processes: u32,
        rss_bytes: Option<u64>,
        peak_rss_bytes: u64,
        process_list_complete: bool,
        process_ids: Vec<u32>,
        total_processes: u32,
    }

    #[derive(Default)]
    struct OwnershipStatus {
        valid: bool,
        owner_id: Option<String>,
        generation: Option<u64>,
        reasons: Vec<String>,
        processes: Vec<Value>,
    }

    fn open_owned_job() -> Option<JobHandle> {
        let name = std::env::var("MALBIT_JOB_NAME").ok()?;
        if name.is_empty() {
            return None;
        }
        unsafe { OpenJobObjectW(JOB_OBJECT_QUERY, false, &HSTRING::from(name)) }
            .ok()
            .map(JobHandle)
    }

    fn query_job_struct<T: Default>(
        handle: HANDLE,
        class: windows::Win32::System::JobObjects::JOBOBJECTINFOCLASS,
    ) -> Option<T> {
        let mut value = T::default();
        unsafe {
            QueryInformationJobObject(
                Some(handle),
                class,
                (&mut value as *mut T).cast::<c_void>(),
                size_of::<T>() as u32,
                None,
            )
        }
        .ok()
        .map(|_| value)
    }

    fn process_ids(handle: HANDLE) -> Option<(Vec<u32>, bool)> {
        let header_size = size_of::<JOBOBJECT_BASIC_PROCESS_ID_LIST>();
        let capacity = header_size + (MAX_JOB_PROCESSES - 1) * size_of::<usize>();
        let mut buffer = vec![0_u8; capacity];
        let query = unsafe {
            QueryInformationJobObject(
                Some(handle),
                JobObjectBasicProcessIdList,
                buffer.as_mut_ptr().cast::<c_void>(),
                capacity as u32,
                None,
            )
        };
        if query.is_err() {
            return None;
        }
        let list = buffer.as_ptr().cast::<JOBOBJECT_BASIC_PROCESS_ID_LIST>();
        let assigned =
            unsafe { ptr::addr_of!((*list).NumberOfAssignedProcesses).read_unaligned() } as usize;
        let returned =
            unsafe { ptr::addr_of!((*list).NumberOfProcessIdsInList).read_unaligned() } as usize;
        let count = returned.min(MAX_JOB_PROCESSES);
        let first = unsafe { ptr::addr_of!((*list).ProcessIdList).cast::<usize>() };
        let mut ids = Vec::with_capacity(count);
        for index in 0..count {
            let raw = unsafe { first.add(index).read_unaligned() };
            if raw <= u32::MAX as usize && raw != 0 {
                ids.push(raw as u32);
            }
        }
        Some((ids, returned == assigned && returned <= MAX_JOB_PROCESSES))
    }

    fn current_job_rss(ids: &[u32], list_complete: bool) -> (Option<u64>, bool) {
        let mut total = 0_u64;
        let mut complete = list_complete;
        for id in ids {
            let process = match unsafe {
                OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ,
                    false,
                    *id,
                )
            } {
                Ok(process) => process,
                Err(_) => {
                    complete = false;
                    continue;
                }
            };
            let mut counters = PROCESS_MEMORY_COUNTERS {
                cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                ..Default::default()
            };
            if unsafe {
                GetProcessMemoryInfo(
                    process,
                    &mut counters,
                    size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                )
            }
            .is_ok()
            {
                total = total.saturating_add(counters.WorkingSetSize as u64);
            } else {
                complete = false;
            }
            unsafe {
                let _ = CloseHandle(process);
            }
        }
        // A partial total is not trustworthy evidence for a release gate.
        if complete {
            (Some(total), true)
        } else {
            (None, false)
        }
    }

    fn job_sample(job: Option<&JobHandle>) -> Option<JobSample> {
        let handle = job?.0;
        let accounting: JOBOBJECT_BASIC_ACCOUNTING_INFORMATION =
            query_job_struct(handle, JobObjectBasicAccountingInformation)?;
        let limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION =
            query_job_struct(handle, JobObjectExtendedLimitInformation)?;
        let (process_ids, ids_complete) = process_ids(handle)?;
        let (rss_bytes, process_list_complete) = current_job_rss(&process_ids, ids_complete);
        Some(JobSample {
            total_cpu_100ns: accounting
                .TotalUserTime
                .saturating_add(accounting.TotalKernelTime)
                .max(0) as u64,
            active_processes: accounting.ActiveProcesses,
            rss_bytes,
            peak_rss_bytes: limits.PeakJobMemoryUsed as u64,
            process_list_complete,
            process_ids,
            total_processes: accounting.TotalProcesses,
        })
    }

    fn filetime_value(value: FILETIME) -> u64 {
        ((value.dwHighDateTime as u64) << 32) | value.dwLowDateTime as u64
    }

    fn process_identity(pid: u32) -> Option<(u64, String)> {
        let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }.ok()?;
        let mut creation = FILETIME::default();
        let mut exit = FILETIME::default();
        let mut kernel = FILETIME::default();
        let mut user = FILETIME::default();
        let times =
            unsafe { GetProcessTimes(process, &mut creation, &mut exit, &mut kernel, &mut user) };
        let mut buffer = vec![0_u16; 32768];
        let mut length = buffer.len() as u32;
        let image = unsafe {
            QueryFullProcessImageNameW(
                process,
                PROCESS_NAME_WIN32,
                PWSTR(buffer.as_mut_ptr()),
                &mut length,
            )
        };
        unsafe {
            let _ = CloseHandle(process);
        }
        if times.is_err() || image.is_err() {
            return None;
        }
        // FILETIME is 100 ns since 1601-01-01; the manifest uses Unix seconds
        // on every platform and tolerates only the sampler's one-second
        // display precision.
        let unix_seconds = filetime_value(creation)
            .checked_div(10_000_000)?
            .checked_sub(11_644_473_600)?;
        let path = String::from_utf16_lossy(&buffer[..length as usize]);
        let executable = path.rsplit(['\\', '/']).next()?.to_string();
        Some((unix_seconds, executable))
    }

    fn invalid_ownership(reason: &str) -> OwnershipStatus {
        OwnershipStatus {
            reasons: vec![reason.to_string()],
            ..Default::default()
        }
    }

    fn ownership_status(job: Option<&JobSample>, manifest_path: Option<&Path>) -> OwnershipStatus {
        let Some(job) = job else {
            return invalid_ownership("owned_job_missing");
        };
        if !job.process_list_complete {
            return invalid_ownership("owned_job_process_list_incomplete");
        }
        let Some(path) = manifest_path else {
            return invalid_ownership("ownership_manifest_missing");
        };
        let bytes = match fs::read(path) {
            Ok(bytes) => bytes,
            Err(_) => return invalid_ownership("ownership_manifest_unreadable"),
        };
        let manifest: Value = match serde_json::from_slice(&bytes) {
            Ok(Value::Object(manifest)) => Value::Object(manifest),
            _ => return invalid_ownership("ownership_manifest_not_object"),
        };
        if manifest.get("schema_version").and_then(Value::as_u64) != Some(1) {
            return invalid_ownership("ownership_manifest_schema_unsupported");
        }
        let owner_id = match manifest.get("owner_id").and_then(Value::as_str) {
            Some(value) if !value.is_empty() => value.to_string(),
            _ => return invalid_ownership("ownership_manifest_owner_id_invalid"),
        };
        let generation = match manifest.get("generation").and_then(Value::as_u64) {
            Some(value) if value > 0 => value,
            _ => return invalid_ownership("ownership_manifest_generation_invalid"),
        };
        let members = match manifest.get("processes").and_then(Value::as_array) {
            Some(value) if !value.is_empty() => value,
            _ => return invalid_ownership("ownership_manifest_processes_empty"),
        };
        let allowed_roles = [
            "app",
            "capture_helper",
            "helper",
            "ollama",
            "resource_monitor",
            "sidecar",
            "webview",
            "whisper",
        ];
        let job_pids: HashSet<u32> = job.process_ids.iter().copied().collect();
        let mut active_pids = HashSet::new();
        let mut instances = HashMap::new();
        let mut processes = Vec::new();
        let mut reasons = Vec::new();

        for member in members {
            let instance = member.get("instance_id").and_then(Value::as_str);
            let pid = member.get("pid").and_then(Value::as_u64);
            let role = member.get("role").and_then(Value::as_str);
            let executable = member.get("executable").and_then(Value::as_str);
            let start = member.get("start_time_unix_s").and_then(Value::as_u64);
            let tracking = member.get("tracking").and_then(Value::as_str);
            let state = member.get("state").and_then(Value::as_str);
            let valid = instance.is_some_and(|value| !value.is_empty())
                && pid.is_some_and(|value| value > 1 && value <= u32::MAX as u64)
                && role.is_some_and(|value| allowed_roles.contains(&value))
                && executable.is_some_and(|value| {
                    !value.is_empty() && !value.contains('/') && !value.contains('\\')
                })
                && start.is_some_and(|value| value > 0)
                && matches!(tracking, Some("descendant" | "explicit"))
                && matches!(state, Some("running" | "exited"));
            if !valid {
                reasons.push("ownership_manifest_member_invalid".to_string());
                continue;
            }
            let instance = instance.unwrap();
            if instances.insert(instance, member).is_some() {
                reasons.push(format!(
                    "ownership_manifest_instance_id_duplicate:{instance}"
                ));
                continue;
            }
            let pid = pid.unwrap() as u32;
            if state == Some("running") {
                if !active_pids.insert(pid) {
                    reasons.push(format!("ownership_manifest_active_pid_duplicate:{pid}"));
                    continue;
                }
                if !job_pids.contains(&pid) {
                    reasons.push(format!("owned_process_missing_or_escaped:{instance}:{pid}"));
                    continue;
                }
                match process_identity(pid) {
                    Some((actual_start, actual_executable))
                        if actual_start.abs_diff(start.unwrap()) <= 1
                            && actual_executable == executable.unwrap() =>
                    {
                        processes.push(json!({
                            "instance_id": instance,
                            "pid": pid,
                            "role": role.unwrap(),
                            "executable": actual_executable,
                            "start_time_unix_s": actual_start,
                        }));
                    }
                    Some((actual_start, _)) if actual_start.abs_diff(start.unwrap()) > 1 => {
                        reasons.push(format!("owned_process_identity_mismatch:{instance}:{pid}"));
                    }
                    Some(_) => {
                        reasons.push(format!(
                            "owned_process_executable_mismatch:{instance}:{pid}"
                        ));
                    }
                    None => {
                        reasons.push(format!("owned_process_unqueryable:{instance}:{pid}"));
                    }
                }
            } else {
                if member
                    .get("exit_epoch_ms")
                    .and_then(Value::as_u64)
                    .is_none()
                    || member.get("exit_status").and_then(Value::as_str).is_none()
                {
                    reasons.push(format!("ownership_manifest_exit_invalid:{instance}"));
                }
                if job_pids.contains(&pid)
                    && process_identity(pid)
                        .is_some_and(|(actual_start, _)| actual_start.abs_diff(start.unwrap()) <= 1)
                {
                    reasons.push(format!(
                        "owned_process_marked_exited_but_running:{instance}:{pid}"
                    ));
                }
            }
        }
        for pid in job_pids.difference(&active_pids) {
            reasons.push(format!("undeclared_owned_job_process:{pid}"));
        }
        if active_pids.len() != job.active_processes as usize {
            reasons.push(format!(
                "owned_job_active_count_mismatch:{}!={}",
                job.active_processes,
                active_pids.len()
            ));
        }
        // Job accounting sees even a very short-lived child that could begin
        // and exit between PID-list samples.  Its exited ledger entry must
        // remain in the manifest, otherwise the aggregate is not attributable.
        if members.len() != job.total_processes as usize {
            reasons.push(format!(
                "owned_job_lifetime_count_mismatch:{}!={}",
                job.total_processes,
                members.len()
            ));
        }
        OwnershipStatus {
            valid: reasons.is_empty(),
            owner_id: Some(owner_id),
            generation: Some(generation),
            reasons,
            processes,
        }
    }

    fn memory_status() -> Result<MEMORYSTATUSEX> {
        let mut status = MEMORYSTATUSEX {
            dwLength: size_of::<MEMORYSTATUSEX>() as u32,
            ..Default::default()
        };
        unsafe { GlobalMemoryStatusEx(&mut status) }
            .ok()
            .context("GlobalMemoryStatusEx")?;
        Ok(status)
    }

    fn power_status() -> Result<SYSTEM_POWER_STATUS> {
        let mut status = SYSTEM_POWER_STATUS::default();
        unsafe { GetSystemPowerStatus(&mut status) }.context("GetSystemPowerStatus")?;
        Ok(status)
    }

    fn pressure(memory_load: u32, available_bytes: u64) -> &'static str {
        // Windows does not expose macOS-style pressure/thermal labels. This is
        // an explicit memory-admission signal; thermal_state remains unknown.
        if memory_load >= 95 || available_bytes < 512 * 1024 * 1024 {
            "critical"
        } else if memory_load >= 88 || available_bytes < 1024 * 1024 * 1024 {
            "serious"
        } else if memory_load >= 78 || available_bytes < 2 * 1024 * 1024 * 1024 {
            "fair"
        } else {
            "nominal"
        }
    }

    pub fn run() -> Result<()> {
        let args: Vec<_> = std::env::args_os().skip(1).collect();
        let manifest_path = match args.as_slice() {
            [] => None,
            [flag, path] if flag == "--ownership-manifest" && !path.is_empty() => {
                Some(PathBuf::from(path))
            }
            _ => anyhow::bail!("usage: malbit-resource-monitor [--ownership-manifest PATH]"),
        };
        let running = Arc::new(AtomicBool::new(true));
        let signal = Arc::clone(&running);
        ctrlc::set_handler(move || signal.store(false, Ordering::SeqCst))?;
        let stdout = io::stdout();
        let mut output = stdout.lock();
        let mut previous_cpu: Option<(u64, Instant)> = None;
        while running.load(Ordering::SeqCst) {
            let memory = memory_status()?;
            let power = power_status()?;
            let timestamp_ms = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_millis();
            let ac_power = match power.ACLineStatus {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            };
            let battery_percent = if power.BatteryLifePercent <= 100 {
                Some(power.BatteryLifePercent)
            } else {
                None
            };
            // Opened per sample and closed at once: the app's job kills the engines when
            // its last handle closes, so a handle held here would leave them running.
            let job = job_sample(open_owned_job().as_ref());
            let ownership = ownership_status(job.as_ref(), manifest_path.as_deref());
            let now = Instant::now();
            let process_tree_cpu_percent = ownership.valid.then_some(()).and_then(|_| {
                let sample = job.as_ref()?;
                let previous = previous_cpu.replace((sample.total_cpu_100ns, now));
                let (last_cpu, last_time) = previous?;
                let wall_100ns = now.duration_since(last_time).as_secs_f64() * 10_000_000.0;
                if wall_100ns <= 0.0 || sample.total_cpu_100ns < last_cpu {
                    return None;
                }
                Some((sample.total_cpu_100ns - last_cpu) as f64 / wall_100ns * 100.0)
            });
            if !ownership.valid {
                previous_cpu = None;
            }
            let ownership_reason = (!ownership.valid).then(|| ownership.reasons.join(","));
            let sample = json!({
                "schema_version": 1,
                "timestamp_ms": timestamp_ms,
                "platform": "windows",
                // No supported Windows API provides a trustworthy package
                // thermal state. Never fabricate nominal or zero power.
                "thermal_state": "unknown",
                "thermal_measurement_available": false,
                "pressure_state": pressure(memory.dwMemoryLoad, memory.ullAvailPhys),
                "memory_load_percent": memory.dwMemoryLoad,
                "available_physical_bytes": memory.ullAvailPhys,
                "available_physical_memory": memory.ullAvailPhys,
                "total_physical_bytes": memory.ullTotalPhys,
                "available_pagefile_bytes": memory.ullAvailPageFile,
                "ac_power": ac_power,
                "power_source": ac_power.map(|value| if value { "ac" } else { "battery" }),
                "memory_pressure": pressure(memory.dwMemoryLoad, memory.ullAvailPhys),
                "low_power_mode": power.SystemStatusFlag == 1,
                "battery_percent": battery_percent,
                "package_power_w": null,
                "process_tree_measurement_available": ownership.valid,
                "process_tree_complete": ownership.valid,
                "process_tree_cpu_percent": process_tree_cpu_percent,
                "process_tree_rss_bytes": ownership.valid.then(|| {
                    job.as_ref().and_then(|value| value.rss_bytes)
                }).flatten(),
                "process_tree_peak_rss_bytes": ownership.valid.then(|| {
                    job.as_ref().map(|value| value.peak_rss_bytes)
                }).flatten(),
                "process_count": ownership.valid.then(|| {
                    job.as_ref().map(|value| value.active_processes)
                }).flatten(),
                "job_cpu_time_100ns": job.as_ref().map(|value| value.total_cpu_100ns),
                "process_list_complete": job.as_ref().map(|value| value.process_list_complete),
                "owned_processes": ownership.processes,
                "ownership_owner_id": ownership.owner_id,
                "ownership_generation": ownership.generation,
                "ownership_invalid_reasons": ownership.reasons,
                "invalid_reason": ownership_reason,
            });
            serde_json::to_writer(&mut output, &sample)?;
            output.write_all(b"\n")?;
            output.flush()?;
            thread::sleep(Duration::from_secs(1));
        }
        Ok(())
    }
}
