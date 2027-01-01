use std::mem::size_of;
use std::process::Child;
use std::sync::OnceLock;
use windows::core::BOOL;
use windows::Win32::Foundation::{CloseHandle, HANDLE};
use windows::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, IsProcessInJob, JobObjectExtendedLimitInformation,
    SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows::Win32::System::Threading::{
    GetCurrentProcess, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SET_QUOTA,
    PROCESS_TERMINATE,
};

struct OwnedJob(HANDLE);
unsafe impl Send for OwnedJob {}
unsafe impl Sync for OwnedJob {}

impl Drop for OwnedJob {
    fn drop(&mut self) {
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

static JOB: OnceLock<Result<OwnedJob, String>> = OnceLock::new();
static JOB_NAME: OnceLock<String> = OnceLock::new();

// WebView2 connects out on its own at launch (Edge config service, DNS-over-HTTPS,
// component updater). Resolve no remote name, and use no proxy that would resolve it.
const WEBVIEW_ARGUMENTS: &str = concat!(
    r#"--host-resolver-rules="MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost""#,
    " --no-proxy-server"
);

// Overwrites on purpose: an inherited value must not be able to lift the block.
// wry's own arguments are kept; WebView2 appends this variable to them.
fn block_webview_network() {
    std::env::set_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", WEBVIEW_ARGUMENTS);
}

pub fn initialize(instance_token: &str) -> Result<(), String> {
    // Before anything can fail, and before Tauri creates the first webview.
    block_webview_network();
    let safe_token: String = instance_token
        .chars()
        .filter(|character| character.is_ascii_alphanumeric() || *character == '-')
        .take(64)
        .collect();
    if safe_token.is_empty() {
        return Err("Windows process-group token is empty".into());
    }
    let name = format!(r"Local\Malbit-{}-{safe_token}", std::process::id());
    JOB_NAME
        .set(name.clone())
        .map_err(|_| "Windows process group was already initialized".to_string())?;
    // Descendants (including [omitted]-spawned resource monitor) inherit the
    // opaque name and can query aggregate accounting without owning or closing
    // the controlling handle.
    std::env::set_var("MALBIT_JOB_NAME", name);
    let handle = job()?;
    // Put the shell itself in the group before it creates children. Windows 11
    // supports nested jobs, so an enterprise launcher/MDM job remains valid.
    // Descendants then inherit membership automatically.
    unsafe { AssignProcessToJobObject(handle, GetCurrentProcess()) }
        .map_err(|error| error.to_string())
}

fn job() -> Result<HANDLE, String> {
    JOB.get_or_init(|| unsafe {
        let name = JOB_NAME
            .get()
            .ok_or_else(|| "Windows process group is not initialized".to_string())?;
        let wide_name = windows::core::HSTRING::from(name);
        let handle = CreateJobObjectW(None, &wide_name).map_err(|error| error.to_string())?;
        let mut information = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        information.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(
            handle,
            JobObjectExtendedLimitInformation,
            (&information as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
            size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        )
        .map_err(|error| error.to_string())?;
        Ok(OwnedJob(handle))
    })
    .as_ref()
    .map(|owned| owned.0)
    .map_err(Clone::clone)
}

pub fn contain_child(child: &Child) -> Result<(), String> {
    let job = job()?;
    unsafe {
        let process = OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SET_QUOTA | PROCESS_TERMINATE,
            false,
            child.id(),
        )
        .map_err(|error| error.to_string())?;
        let mut is_member = BOOL::default();
        let result = IsProcessInJob(process, Some(job), &mut is_member)
            .map_err(|error| error.to_string())
            .and_then(|_| {
                if is_member.as_bool() {
                    Ok(())
                } else {
                    AssignProcessToJobObject(job, process).map_err(|error| error.to_string())
                }
            });
        let _ = CloseHandle(process);
        result
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_inherited_webview_argument_cannot_lift_the_network_block() {
        std::env::set_var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "--user-value");
        super::block_webview_network();
        let applied = std::env::var("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS").unwrap();
        assert_eq!(applied, super::WEBVIEW_ARGUMENTS);
        assert!(applied.contains("MAP * ~NOTFOUND") && applied.contains("--no-proxy-server"));
    }

    /// The sidecar allows `https://tauri.localhost`, not `http://`, so Windows
    /// overrides the window. The override replaces the whole array, so it must
    /// otherwise match the base window.
    #[test]
    fn windows_window_is_the_base_window_on_the_https_origin() {
        let parse = |text| serde_json::from_str::<serde_json::Value>(text).unwrap();
        let mut expected = parse(include_str!("../../tauri.conf.json"))["app"]["windows"].clone();
        expected[0]["useHttpsScheme"] = true.into();
        // the page draws its own edge; Windows' shadow would add a second one
        expected[0]["shadow"] = false.into();
        let windows = parse(include_str!("../../tauri.windows.conf.json"));
        assert_eq!(windows["app"]["windows"], expected);
    }
}
