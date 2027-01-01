//! Unregistered same-launcher account modules. Existing main does not call this.
//! Guardian launch must not fall through into Python sidecar mode while absent.
#[path = "minutes_account_launch_data.rs"]
mod minutes_account_launch_data;
#[path = "minutes_native_account_protocol.rs"]
mod minutes_native_account_protocol;
#[path = "minutes_native_account_lookup.rs"]
mod minutes_native_account_lookup;
#[path = "minutes_native_account_reader.rs"]
mod minutes_native_account_reader;
#[path = "minutes_native_account_process.rs"]
mod minutes_native_account_process;
#[path = "minutes_native_account_custody.rs"]
mod minutes_native_account_custody;
#[path = "minutes_native_account_guardian.rs"]
mod minutes_native_account_guardian;

pub(super) enum Dispatch { Existing, AccountExit(i32) }

pub(super) fn dispatch(arguments: &[std::ffi::OsString]) -> Dispatch {
    use minutes_account_launch_data::{select_account_control_arguments, AccountControl};
    match select_account_control_arguments(arguments) {
        Ok(None) => Dispatch::Existing,
        Err(_) => Dispatch::AccountExit(64),
        Ok(Some(AccountControl::Guardian { fd })) => {
            #[cfg(target_os = "macos")]
            { Dispatch::AccountExit(if minutes_native_account_guardian::run(fd).is_ok() { 0 } else { 65 }) }
            #[cfg(not(target_os = "macos"))]
            { let _ = fd; Dispatch::AccountExit(69) }
        }
        Ok(Some(AccountControl::Reader)) => {
            if minutes_native_account_process::reader_term_default().is_err() {
                return Dispatch::AccountExit(65);
            }
            let mut input = std::io::stdin().lock();
            let mut output = std::io::stdout().lock();
            let code = if minutes_native_account_reader::run(&[], &mut input, &mut output).is_ok() {
                0
            } else { 65 };
            Dispatch::AccountExit(code)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unimplemented_guardian_cannot_fall_through_to_python() {
        // Valid guardian dispatch performs actual owned OS I/O; never invoke
        // numeric FD3 in a unit test as if it were an authenticated endpoint.
        assert!(matches!(dispatch(&["--malbit-account-guardian".into(), "03".into()]),
                         Dispatch::AccountExit(64)));
        assert!(matches!(dispatch(&["--malbit-account-reader".into(), "extra".into()]),
                         Dispatch::AccountExit(64)));
        assert!(matches!(dispatch(&["--malbit-model-manager".into()]), Dispatch::Existing));
    }
}
