//! Unregistered closed argument DATA parser. Does not authorize a launcher,
//! descriptor, bundle or account lookup. No production mode is activated.
use std::ffi::OsString;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum AccountControl {
    Reader,
    Guardian { fd: i32 },
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct InvalidAccountControl;

pub(super) fn select_account_control_arguments(
    arguments: &[OsString],
) -> Result<Option<AccountControl>, InvalidAccountControl> {
    let marker = arguments.first().and_then(|value| value.to_str());
    match marker {
        Some("--malbit-account-reader") => {
            if arguments.len() != 1 { return Err(InvalidAccountControl); }
            Ok(Some(AccountControl::Reader))
        }
        Some("--malbit-account-guardian") => {
            if arguments.len() != 2 { return Err(InvalidAccountControl); }
            let value = arguments[1].to_str().ok_or(InvalidAccountControl)?;
            let bytes = value.as_bytes();
            if bytes.is_empty() || bytes.len() > 10 || bytes[0] == b'0'
                || !bytes.iter().all(u8::is_ascii_digit) {
                return Err(InvalidAccountControl);
            }
            let fd: i32 = value.parse().map_err(|_| InvalidAccountControl)?;
            if fd < 3 { return Err(InvalidAccountControl); }
            Ok(Some(AccountControl::Guardian { fd }))
        }
        _ => Ok(None), // Existing non-account mode dispatch remains separate.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }
    #[test]
    fn reader_is_zero_forwarded_arguments() {
        assert_eq!(select_account_control_arguments(&args(&["--malbit-account-reader"])),
                   Ok(Some(AccountControl::Reader)));
        for value in ["0", "--", "../helper.py", "--malbit-sidecar"] {
            assert_eq!(select_account_control_arguments(&args(&[
                "--malbit-account-reader", value])), Err(InvalidAccountControl));
        }
    }
    #[test]
    fn guardian_fd_is_canonical_positive_nonstdio_i32() {
        for (value, fd) in [("3", 3), ("2147483647", i32::MAX)] {
            assert_eq!(select_account_control_arguments(&args(&[
                "--malbit-account-guardian", value])), Ok(Some(AccountControl::Guardian { fd })));
        }
        for value in ["", "0", "1", "2", "-3", "+3", "03", "3 ", " 3",
                      "3\0", "2147483648", "18446744073709551616", "3/4", "٣"] {
            assert_eq!(select_account_control_arguments(&args(&[
                "--malbit-account-guardian", value])), Err(InvalidAccountControl));
        }
        for values in [args(&["--malbit-account-guardian"]),
                       args(&["--malbit-account-guardian", "3", "4"])] {
            assert_eq!(select_account_control_arguments(&values), Err(InvalidAccountControl));
        }
    }
    #[test]
    fn non_account_dispatch_is_not_claimed_as_account_authority() {
        assert_eq!(select_account_control_arguments(&[]), Ok(None));
        assert_eq!(select_account_control_arguments(&args(&["--malbit-model-manager"])), Ok(None));
    }
}
