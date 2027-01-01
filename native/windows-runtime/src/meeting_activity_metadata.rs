//! Pure metadata admission/aggregation. No process, audio or device access.

pub const MAX_SESSIONS: usize = 1024;
pub const MAX_ENDPOINTS: u32 = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ProcessInstance {
    pub pid: u32,
    pub created: u64,
}

#[derive(Debug)]
pub struct Configuration {
    pub generation: u64,
    pub owner: u32,
    pub excluded: Vec<ProcessInstance>,
}

fn decimal(value: &str) -> Result<u64, ()> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(());
    }
    value.parse().map_err(|_| ())
}

impl Configuration {
    pub fn parse(args: &[String]) -> Result<Self, ()> {
        if args.len() != 7 || args[0] != "--enable"
            || args.iter().map(|arg| arg.len() + 1).sum::<usize>() > 4096
        {
            return Err(());
        }
        let (mut generation, mut owner, mut excluded) = (None, None, None);
        for pair in args[1..].chunks_exact(2) {
            match pair[0].as_str() {
                "--generation" if generation.is_none() => generation = Some(decimal(&pair[1])?),
                "--owner-pid" if owner.is_none() => {
                    let pid = u32::try_from(decimal(&pair[1])?).map_err(|_| ())?;
                    if pid <= 1 { return Err(()); }
                    owner = Some(pid);
                }
                "--exclude-processes" if excluded.is_none() => {
                    let mut instances = Vec::new();
                    for raw in pair[1].split(',') {
                        let (pid, created) = raw.split_once(':').ok_or(())?;
                        let pid = u32::try_from(decimal(pid)?).map_err(|_| ())?;
                        let created = decimal(created)?;
                        if pid <= 1 || created == 0 || instances.len() == 64
                            || instances.iter().any(|entry: &ProcessInstance| entry.pid == pid)
                        {
                            return Err(());
                        }
                        instances.push(ProcessInstance { pid, created });
                    }
                    excluded = Some(instances);
                }
                _ => return Err(()),
            }
        }
        let owner = owner.ok_or(())?;
        let excluded = excluded.ok_or(())?;
        if !excluded.iter().any(|entry| entry.pid == owner) { return Err(()); }
        Ok(Self { generation: generation.ok_or(())?, owner, excluded })
    }
}

#[derive(Clone, Copy)]
pub enum SessionState { Active, Inactive, Expired, Unknown }

#[derive(Clone, Copy)]
pub struct SessionMetadata {
    pub single_process_pid: Option<u32>,
    pub state: SessionState,
}

/// Positive success statuses can mean a shared session's initial creator PID.
pub fn single_process_pid(status: i32, pid: u32) -> Option<u32> {
    (status == 0 && pid > 0).then_some(pid)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Activity { Active, Idle, Unavailable }

/// Native metadata calls may stall. Only their completed observation can be
/// admitted as current; a pre-call clock check alone cannot establish this.
pub fn admit_snapshot(activity: Activity, started_ms: u64, completed_ms: u64) -> Activity {
    if completed_ms < started_ms || completed_ms - started_ms > 2500 {
        Activity::Unavailable
    } else {
        activity
    }
}

impl Activity {
    pub fn frame(self, generation: u64) -> String {
        let (state, app) = match self {
            Self::Active => ("active", "unknown"),
            Self::Idle => ("idle", "none"),
            Self::Unavailable => ("unavailable", "none"),
        };
        format!("{{\"version\":\"1\",\"generation\":\"{generation}\",\"state\":\"{state}\",\"app_kind\":\"{app}\"}}\n")
    }
}

pub fn classify_snapshot(
    complete: bool, exclusions_valid: bool, sessions: &[SessionMetadata], excluded: &[u32],
) -> Activity {
    if !complete || !exclusions_valid || sessions.len() > MAX_SESSIONS {
        return Activity::Unavailable;
    }
    let mut active = false;
    for session in sessions {
        let Some(pid) = session.single_process_pid.filter(|pid| *pid > 0) else {
            return Activity::Unavailable;
        };
        match session.state {
            SessionState::Unknown => return Activity::Unavailable,
            SessionState::Active if !excluded.contains(&pid) => active = true,
            _ => {}
        }
    }
    if active { Activity::Active } else { Activity::Idle }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delayed_or_backward_snapshot_never_emits_fresh_activity() {
        for activity in [Activity::Active, Activity::Idle] {
            assert_eq!(admit_snapshot(activity, 100, 2600), activity);
            assert_eq!(admit_snapshot(activity, 100, 2601), Activity::Unavailable);
            assert_eq!(admit_snapshot(activity, 100, 99), Activity::Unavailable);
            assert_eq!(admit_snapshot(activity, 100, u64::MAX), Activity::Unavailable);
        }
        assert_eq!(admit_snapshot(Activity::Unavailable, 100, 100), Activity::Unavailable);
    }

    fn args() -> Vec<String> {
        ["--enable", "--generation", "7", "--owner-pid", "20",
         "--exclude-processes", "20:100,21:101"]
            .into_iter().map(str::to_owned).collect()
    }

    #[test]
    fn configuration_requires_explicit_bounded_process_instances() {
        let config = Configuration::parse(&args()).unwrap();
        assert_eq!(config.generation, 7);
        assert_eq!(config.owner, 20);
        assert_eq!(config.excluded.len(), 2);
        assert_eq!(config.excluded[1], ProcessInstance { pid: 21, created: 101 });
        for raw in ["", "20", "20:0", "0:100", "1:100", "20:-1", "20:1:2",
                    "20:100,20:101", "20:100,20:100", "21:100", "20:100,",
                    "20:100,21:18446744073709551616"] {
            let mut input = args();
            input[6] = raw.into();
            assert!(Configuration::parse(&input).is_err(), "{raw}");
        }
        let mut input = args();
        input[6] = (20..85).map(|pid| format!("{pid}:100")).collect::<Vec<_>>().join(",");
        assert!(Configuration::parse(&input).is_err());
    }

    #[test]
    fn configuration_has_no_implicit_enable_or_unknown_switches() {
        for index in [0, 1, 3, 5] {
            let mut input = args();
            input[index] = "--capture".into();
            assert!(Configuration::parse(&input).is_err());
        }
        let mut input = args();
        input.extend(["--generation".into(), "8".into()]);
        assert!(Configuration::parse(&input).is_err());
        for raw in ["-1", "+1", " 1", "18446744073709551616"] {
            let mut input = args();
            input[2] = raw.into();
            assert!(Configuration::parse(&input).is_err());
        }
        let mut input = args();
        input[6] = "x".repeat(4097);
        assert!(Configuration::parse(&input).is_err());
        assert!(Configuration::parse(&args()[1..]).is_err());
    }

    fn session(pid: Option<u32>, state: SessionState) -> SessionMetadata {
        SessionMetadata { single_process_pid: pid, state }
    }

    #[test]
    fn aggregation_never_turns_partial_or_ambiguous_metadata_into_idle() {
        let active = session(Some(30), SessionState::Active);
        assert_eq!(classify_snapshot(true, true, &[active], &[20]), Activity::Active);
        assert_eq!(classify_snapshot(true, true, &[active], &[30]), Activity::Idle);
        assert_eq!(classify_snapshot(false, true, &[active], &[20]), Activity::Unavailable);
        assert_eq!(classify_snapshot(true, false, &[active], &[20]), Activity::Unavailable);
        for uncertain in [session(None, SessionState::Active), session(Some(0), SessionState::Inactive),
                          session(Some(30), SessionState::Unknown)] {
            assert_eq!(classify_snapshot(true, true, &[active, uncertain], &[20]), Activity::Unavailable);
        }
        assert_eq!(classify_snapshot(true, true, &[], &[20]), Activity::Idle);
        assert_eq!(classify_snapshot(false, true, &[], &[20]), Activity::Unavailable);
        assert_eq!(classify_snapshot(true, true,
            &[session(Some(30), SessionState::Inactive), session(Some(31), SessionState::Expired)], &[20]), Activity::Idle);
        assert_eq!(classify_snapshot(true, true, &vec![active; MAX_SESSIONS + 1], &[20]), Activity::Unavailable);
    }

    #[test]
    fn only_exact_s_ok_allows_pid_exclusion() {
        assert_eq!(single_process_pid(0, 20), Some(20));
        for status in [1, 0x0889000d, -1] {
            assert_eq!(single_process_pid(status, 20), None);
        }
        assert_eq!(single_process_pid(0, 0), None);
    }

    #[test]
    fn emitted_frame_contains_only_existing_metadata_contract() {
        for (activity, state, app) in [(Activity::Active, "active", "unknown"),
            (Activity::Idle, "idle", "none"), (Activity::Unavailable, "unavailable", "none")] {
            let frame = activity.frame(7);
            assert!(frame.len() <= 256 && frame.ends_with('\n'));
            let fields: serde_json::Value = serde_json::from_str(&frame).unwrap();
            assert_eq!(fields.as_object().unwrap().len(), 4);
            assert_eq!(fields["version"], "1");
            assert_eq!(fields["generation"], "7");
            assert_eq!(fields["state"], state);
            assert_eq!(fields["app_kind"], app);
        }
    }
}
