//! Portable capture contract. Native helpers retain the canonical spool and v3
//! transport; consumers project their 16 kHz signed PCM into this DSP view.
use std::path::Path;
use std::process::Command;
#[cfg(target_os = "macos")]
pub(crate) mod macos;
#[cfg(target_os = "macos")]
pub(crate) use macos::CAPTURE_STOP_BUDGET;
#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub(crate) const CAPTURE_STOP_BUDGET: std::time::Duration = std::time::Duration::from_millis(3000);
// Outlasts the Windows helper's own 10 s wait for the sidecar's end-of-audio reply.
#[cfg(target_os = "windows")]
pub(crate) const CAPTURE_STOP_BUDGET: std::time::Duration =
    std::time::Duration::from_millis(12_000);

pub(crate) fn helper_command(channel: AudioChannel, helper: &Path) -> Command {
    #[cfg(target_os = "macos")]
    {
        macos::MacosAudio.command(channel, helper)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = channel;
        Command::new(helper)
    }
}

pub(crate) fn mic_rebind_already_debounced(exit_code: i32, reason: &str) -> bool {
    #[cfg(target_os = "macos")]
    {
        macos::mic_rebind_already_debounced(exit_code, reason)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (exit_code, reason);
        false
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioChannel {
    Mic,
    System,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AudioFrame {
    pub channel: AudioChannel,
    pub pcm_f32: Vec<f32>,
    pub sample_rate: u32,
    pub host_time_ns: u64,
    pub seq: u64,
}
// Native device adapters implement this lifecycle contract independently of PCM delivery.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioEvent {
    DeviceChanged,
    StreamStalled,
    PermissionDenied,
}

pub trait PlatformAudio {
    /// Construct the real helper command. Session/spool/auth admission remains
    /// the supervisor's responsibility before spawn.
    fn command(&self, channel: AudioChannel, helper: &Path) -> Command;
    // Canonical PCM projection contract; native transport consumers may keep raw PCM.
    #[allow(dead_code)]
    fn frame(
        &self,
        channel: AudioChannel,
        pcm_s16le: &[u8],
        host_time_ns: u64,
        seq: u64,
    ) -> Result<AudioFrame, &'static str> {
        if pcm_s16le.len() % 2 != 0 {
            return Err("partial PCM sample");
        }
        Ok(AudioFrame {
            channel,
            pcm_f32: pcm_s16le
                .chunks_exact(2)
                .map(|p| f32::from(i16::from_le_bytes([p[0], p[1]])) / 32768.0)
                .collect(),
            sample_rate: 16_000,
            host_time_ns,
            seq,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn capture_stop_budget_preserves_platform_contract() {
        let expected_ms = if cfg!(target_os = "macos") {
            1400
        } else if cfg!(target_os = "windows") {
            12_000
        } else {
            3000
        };
        assert_eq!(CAPTURE_STOP_BUDGET.as_millis(), expected_ms);
        assert_eq!(crate::capture_owned_stop::STOP_BUDGET, CAPTURE_STOP_BUDGET);
    }

    struct Contract;
    impl PlatformAudio for Contract {
        fn command(&self, _: AudioChannel, helper: &Path) -> Command {
            Command::new(helper)
        }
    }
    #[test]
    fn normalized_frame_preserves_clock_sequence_and_raw_input() {
        assert_eq!(
            helper_command(AudioChannel::Mic, Path::new("mic-capture")).get_program(),
            "mic-capture"
        );
        let raw = [0, 128, 0, 0, 255, 127];
        let frame = Contract.frame(AudioChannel::System, &raw, 42, 9).unwrap();
        assert_eq!(frame.pcm_f32, vec![-1.0, 0.0, 32767.0 / 32768.0]);
        assert_eq!(
            (frame.sample_rate, frame.host_time_ns, frame.seq),
            (16000, 42, 9)
        );
        assert_eq!(raw, [0, 128, 0, 0, 255, 127]);
        assert!(Contract.frame(AudioChannel::Mic, &[1], 0, 0).is_err());
    }
}
