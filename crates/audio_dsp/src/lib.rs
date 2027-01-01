//! Shared timestamp-clocked ASRC + upstream WebRTC AEC3 port.
//! Inputs are recognition projections AFTER raw archival; no device or file I/O.
use aec3::voip::VoipAec3;
use rubato::{FastFixedOut, PolynomialDegree, Resampler};
use std::collections::VecDeque;

pub const FRAME: usize = 160;
const MAX_QUEUE: usize = 16_000;

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct Telemetry {
    pub erle_db: f64,
    pub estimated_delay_ms: f64,
    pub clock_drift_ppm: f64,
    pub aec_active: u64,
    pub overruns: u64,
    pub underruns: u64,
}

#[derive(Default)]
struct Clock {
    anchor: Option<u64>,
    last: Option<u64>,
    samples: u64,
    rate: f64,
}
impl Clock {
    fn observe(&mut self, ns: u64) -> Result<(), &'static str> {
        if self.last.is_some_and(|last| ns <= last) {
            return Err("nonmonotonic capture timestamp");
        }
        let anchor = *self.anchor.get_or_insert(ns);
        if ns - anchor >= 1_000_000_000 {
            self.rate = self.samples as f64 * 1e9 / (ns - anchor) as f64;
        }
        self.samples += FRAME as u64;
        self.last = Some(ns);
        Ok(())
    }
}

pub struct AudioDsp {
    aec: VoipAec3,
    asrc: FastFixedOut<f32>,
    render_clock: Clock,
    capture_clock: Clock,
    render: VecDeque<f32>,
    input: Vec<f32>,
    resampled: Vec<Vec<f32>>,
    telemetry: Telemetry,
    isolated: bool,
}
impl AudioDsp {
    pub fn new() -> Result<Self, String> {
        let aec = VoipAec3::builder(16_000, 1, 1)
            .enable_high_pass(true)
            .enable_noise_suppression(false)
            .build()
            .map_err(|e| e.to_string())?;
        let asrc = FastFixedOut::new(1., 1.001, PolynomialDegree::Septic, FRAME, 1)
            .map_err(|e| e.to_string())?;
        let resampled = asrc.output_buffer_allocate(true);
        Ok(Self {
            aec,
            asrc,
            render_clock: Clock::default(),
            capture_clock: Clock::default(),
            render: VecDeque::with_capacity(MAX_QUEUE),
            input: Vec::with_capacity(FRAME + 16),
            resampled,
            telemetry: Telemetry::default(),
            isolated: false,
        })
    }
    pub fn set_isolated(&mut self, isolated: bool) {
        self.isolated = isolated;
    }
    pub fn telemetry(&self) -> Telemetry {
        self.telemetry
    }
    pub fn push_render(&mut self, frame: &[f32; FRAME], ns: u64) -> Result<(), String> {
        if self.render.len() + FRAME > MAX_QUEUE {
            self.telemetry.overruns += 1;
            return Err("render reference overrun".into());
        }
        self.render_clock.observe(ns)?;
        self.render.extend(frame);
        Ok(())
    }
    pub fn process_capture(
        &mut self,
        frame: &[f32; FRAME],
        ns: u64,
    ) -> Result<[f32; FRAME], String> {
        self.capture_clock.observe(ns)?;
        if self.render_clock.rate > 0. && self.capture_clock.rate > 0. {
            let ratio = self.capture_clock.rate / self.render_clock.rate;
            if !(0.999..=1.001).contains(&ratio) {
                return Err("clock skew exceeds 1000 ppm".into());
            }
            self.telemetry.clock_drift_ppm = (ratio - 1.) * 1e6;
            self.asrc
                .set_resample_ratio(ratio, true)
                .map_err(|e| e.to_string())?;
        }
        let needed = self.asrc.input_frames_next();
        if self.render.len() < needed {
            self.telemetry.underruns += 1;
            self.telemetry.aec_active = 0;
            return Ok(*frame);
        }
        self.input.clear();
        self.input.extend(self.render.drain(..needed));
        self.asrc
            .process_into_buffer(&[&self.input], &mut self.resampled, None)
            .map_err(|e| e.to_string())?;
        self.aec
            .handle_render_frame(&self.resampled[0])
            .map_err(|e| e.to_string())?;
        let mut output = [0.; FRAME];
        let metrics = self
            .aec
            .process_capture_frame(frame, false, &mut output)
            .map_err(|e| e.to_string())?;
        self.telemetry.erle_db = metrics.echo_return_loss_enhancement;
        self.telemetry.estimated_delay_ms = metrics.delay_ms as f64;
        self.telemetry.aec_active = u64::from(!self.isolated);
        if self.isolated {
            Ok(*frame)
        } else {
            Ok(output)
        }
    }
}

// The bridge owns one instance on the serialized sidecar event loop. Exact
// fixed-size buffers keep malformed transport lengths outside this boundary.
#[no_mangle]
pub extern "C" fn malbit_dsp_new() -> *mut AudioDsp {
    AudioDsp::new()
        .map(|dsp| Box::into_raw(Box::new(dsp)))
        .unwrap_or(std::ptr::null_mut())
}
/// # Safety
/// `dsp` must be a live pointer returned by malbit_dsp_new, freed exactly once.
#[no_mangle]
pub unsafe extern "C" fn malbit_dsp_free(dsp: *mut AudioDsp) {
    if !dsp.is_null() {
        drop(Box::from_raw(dsp));
    }
}
/// # Safety
/// All pointers must be live, aligned and nonoverlapping; sample buffers contain 160 f32 values.
#[no_mangle]
pub unsafe extern "C" fn malbit_dsp_frame(
    dsp: *mut AudioDsp,
    channel: u32,
    ns: u64,
    input: *const [f32; FRAME],
    output: *mut [f32; FRAME],
    telemetry: *mut Telemetry,
) -> i32 {
    if dsp.is_null() || input.is_null() || output.is_null() || telemetry.is_null() {
        return -1;
    }
    let dsp = &mut *dsp;
    let result = match channel {
        0 => dsp
            .process_capture(&*input, ns)
            .map(|cleaned| *output = cleaned),
        1 => dsp.push_render(&*input, ns),
        _ => return -1,
    };
    *telemetry = dsp.telemetry();
    if result.is_ok() {
        0
    } else {
        -2
    }
}
