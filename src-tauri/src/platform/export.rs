//! Native private staging and descriptor-relative publication of local exports.
mod diagnostics;
pub(crate) use diagnostics::create_private_diagnostics_dir;
#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) use diagnostics::stage_diagnostics_archive;

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub(crate) use unix::{publish_unique, ExportDirectory};
