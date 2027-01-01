//! Unregistered closed reader operation; parent owns deadline and consuming reap.
//! No process/environment selection or production launcher registration here.
use std::io::{Read, Write};
use super::minutes_native_account_protocol::{parse_framed_request, encode_response};
use super::minutes_native_account_lookup;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Refused;

fn request(input: &mut impl Read) -> Result<super::minutes_native_account_protocol::Query, Refused> {
    let mut header = [0u8; 4];
    input.read_exact(&mut header).map_err(|_| Refused)?;
    let length = u32::from_be_bytes(header) as usize;
    if length == 0 || length > 1024 { return Err(Refused); }
    let mut frame = Vec::with_capacity(length + 4);
    frame.extend(header);
    frame.resize(length + 4, 0);
    input.read_exact(&mut frame[4..]).map_err(|_| Refused)?;
    let mut trailing = [0u8; 1];
    // A stalled sender can block here; owned parent must enforce its deadline.
    loop {
        match input.read(&mut trailing) {
            Ok(0) => break,
            Ok(_) => return Err(Refused),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(Refused),
        }
    }
    parse_framed_request(&frame).map_err(|_| Refused)
}

pub(super) fn run(args: &[std::ffi::OsString], input: &mut impl Read,
                  output: &mut impl Write) -> Result<(), Refused> {
    if !args.is_empty() { return Err(Refused); }
    // Complete frame AND closed stdin before any actual account lookup.
    let query = request(input)?;
    let observation = minutes_native_account_lookup::lookup(&query).map_err(|_| Refused)?;
    let response = encode_response(&query, observation.uid, observation.euid,
                                  observation.home.as_deref()).map_err(|_| Refused)?;
    output.write_all(&response).map_err(|_| Refused)?;
    output.flush().map_err(|_| Refused)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    fn frame() -> Vec<u8> {
        let body = br#"{"schema":"malbit.account-home-request.v1","operation":"current-user"}"#;
        let mut bytes = (body.len() as u32).to_be_bytes().to_vec();
        bytes.extend(body);
        bytes
    }
    #[test]
    fn full_closed_request_and_trailing_byte_refusal() {
        assert_eq!(request(&mut Cursor::new(frame())), Ok(super::super::minutes_native_account_protocol::Query::Current));
        let mut bytes = frame(); bytes.push(0);
        assert_eq!(request(&mut Cursor::new(bytes)), Err(Refused));
    }
    #[test]
    fn short_and_overlong_request_refuse_without_output() {
        for bytes in [vec![], vec![0, 0, 0, 1], vec![0, 0, 4, 1], vec![0, 0, 0, 0]] {
            let mut output = Vec::new();
            assert_eq!(run(&[], &mut Cursor::new(bytes), &mut output), Err(Refused));
            assert!(output.is_empty());
        }
    }
    #[test]
    fn extra_args_refuse_before_touching_streams() {
        struct Forbidden;
        impl Read for Forbidden {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> { panic!("unexpected read") }
        }
        let mut output = Vec::new();
        assert_eq!(run(&["unexpected".into()], &mut Forbidden, &mut output), Err(Refused));
        assert!(output.is_empty());
    }
}
