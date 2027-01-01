//! Unregistered bounded account wire DATA, not source/account authority.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Query { Current, Named(String) }
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Refused;
struct Parser<'a> { bytes: &'a [u8], at: usize }
impl Parser<'_> {
    fn whitespace(&mut self) {
        while matches!(self.bytes.get(self.at), Some(b' ' | b'\t' | b'\r' | b'\n')) { self.at += 1; }
    }
    fn consume(&mut self, expected: u8) -> Result<(), Refused> {
        self.whitespace();
        if self.bytes.get(self.at) != Some(&expected) { return Err(Refused); }
        self.at += 1;
        Ok(())
    }
    fn hex(&mut self) -> Result<u32, Refused> {
        let mut value = 0;
        for _ in 0..4 {
            let byte = *self.bytes.get(self.at).ok_or(Refused)?;
            let digit = match byte { b'0'..=b'9' => byte - b'0', b'a'..=b'f' => byte - b'a' + 10,
                b'A'..=b'F' => byte - b'A' + 10, _ => return Err(Refused) };
            self.at += 1;
            value = value * 16 + u32::from(digit);
        }
        Ok(value)
    }
    fn string(&mut self) -> Result<String, Refused> {
        self.consume(b'"')?;
        let mut out = Vec::new();
        loop {
            let byte = *self.bytes.get(self.at).ok_or(Refused)?;
            self.at += 1;
            match byte {
                b'"' => return String::from_utf8(out).map_err(|_| Refused),
                b'\\' => {
                    let escaped = *self.bytes.get(self.at).ok_or(Refused)?;
                    self.at += 1;
                    match escaped {
                        b'"' | b'\\' | b'/' => out.push(escaped),
                        b'b' => out.push(8), b'f' => out.push(12), b'n' => out.push(10),
                        b'r' => out.push(13), b't' => out.push(9),
                        b'u' => {
                            let mut code = self.hex()?;
                            if (0xd800..=0xdbff).contains(&code) {
                                if self.bytes.get(self.at..self.at + 2) != Some(b"\\u") { return Err(Refused); }
                                self.at += 2;
                                let low = self.hex()?;
                                if !(0xdc00..=0xdfff).contains(&low) { return Err(Refused); }
                                code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                            }
                            let character = char::from_u32(code).ok_or(Refused)?;
                            let mut encoded = [0; 4];
                            out.extend(character.encode_utf8(&mut encoded).as_bytes());
                        }
                        _ => return Err(Refused),
                    }
                }
                0..=31 => return Err(Refused),
                _ => out.push(byte),
            }
        }
    }
}
pub(super) fn parse_framed_request(frame: &[u8]) -> Result<Query, Refused> {
    if frame.len() < 4 { return Err(Refused); }
    let length = u32::from_be_bytes(frame[..4].try_into().map_err(|_| Refused)?) as usize;
    if length == 0 || length > 1024 || frame.len() != length + 4 { return Err(Refused); }
    let bytes = &frame[4..];
    std::str::from_utf8(bytes).map_err(|_| Refused)?;
    let mut parser = Parser { bytes, at: 0 };
    parser.consume(b'{')?;
    let mut fields = Vec::<(String, String)>::new();
    loop {
        let key = parser.string()?;
        if !["schema", "operation", "name"].contains(&key.as_str())
            || fields.iter().any(|(prior, _)| prior == &key) { return Err(Refused); }
        parser.consume(b':')?;
        let value = parser.string()?;
        fields.push((key, value));
        parser.whitespace();
        match parser.bytes.get(parser.at) {
            Some(b',') => { parser.at += 1; }
            Some(b'}') => { parser.at += 1; break; }
            _ => return Err(Refused),
        }
    }
    parser.whitespace();
    if parser.at != bytes.len() { return Err(Refused); }
    let field = |name| fields.iter().find(|(key, _)| key == name).map(|(_, value)| value.as_str());
    if field("schema") != Some("malbit.account-home-request.v1") { return Err(Refused); }
    match field("operation") {
        Some("current-user") if fields.len() == 2 => Ok(Query::Current),
        Some("named-user") if fields.len() == 3 => {
            let name = field("name").ok_or(Refused)?;
            if name.is_empty() || name.len() > 255 || name.contains(['\0', '/']) { return Err(Refused); }
            Ok(Query::Named(name.into()))
        }
        _ => Err(Refused),
    }
}
fn quote(value: &str, out: &mut String) {
    out.push('"');
    for character in value.chars() {
        match character {
            '"' => out.push_str("\\\""), '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"), '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"), '\r' => out.push_str("\\r"), '\t' => out.push_str("\\t"),
            '\0'..='\u{1f}' => { use std::fmt::Write; write!(out, "\\u{:04x}", character as u32).unwrap(); }
            _ => out.push(character),
        }
    }
    out.push('"');
}
pub(super) fn encode_response(query: &Query, uid: u32, euid: u32, home: Option<&str>)
    -> Result<Vec<u8>, Refused> {
    if home.is_some_and(|value| value.len() > 8192 || value.contains('\0')) { return Err(Refused); }
    if let Query::Named(name) = query {
        if name.is_empty() || name.len() > 255 || name.contains(['\0', '/']) { return Err(Refused); }
    }
    let mut body = format!("{{\"euid\":{euid},\"found\":{}", home.is_some());
    if let Some(value) = home { body.push_str(",\"home\":"); quote(value, &mut body); }
    if let Query::Named(name) = query { body.push_str(",\"name\":"); quote(name, &mut body); }
    body.push_str(",\"operation\":");
    quote(match query { Query::Current => "current-user", Query::Named(_) => "named-user" }, &mut body);
    body.push_str(",\"schema\":\"malbit.account-home-response.v1\",\"uid\":");
    body.push_str(&uid.to_string()); body.push('}');
    if body.len() > 8192 { return Err(Refused); }
    let mut frame = (body.len() as u32).to_be_bytes().to_vec();
    frame.extend(body.as_bytes());
    Ok(frame)
}
