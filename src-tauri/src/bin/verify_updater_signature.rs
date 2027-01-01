use base64::{engine::general_purpose::STANDARD, Engine as _};
use minisign_verify::{PublicKey, Signature};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    env,
    fs::File,
    io::{self, Read},
    path::PathBuf,
};

fn fail(message: impl std::fmt::Display) -> ! {
    eprintln!("updater signature verification failed: {message}");
    std::process::exit(2)
}

fn decode_utf8(value: &[u8], label: &str) -> String {
    String::from_utf8(value.to_vec()).unwrap_or_else(|_| fail(format!("{label} is not UTF-8")))
}

fn main() {
    let mut arguments = env::args_os().skip(1);
    let archive = PathBuf::from(
        arguments
            .next()
            .unwrap_or_else(|| fail("archive path is required")),
    );
    let signature_path = PathBuf::from(
        arguments
            .next()
            .unwrap_or_else(|| fail("signature path is required")),
    );
    if arguments.next().is_some() {
        fail("unknown arguments");
    }

    // The repository authority wrapper writes the exact HEAD-configured value
    // to stdin. It is deliberately not accepted as a path or command-line flag.
    let mut encoded_public_key = String::new();
    io::stdin()
        .read_to_string(&mut encoded_public_key)
        .unwrap_or_else(|error| fail(format!("cannot read public-key authority: {error}")));
    if encoded_public_key.is_empty() {
        fail("public-key authority is empty");
    }
    let public_text = STANDARD
        .decode(encoded_public_key.as_bytes())
        .unwrap_or_else(|error| fail(format!("public key is not Tauri Base64: {error}")));
    let public_text = decode_utf8(&public_text, "decoded public key");
    let public_key = PublicKey::decode(&public_text).unwrap_or_else(|error| {
        fail(format!(
            "decoded public key is not Minisign format: {error}"
        ))
    });
    let key_binary = public_text
        .lines()
        .nth(1)
        .and_then(|line| STANDARD.decode(line.as_bytes()).ok())
        .unwrap_or_else(|| fail("decoded public key has no canonical Minisign key payload"));

    let mut encoded_signature = String::new();
    File::open(&signature_path)
        .and_then(|mut file| file.read_to_string(&mut encoded_signature))
        .unwrap_or_else(|error| fail(format!("cannot read signature snapshot: {error}")));
    if encoded_signature.is_empty() {
        fail("signature snapshot is empty");
    }
    let signature_text = STANDARD
        .decode(encoded_signature.as_bytes())
        .unwrap_or_else(|error| fail(format!("signature is not Tauri Base64: {error}")));
    let signature_text = decode_utf8(&signature_text, "decoded signature");
    let signature = Signature::decode(&signature_text)
        .unwrap_or_else(|error| fail(format!("decoded signature is not Minisign format: {error}")));

    let mut archive_file = File::open(&archive)
        .unwrap_or_else(|error| fail(format!("cannot read archive snapshot: {error}")));
    let mut verifier = public_key
        .verify_stream(&signature)
        .unwrap_or_else(|error| {
            fail(format!(
                "signature is not strict prehashed Tauri v2 Minisign format: {error}"
            ))
        });
    let mut buffer = [0u8; 1024 * 1024];
    loop {
        let count = archive_file
            .read(&mut buffer)
            .unwrap_or_else(|error| fail(format!("cannot stream archive snapshot: {error}")));
        if count == 0 {
            break;
        }
        verifier.update(&buffer[..count]);
    }
    verifier
        .finalize()
        .unwrap_or_else(|error| fail(format!("cryptographic signature mismatch: {error}")));

    let key_fingerprint = format!("{:x}", Sha256::digest(&key_binary));
    println!(
        "{}",
        serde_json::to_string(&json!({
        "algorithm": "minisign-ed25519-prehashed-tauri-v2",
            "key_fingerprint_sha256": key_fingerprint,
            "verified": true
        }))
        .unwrap()
    );
}
