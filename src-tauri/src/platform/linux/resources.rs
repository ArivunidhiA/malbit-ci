use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

pub(crate) fn resource_dir(executable: &Path, product_name: Option<&str>) -> Option<PathBuf> {
    let bin = executable.parent()?;
    if bin.file_name() != Some(OsStr::new("bin")) {
        return Some(bin.join("resources"));
    }

    // Tauri's Debian layout pairs <prefix>/bin with <prefix>/lib/<productName>.
    let name = OsStr::new(product_name?);
    if Path::new(name).file_name() != Some(name) {
        return None;
    }
    let lib = bin.parent()?.join("lib");
    let resources = lib.join(name);
    (fs::symlink_metadata(lib).ok()?.is_dir() && fs::symlink_metadata(&resources).ok()?.is_dir())
        .then_some(resources)
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn checks_packaged_resources_next_to_the_linux_installation_prefix() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("malbit-deb-{}-{stamp}", std::process::id()));
        let executable = root.join("usr/bin/malbit");
        let resources = root.join("usr/lib/Malbit");
        fs::create_dir_all(executable.parent().unwrap()).unwrap();
        fs::create_dir_all(&resources).unwrap();

        let actual = resource_dir(&executable, Some("Malbit"));
        let absent = resource_dir(&executable, Some("OtherMalbit"));
        let parent_escape = resource_dir(&executable, Some("../lib/Malbit"));
        let checkout = resource_dir(&root.join("target/debug/malbit"), None);
        let external = root.join("externally-provided-resources");
        fs::rename(&resources, &external).unwrap();
        symlink(&external, &resources).unwrap();
        let linked = resource_dir(&executable, Some("Malbit"));
        fs::remove_dir_all(&root).unwrap();

        assert_eq!(actual, Some(resources));
        assert_eq!(absent, None);
        assert_eq!(parent_escape, None);
        assert_eq!(linked, None);
        assert_eq!(checkout, Some(root.join("target/debug/resources")));
    }
}
