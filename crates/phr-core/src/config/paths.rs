//! Path helpers: `~` and environment variable expansion, lexical normalization, containment.

use std::path::{Component, Path, PathBuf};

/// Expand `~`, `$VAR`, `${VAR}` and `%VAR%` (unknown variables are kept as written).
pub fn expand(p: &str) -> String {
    let mut s = p.to_string();
    if let Some(rest) = s.strip_prefix('~')
        && (rest.is_empty() || rest.starts_with(['/', '\\']))
        && let Some(home) = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))
    {
        s = format!("{}{rest}", home.to_string_lossy());
    }
    let mut out = String::with_capacity(s.len());
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let var_end = |start: usize, close: char| {
            chars[start..]
                .iter()
                .position(|&x| x == close)
                .map(|k| start + k)
        };
        if c == '$' && chars.get(i + 1) == Some(&'{') {
            if let Some(e) = var_end(i + 2, '}') {
                let name: String = chars[i + 2..e].iter().collect();
                if let Ok(v) = std::env::var(&name) {
                    out.push_str(&v);
                    i = e + 1;
                    continue;
                }
            }
        } else if c == '$' {
            let e = chars[i + 1..]
                .iter()
                .position(|x| !(x.is_ascii_alphanumeric() || *x == '_'))
                .map_or(chars.len(), |k| i + 1 + k);
            if e > i + 1 {
                let name: String = chars[i + 1..e].iter().collect();
                if let Ok(v) = std::env::var(&name) {
                    out.push_str(&v);
                    i = e;
                    continue;
                }
            }
        } else if c == '%'
            && let Some(e) = var_end(i + 1, '%')
            && e > i + 1
        {
            let name: String = chars[i + 1..e].iter().collect();
            if let Ok(v) = std::env::var(&name) {
                out.push_str(&v);
                i = e + 1;
                continue;
            }
        }
        out.push(c);
        i += 1;
    }
    out
}

/// Remove `.` and resolve `..` lexically (no file-system access, no `\\?\` prefixes).
pub fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                if matches!(
                    out.components().next_back(),
                    None | Some(Component::ParentDir)
                ) {
                    out.push("..");
                } else {
                    out.pop(); // stays at the root
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

/// Absolute, normalized path; relative paths are taken relative to `base`.
pub fn resolve(p: &Path, base: &Path) -> PathBuf {
    let e = PathBuf::from(expand(&p.to_string_lossy()));
    normalize(&if e.is_absolute() { e } else { base.join(e) })
}

/// `p` with links, junctions and mapped drives resolved, as far as it exists.
pub fn real_path(p: &Path) -> PathBuf {
    // Windows resolves `..` before links, and so does `absolute` there. Elsewhere `..` stays and
    // is the parent of the link's target: go through the path part by part, as the system does.
    let p = std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let mut out = PathBuf::new();
    for c in p.components() {
        out = normalize(&out.join(c));
        // a drive without a root (`C:`) would be its current folder
        if !matches!(c, Component::Prefix(_)) {
            out = std::fs::canonicalize(&out).unwrap_or(out);
        }
    }
    out
}

/// Is `p` equal to or inside `dir`, also through links? Upper and lower case count as equal on every
/// system: macOS and mounted drives can ignore them too, and a folder that does not exist yet cannot
/// be asked. This only guards folders, so a needless "yes" is safe.
pub fn path_within(p: &Path, dir: &Path) -> bool {
    let key = |x: &Path| -> Vec<String> {
        real_path(x)
            .components()
            .map(|c| {
                let s = c.as_os_str().to_string_lossy().replace('\\', "/");
                crate::glob::fold(&s)
            })
            .filter(|s| s != "/")
            .collect()
    };
    let (a, b) = (key(p), key(dir));
    a.len() >= b.len() && a[..b.len()] == b[..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_and_within() {
        assert_eq!(
            normalize(Path::new("/a/b/../c/./d")),
            PathBuf::from("/a/c/d")
        );
        assert_eq!(normalize(Path::new("/../a")), PathBuf::from("/a"));
        assert_eq!(normalize(Path::new("../../a")), PathBuf::from("../../a"));
        assert!(path_within(Path::new("/a/in/out"), Path::new("/a/in")));
        assert!(path_within(Path::new("/a/in"), Path::new("/a/in")));
        assert!(path_within(Path::new("/a/New/x"), Path::new("/A/new")));
        assert!(path_within(Path::new("/a/ΟΔΟΣ"), Path::new("/a/οδος")));
        assert!(!path_within(Path::new("/a/input2"), Path::new("/a/in")));
        assert!(!path_within(Path::new("/a"), Path::new("/a/in")));
    }

    #[cfg(unix)]
    #[test]
    fn the_parent_of_a_link_is_that_of_its_target() {
        let t = tempfile::tempdir().unwrap();
        let (input, out) = (t.path().join("in"), t.path().join("out"));
        std::fs::create_dir_all(input.join("sub")).unwrap();
        std::fs::create_dir(&out).unwrap();
        std::os::unix::fs::symlink(input.join("sub"), out.join("link")).unwrap();
        assert!(path_within(&out.join("link/../new/a.jpg"), &input));
        assert!(!path_within(&out.join("new/../a.jpg"), &input));
        // the writer creates `new`, and then the link is followed
        assert!(path_within(&out.join("new/../link/a.jpg"), &input));
    }

    #[test]
    fn expands_variables() {
        let path = std::env::var("PATH").unwrap();
        assert_eq!(expand("$PATH/x"), format!("{path}/x"));
        assert_eq!(expand("${PATH}"), path);
        assert_eq!(expand("%PATH%"), path);
        assert_eq!(expand("$PHR_SURELY_UNSET_VAR/x"), "$PHR_SURELY_UNSET_VAR/x");
    }
}
