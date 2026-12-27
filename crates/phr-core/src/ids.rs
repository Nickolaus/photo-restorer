//! Image identifiers: ASCII-safe, stable, unique per relative path. Work and manifest files are
//! named after them, so the scheme must not change.

use sha1::{Digest, Sha1};
use std::fmt;
use unicode_normalization::UnicodeNormalization;

/// `<transliterated stem, max 80 chars>-<first 6 hex of sha1(relative path)>`.
#[derive(
    Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(transparent)]
pub struct ImageId(String);

impl ImageId {
    /// Id for a path relative to the input folder (forward slashes).
    pub fn from_rel(rel: &str) -> Self {
        let stem = match rel.rfind('.') {
            Some(i) => &rel[..i],
            None => rel,
        };
        let mut s = stem.to_string();
        for (a, b) in [
            ("Ä", "Ae"),
            ("Ö", "Oe"),
            ("Ü", "Ue"),
            ("ä", "ae"),
            ("ö", "oe"),
            ("ü", "ue"),
            ("ß", "ss"),
        ] {
            s = s.replace(a, b);
        }
        let ascii: String = s.nfkd().filter(char::is_ascii).collect();
        let ascii = ascii.replace('/', "__");
        let mut safe = String::with_capacity(ascii.len());
        let mut in_bad = false;
        for c in ascii.chars() {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                safe.push(c);
                in_bad = false;
            } else if !in_bad {
                safe.push('_');
                in_bad = true;
            }
        }
        let trimmed: String = safe.trim_matches('_').chars().take(80).collect();
        let digest = Sha1::digest(rel.as_bytes());
        let hex: String = digest.iter().take(3).map(|b| format!("{b:02x}")).collect();
        ImageId(format!("{trimmed}-{hex}"))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ImageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_unique_stable() {
        let a = ImageId::from_rel("Kasten Ü/bild.jpg");
        let b = ImageId::from_rel("Kasten U/bild.jpg");
        assert!(a.as_str().is_ascii() && a != b && a == ImageId::from_rel("Kasten Ü/bild.jpg"));
        assert!(a.as_str().contains("Ue"));
        // a changed id would orphan existing work and manifest files
        assert_eq!(
            ImageId::from_rel("Kasten 01/kaffee.jpg").as_str(),
            "Kasten_01__kaffee-c9c50c"
        );
    }
}
