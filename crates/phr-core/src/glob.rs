//! `fnmatch`-style matching (`*`, `?`, `[seq]`, `[!seq]`), case-insensitive, `/` and `\`
//! equivalent. Used for overrides and `--only`.

/// Lower case for comparing names.
pub fn fold(s: &str) -> String {
    s.chars()
        .flat_map(char::to_lowercase)
        .map(|c| if c == 'ς' { 'σ' } else { c }) // both are the lower case of 'Σ'
        .collect()
}

fn norm(s: &str) -> Vec<char> {
    fold(&s.replace('\\', "/")).chars().collect()
}

/// Does `name` match the glob `pattern` (whole string)?
pub fn fnmatch(name: &str, pattern: &str) -> bool {
    let (n, p) = (norm(name), norm(pattern));
    matches(&n, &p)
}

/// Does `name` contain `part`, compared like [`fnmatch`] but without wildcards?
pub fn contains(name: &str, part: &str) -> bool {
    let (n, p) = (norm(name), norm(part));
    p.is_empty() || n.windows(p.len()).any(|w| w == p)
}

fn matches(n: &[char], p: &[char]) -> bool {
    // iterative wildcard matching with backtracking to the last '*'
    let (mut i, mut j) = (0usize, 0usize);
    let mut star: Option<(usize, usize)> = None;
    while i < n.len() {
        if j < p.len() {
            match p[j] {
                '*' => {
                    star = Some((j, i));
                    j += 1;
                    continue;
                }
                '?' => {
                    i += 1;
                    j += 1;
                    continue;
                }
                '[' => {
                    if let Some((ok, len)) = class(&p[j..], n[i]) {
                        if ok {
                            i += 1;
                            j += len;
                            continue;
                        }
                    } else if n[i] == '[' {
                        i += 1;
                        j += 1;
                        continue;
                    }
                }
                c => {
                    if c == n[i] {
                        i += 1;
                        j += 1;
                        continue;
                    }
                }
            }
        }
        match star {
            Some((sj, si)) => {
                j = sj + 1;
                i = si + 1;
                star = Some((sj, si + 1));
            }
            None => return false,
        }
    }
    p[j..].iter().all(|&c| c == '*')
}

/// Character class at the start of `p` (`p[0] == '['`): `(matches, length)`; `None` if unterminated.
fn class(p: &[char], c: char) -> Option<(bool, usize)> {
    let mut k = 1;
    let negate = p.get(1).is_some_and(|&x| x == '!');
    if negate {
        k += 1;
    }
    let start = k;
    let mut hit = false;
    while k < p.len() {
        if p[k] == ']' && k > start {
            return Some((hit != negate, k + 1));
        }
        if k + 2 < p.len() && p[k + 1] == '-' && p[k + 2] != ']' {
            if p[k] <= c && c <= p[k + 2] {
                hit = true;
            }
            k += 3;
        } else {
            if p[k] == c {
                hit = true;
            }
            k += 1;
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patterns() {
        assert!(fnmatch("box7/a.jpg", "box7/*"));
        assert!(fnmatch("Kasten 01/astronaut.jpg", "kasten 01/astronaut*"));
        assert!(fnmatch("a/b/c.jpg", "*c.jpg"));
        assert!(fnmatch("a\\b.jpg", "a/b.jpg"));
        assert!(!fnmatch("box1/a.jpg", "box7/*"));
        assert!(fnmatch("x1.jpg", "x[0-9].jpg"));
        assert!(!fnmatch("xa.jpg", "x[0-9].jpg"));
        assert!(fnmatch("xa.jpg", "x[!0-9].jpg"));
        assert!(fnmatch("a.jpg", "?.jpg"));
        assert!(!fnmatch("ab.jpg", "?.jpg"));
        assert!(fnmatch("Ä/b.jpg", "ä/*"));
        assert!(fnmatch("ΟΣ/b.jpg", "ος/*") && fnmatch("ΟΣΑ/b.jpg", "ΟΣ*"));
    }

    #[test]
    fn parts() {
        assert!(contains("Box 7/ΟΣΑ.jpg", "x 7\\ος"));
        assert!(contains("a", "") && !contains("a", "ab"));
        assert!(!contains("ab", "*"));
    }
}
