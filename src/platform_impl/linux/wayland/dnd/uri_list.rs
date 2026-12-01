//! Decoding a `text/uri-list` (RFC 2483) into local file paths.
//!
//! Model: claude-opus-5-5 (medium effort, sp-worker) -- designed and written, 2026-11-30; last changed by
//! claude-opus-5-5 (medium effort, sp-worker), 2026-11-30.

use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;

/// The local file paths named by a `text/uri-list`, in the list's order.
///
/// - Lines end in CRLF (the RFC) or LF.
/// - Only the `file` scheme is taken, compared without case; every other scheme is skipped. An
///   empty line and a comment line (`#`) have no `file` scheme, so the same rule skips them.
/// - A URI's query (`?...`) and fragment (`#...`) are not part of its path (RFC 8089, RFC 3986
///   section 3) and are split off before decoding; an encoded `%3F` or `%23` stays in the name.
/// - `file:///p`, `file://localhost/p`, `file://<host>/p` when `<host>` is `local_host`, and
///   `file:/p` name the local path `/p`; a `file://` URI naming another host is skipped, since its
///   path is on that computer.
/// - The path is percent-decoded byte for byte, so a name need not be UTF-8; a `%` not followed
///   by two hex digits stays as it is. A path holding NUL is skipped.
///
/// Held by the tests below.
pub fn file_paths(data: &[u8], local_host: Option<&[u8]>) -> Vec<PathBuf> {
    data.split(|&b| b == b'\n')
        .map(|line| line.strip_suffix(b"\r").unwrap_or(line))
        .filter_map(|uri| file_path(uri, local_host))
        .collect()
}

/// The local path one URI names, or `None` when it names none.
fn file_path(uri: &[u8], local_host: Option<&[u8]>) -> Option<PathBuf> {
    let (scheme, rest) = uri.split_at(uri.iter().position(|&b| b == b':')?);
    if !scheme.eq_ignore_ascii_case(b"file") {
        return None;
    }
    let rest = &rest[1..];
    let rest = &rest[..rest.iter().position(|&b| b == b'?' || b == b'#').unwrap_or(rest.len())];
    let path = if let Some(after) = rest.strip_prefix(b"//") {
        let slash = after.iter().position(|&b| b == b'/')?;
        let (host, path) = after.split_at(slash);
        let local = host.is_empty()
            || host.eq_ignore_ascii_case(b"localhost")
            || local_host.is_some_and(|name| host.eq_ignore_ascii_case(name));
        if !local {
            return None;
        }
        path
    } else if rest.starts_with(b"/") {
        rest
    } else {
        return None;
    };
    let bytes = percent_decode(path);
    if bytes.contains(&0) {
        return None;
    }
    Some(PathBuf::from(OsString::from_vec(bytes)))
}

/// `%XX` replaced by the byte it encodes; any other `%` kept.
fn percent_decode(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if input[i] == b'%' && i + 2 < input.len() {
            if let (Some(hi), Some(lo)) = (hex(input[i + 1]), hex(input[i + 2])) {
                out.push(hi << 4 | lo);
                i += 3;
                continue;
            }
        }
        out.push(input[i]);
        i += 1;
    }
    out
}

fn hex(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStrExt;

    fn paths(data: &str) -> Vec<PathBuf> {
        file_paths(data.as_bytes(), Some(b"workstation"))
    }

    fn p(s: &str) -> PathBuf {
        PathBuf::from(s)
    }

    #[test]
    fn crlf_and_lf_separators_and_a_last_line_without_one() {
        assert_eq!(paths("file:///a\r\nfile:///b\r\n"), [p("/a"), p("/b")]);
        assert_eq!(paths("file:///a\nfile:///b\n"), [p("/a"), p("/b")]);
        assert_eq!(paths("file:///a\r\nfile:///b"), [p("/a"), p("/b")]);
    }

    #[test]
    fn an_empty_list_and_blank_lines_give_nothing() {
        assert!(paths("").is_empty());
        assert!(paths("\r\n\n\r\n").is_empty());
        assert_eq!(paths("\r\nfile:///a\r\n\r\n"), [p("/a")]);
    }

    #[test]
    fn comment_lines_are_skipped() {
        assert_eq!(paths("# a comment\r\nfile:///a\r\n#file:///b\r\n"), [p("/a")]);
    }

    #[test]
    fn other_schemes_are_skipped_and_order_is_kept() {
        let list = "https://example.com/a\r\nfile:///b\r\nsmb://server/share/c\r\n\
                    trash:///d\r\nfile:///e\r\nnot a uri\r\n";
        assert_eq!(paths(list), [p("/b"), p("/e")]);
    }

    #[test]
    fn the_scheme_is_compared_without_case() {
        assert_eq!(paths("FILE:///a\r\nFile:///b\r\n"), [p("/a"), p("/b")]);
        assert!(paths("files:///a\r\nfil:///b\r\n").is_empty());
    }

    #[test]
    fn percent_encoded_names_and_spaces() {
        assert_eq!(
            paths("file:///home/u/My%20Plans/A%2520B%23%3F.pdf\r\n"),
            [p("/home/u/My Plans/A%20B#?.pdf")]
        );
        assert_eq!(paths("file:///a%2fb\r\n"), [p("/a/b")]);
    }

    #[test]
    fn non_ascii_names_encoded_or_raw() {
        assert_eq!(paths("file:///tmp/R%C3%A9sum%C3%A9.pdf\r\n"), [p("/tmp/Résumé.pdf")]);
        assert_eq!(paths("file:///tmp/Résumé.pdf\r\n"), [p("/tmp/Résumé.pdf")]);
    }

    #[test]
    fn a_name_that_is_not_utf8_is_kept_byte_for_byte() {
        let got = paths("file:///tmp/%FFname\r\n");
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].as_os_str().as_bytes(), b"/tmp/\xFFname");
        // The raw byte, as a source may write it, with no UTF-8 check on the list.
        let got = file_paths(b"file:///tmp/\xFFraw\r\nfile:///b\r\n", None);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0].as_os_str().as_bytes(), b"/tmp/\xFFraw");
    }

    #[test]
    fn a_query_or_fragment_is_not_part_of_the_path() {
        assert_eq!(paths("file:///tmp/report#page=2\r\n"), [p("/tmp/report")]);
        assert_eq!(paths("file:///tmp/report?x=1#y\r\n"), [p("/tmp/report")]);
        assert_eq!(paths("file://localhost/a?b/c\r\n"), [p("/a")]);
        // Encoded, they are name bytes.
        assert_eq!(paths("file:///tmp/a%23b%3Fc\r\n"), [p("/tmp/a#b?c")]);
        // A query or fragment where the host would end leaves no path.
        assert!(paths("file://localhost#/a\r\nfile://localhost?/a\r\n").is_empty());
    }

    #[test]
    fn duplicates_are_kept() {
        assert_eq!(paths("file:///a\r\nfile:///a\r\n"), [p("/a"), p("/a")]);
    }

    #[test]
    fn a_stray_percent_is_kept() {
        assert_eq!(paths("file:///100%\r\n"), [p("/100%")]);
        assert_eq!(paths("file:///a%2\r\n"), [p("/a%2")]);
        assert_eq!(paths("file:///a%zzb\r\n"), [p("/a%zzb")]);
    }

    #[test]
    fn a_nul_byte_skips_the_entry() {
        assert_eq!(paths("file:///a%00b\r\nfile:///c\r\n"), [p("/c")]);
        assert_eq!(file_paths(b"file:///a\0b\r\nfile:///c\r\n", None), [p("/c")]);
    }

    #[test]
    fn host_forms() {
        assert_eq!(paths("file://localhost/a\r\n"), [p("/a")]);
        assert_eq!(paths("file://LocalHost/a\r\n"), [p("/a")]);
        assert_eq!(paths("file://workstation/a\r\n"), [p("/a")]);
        assert_eq!(paths("file://WORKSTATION/a\r\n"), [p("/a")]);
        assert!(paths("file://otherbox/a\r\n").is_empty());
        assert!(file_paths(b"file://workstation/a\r\n", None).is_empty());
        // No path after the host.
        assert!(paths("file://localhost\r\nfile://\r\n").is_empty());
    }

    #[test]
    fn the_single_slash_form_and_relative_forms() {
        assert_eq!(paths("file:/a/b\r\n"), [p("/a/b")]);
        assert!(paths("file:a/b\r\nfile:\r\n").is_empty());
        // An encoded slash does not make a relative form absolute: the form is read before decoding.
        assert!(paths("file:%2Fa\r\n").is_empty());
    }
}
