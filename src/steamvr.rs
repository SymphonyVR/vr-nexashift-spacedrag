use core::fmt::Write;

use crate::platform::{
    PATH_SEP, StackBuf, ensure_dir, get_steamvr_config_dir, read_file_exact_checked,
    resolve_vrmanifest_path, with_scratch_buffer, write_file_atomic,
};

pub const APP_KEY: &str = "nexashift.spacedrag";
pub const MANIFEST_FILENAME: &str = "nexashift.vrmanifest";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoLaunchError {
    ManifestNotFound,
    ConfigDirNotFound,
    ConfigWriteFailed,
}

fn trim_ascii(mut s: &[u8]) -> &[u8] {
    while let Some(&first) = s.first() {
        if first == b' ' || first == b'\t' || first == b'\r' || first == b'\n' {
            s = &s[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = s.last() {
        if last == b' ' || last == b'\t' || last == b'\r' || last == b'\n' {
            s = &s[..s.len() - 1];
        } else {
            break;
        }
    }
    s
}

fn eq_ignore_ascii_case(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if !a[i].eq_ignore_ascii_case(&b[i]) {
            return false;
        }
        i += 1;
    }
    true
}

fn count_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> usize {
    if needle.is_empty() || haystack.len() < needle.len() {
        return 0;
    }
    let limit = haystack.len() - needle.len();
    let mut count = 0usize;
    let mut i = 0usize;
    while i <= limit {
        if eq_ignore_ascii_case(&haystack[i..i + needle.len()], needle) {
            count += 1;
            i += needle.len();
        } else {
            i += 1;
        }
    }
    count
}

fn unescape_json_string(raw_inner: &[u8], out: &mut [u8]) -> Option<usize> {
    let mut i = 0usize;
    let mut pos = 0usize;
    while i < raw_inner.len() {
        let b = if raw_inner[i] == b'\\' {
            i += 1;
            if i >= raw_inner.len() {
                return None;
            }
            match raw_inner[i] {
                b'\\' => b'\\',
                b'/' => b'/',
                b'"' => b'"',
                other => other,
            }
        } else {
            raw_inner[i]
        };
        if pos >= out.len() {
            return None;
        }
        out[pos] = b;
        pos += 1;
        i += 1;
    }
    Some(pos)
}

const APPCONFIG_MAX_BYTES: usize = 262_144;

/// Calls `on_stale` with each NUL-terminated path in `appconfig.json` that references
/// `nexashift.vrmanifest` and differs from `current_path` (case-insensitive, slash-normalized).
pub fn for_each_stale_manifest_path<F>(current_path: &[u8], mut on_stale: F)
where
    F: FnMut(&[u8]),
{
    let mut config_buf = StackBuf::<520>::new();
    if !get_steamvr_config_dir(&mut config_buf) {
        return;
    }
    let Ok(config_dir) = core::str::from_utf8(config_buf.as_bytes()) else {
        return;
    };
    let mut appconfig_path = StackBuf::<520>::new();
    if write!(appconfig_path, "{}{}appconfig.json", config_dir, PATH_SEP).is_err() {
        return;
    }
    let current = strip_nul(current_path);
    with_scratch_buffer(APPCONFIG_MAX_BYTES, |in_buf| {
        let Some(n) = read_file_exact_checked(appconfig_path.as_bytes(), in_buf) else {
            return;
        };
        let existing = &in_buf[..n];
        let Some((open_b, close_b)) = find_manifest_paths_array_bounds(existing) else {
            return;
        };
        let inner = &existing[open_b + 1..close_b];
        let mut i = 0usize;
        while i < inner.len() {
            if inner[i] == b'"' {
                let lit_start = i + 1;
                i += 1;
                while i < inner.len() {
                    if inner[i] == b'\\' {
                        if i + 1 >= inner.len() {
                            return;
                        }
                        i += 2;
                        continue;
                    }
                    if inner[i] == b'"' {
                        break;
                    }
                    i += 1;
                }
                if i >= inner.len() {
                    return;
                }
                let raw_inner = &inner[lit_start..i];
                i += 1;
                if contains_ignore_ascii_case(raw_inner, MANIFEST_FILENAME.as_bytes()) {
                    let mut decoded = [0u8; 520];
                    if let Some(len) = unescape_json_string(raw_inner, &mut decoded[..519]) {
                        let candidate = &decoded[..len];
                        if !paths_equal_ascii(candidate, current) {
                            decoded[len] = 0;
                            on_stale(&decoded[..=len]);
                        }
                    }
                }
            } else {
                i += 1;
            }
        }
    });
}

fn paths_equal_ascii(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0usize;
    while i < a.len() {
        let ca = if a[i] == b'/' { b'\\' } else { a[i] };
        let cb = if b[i] == b'/' { b'\\' } else { b[i] };
        if !ca.eq_ignore_ascii_case(&cb) {
            return false;
        }
        i += 1;
    }
    true
}

/// Returns `true` if `appconfig.json` already contains strictly one `nexashift.vrmanifest` entry
/// matching `current_path`.
pub fn is_only_current_manifest_registered(current_path: &[u8]) -> bool {
    let mut config_buf = StackBuf::<520>::new();
    if !get_steamvr_config_dir(&mut config_buf) {
        return false;
    }
    let Ok(config_dir) = core::str::from_utf8(config_buf.as_bytes()) else {
        return false;
    };
    let mut appconfig_path = StackBuf::<520>::new();
    if write!(appconfig_path, "{}{}appconfig.json", config_dir, PATH_SEP).is_err() {
        return false;
    }
    let current = strip_nul(current_path);
    let mut matched = false;
    with_scratch_buffer(APPCONFIG_MAX_BYTES, |in_buf| {
        let Some(n) = read_file_exact_checked(appconfig_path.as_bytes(), in_buf) else {
            return;
        };
        let existing = &in_buf[..n];
        let Some((open_b, close_b)) = find_manifest_paths_array_bounds(existing) else {
            return;
        };
        let inner = &existing[open_b + 1..close_b];
        let mut total_nexa = 0usize;
        let mut has_current = false;
        let mut i = 0usize;
        while i < inner.len() {
            if inner[i] == b'"' {
                let lit_start = i + 1;
                i += 1;
                while i < inner.len() {
                    if inner[i] == b'\\' {
                        if i + 1 >= inner.len() {
                            return;
                        }
                        i += 2;
                        continue;
                    }
                    if inner[i] == b'"' {
                        break;
                    }
                    i += 1;
                }
                if i >= inner.len() {
                    return;
                }
                let raw_inner = &inner[lit_start..i];
                i += 1;
                if contains_ignore_ascii_case(raw_inner, MANIFEST_FILENAME.as_bytes()) {
                    total_nexa += 1;
                    let mut decoded = [0u8; 520];
                    if let Some(len) = unescape_json_string(raw_inner, &mut decoded)
                        && paths_equal_ascii(&decoded[..len], current)
                    {
                        has_current = true;
                    }
                }
            } else {
                i += 1;
            }
        }
        matched = total_nexa == 1 && has_current;
    });
    matched
}

fn contains_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    count_ignore_ascii_case(haystack, needle) > 0
}

fn strip_nul(bytes: &[u8]) -> &[u8] {
    let mut len = bytes.len();
    while len > 0 && bytes[len - 1] == 0 {
        len -= 1;
    }
    &bytes[..len]
}

fn push_slice_checked(out: &mut [u8], pos: &mut usize, bytes: &[u8]) -> bool {
    if *pos + bytes.len() > out.len() {
        return false;
    }
    let mut i = 0;
    while i < bytes.len() {
        out[*pos + i] = bytes[i];
        i += 1;
    }
    *pos += bytes.len();
    true
}

fn push_json_escaped_checked(out: &mut [u8], pos: &mut usize, raw: &[u8]) -> bool {
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'\\' {
            if !push_slice_checked(out, pos, b"\\\\") {
                return false;
            }
        } else if raw[i] == b'"' {
            if !push_slice_checked(out, pos, b"\\\"") {
                return false;
            }
        } else if !push_slice_checked(out, pos, &[raw[i]]) {
            return false;
        }
        i += 1;
    }
    true
}

/// Locates the top-level `"manifest_paths"` array `[` and matching `]` in `json` structurally
/// (validating top-level `{...}` object structure, string literals, escapes, and depth).
fn find_manifest_paths_array_bounds(json: &[u8]) -> Option<(usize, usize)> {
    let mut i = 0;
    let mut obj_depth = 0usize;
    let mut arr_depth = 0usize;
    let mut saw_root_open = false;
    let mut saw_non_ws_outside_root = false;
    let mut found_bounds: Option<(usize, usize)> = None;

    while i < json.len() {
        let b = json[i];
        if !saw_root_open
            && b != b'{'
            && b != b' '
            && b != b'\t'
            && b != b'\r'
            && b != b'\n'
        {
            saw_non_ws_outside_root = true;
            break;
        }
        if b == b'"' {
            let str_start = i + 1;
            i += 1;
            while i < json.len() {
                if json[i] == b'\\' {
                    if i + 1 >= json.len() {
                        return None;
                    }
                    i += 2;
                    continue;
                }
                if json[i] == b'"' {
                    break;
                }
                i += 1;
            }
            if i >= json.len() {
                return None;
            }
            let str_end = i;
            i += 1;

            if obj_depth == 1 && arr_depth == 0 && &json[str_start..str_end] == b"manifest_paths" {
                let mut j = i;
                while j < json.len()
                    && (json[j] == b' ' || json[j] == b'\t' || json[j] == b'\r' || json[j] == b'\n')
                {
                    j += 1;
                }
                if j < json.len() && json[j] == b':' {
                    i = j + 1;
                    while i < json.len()
                        && (json[i] == b' '
                            || json[i] == b'\t'
                            || json[i] == b'\r'
                            || json[i] == b'\n')
                    {
                        i += 1;
                    }
                    if i >= json.len() || json[i] != b'[' {
                        return None;
                    }
                    let open_bracket = i;
                    i += 1;
                    let mut depth = 1usize;
                    while i < json.len() && depth > 0 {
                        if json[i] == b'"' {
                            i += 1;
                            while i < json.len() {
                                if json[i] == b'\\' {
                                    if i + 1 >= json.len() {
                                        return None;
                                    }
                                    i += 2;
                                    continue;
                                }
                                if json[i] == b'"' {
                                    break;
                                }
                                i += 1;
                            }
                            if i >= json.len() {
                                return None;
                            }
                        } else if json[i] == b'[' {
                            depth += 1;
                        } else if json[i] == b']' {
                            depth -= 1;
                            if depth == 0 {
                                found_bounds = Some((open_bracket, i));
                                i += 1;
                                break;
                            }
                        }
                        i += 1;
                    }
                    if depth != 0 {
                        return None;
                    }
                }
            }
        } else if b == b'{' {
            saw_root_open = true;
            obj_depth += 1;
            i += 1;
        } else if b == b'}' {
            if obj_depth == 0 {
                return None;
            }
            obj_depth -= 1;
            i += 1;
        } else if b == b'[' {
            arr_depth += 1;
            i += 1;
        } else if b == b']' {
            if arr_depth == 0 {
                return None;
            }
            arr_depth -= 1;
            i += 1;
        } else {
            i += 1;
        }
    }

    if !saw_root_open || saw_non_ws_outside_root || obj_depth != 0 || arr_depth != 0 {
        return None;
    }
    found_bounds
}

/// Locates the final closing `}` of a valid top-level JSON object when `"manifest_paths"` is absent.
fn find_root_object_insertion_point(json: &[u8]) -> Option<(usize, bool)> {
    let mut i = 0;
    let mut obj_depth = 0usize;
    let mut arr_depth = 0usize;
    let mut saw_root_open = false;
    let mut has_top_level_colon = false;
    let mut root_close_pos = None;

    while i < json.len() {
        let b = json[i];
        if !saw_root_open
            && b != b'{'
            && b != b' '
            && b != b'\t'
            && b != b'\r'
            && b != b'\n'
        {
            return None;
        }
        if b == b'"' {
            let str_start = i + 1;
            i += 1;
            while i < json.len() {
                if json[i] == b'\\' {
                    if i + 1 >= json.len() {
                        return None;
                    }
                    i += 2;
                    continue;
                }
                if json[i] == b'"' {
                    break;
                }
                i += 1;
            }
            if i >= json.len() {
                return None;
            }
            let str_end = i;
            i += 1;
            if obj_depth == 1 && arr_depth == 0 && &json[str_start..str_end] == b"manifest_paths" {
                let mut j = i;
                while j < json.len()
                    && (json[j] == b' ' || json[j] == b'\t' || json[j] == b'\r' || json[j] == b'\n')
                {
                    j += 1;
                }
                if j < json.len() && json[j] == b':' {
                    return None;
                }
            }
        } else if b == b'{' {
            if !saw_root_open {
                saw_root_open = true;
            }
            obj_depth += 1;
            i += 1;
        } else if b == b'}' {
            if obj_depth == 0 {
                return None;
            }
            obj_depth -= 1;
            if obj_depth == 0 {
                root_close_pos = Some(i);
            }
            i += 1;
        } else if b == b'[' {
            arr_depth += 1;
            i += 1;
        } else if b == b']' {
            if arr_depth == 0 {
                return None;
            }
            arr_depth -= 1;
            i += 1;
        } else {
            if b == b':' && obj_depth == 1 && arr_depth == 0 {
                has_top_level_colon = true;
            }
            i += 1;
        }
    }

    if !saw_root_open || obj_depth != 0 || arr_depth != 0 {
        return None;
    }
    root_close_pos.map(|pos| (pos, has_top_level_colon))
}

/// Structurally updates `"manifest_paths"` in `appconfig.json` while preserving all other fields.
/// Returns `Some(written_len)` on success, or `None` if `out` capacity would be exceeded or JSON is malformed.
pub fn update_appconfig_manifest_paths(
    existing: &[u8],
    manifest_filename: &[u8],
    add_manifest_path: Option<&[u8]>,
    out: &mut [u8],
) -> Option<usize> {
    let mut pos = 0usize;
    let trimmed = trim_ascii(existing);

    if trimmed.is_empty() {
        if !push_slice_checked(out, &mut pos, b"{\n   \"manifest_paths\" : [") {
            return None;
        }
        if let Some(p) = add_manifest_path {
            if !push_slice_checked(out, &mut pos, b"\n      \"")
                || !push_json_escaped_checked(out, &mut pos, p)
                || !push_slice_checked(out, &mut pos, b"\"\n   ")
            {
                return None;
            }
        }
        if !push_slice_checked(out, &mut pos, b"]\n}\n") {
            return None;
        }
        return Some(pos);
    }

    if let Some((open_b, close_b)) = find_manifest_paths_array_bounds(existing) {
        if !push_slice_checked(out, &mut pos, &existing[..=open_b]) {
            return None;
        }

        let inner = &existing[open_b + 1..close_b];
        let mut count = 0usize;
        let mut i = 0usize;
        while i < inner.len() {
            if inner[i] == b'"' {
                let lit_start = i;
                i += 1;
                while i < inner.len() {
                    if inner[i] == b'\\' {
                        if i + 1 >= inner.len() {
                            return None;
                        }
                        i += 2;
                        continue;
                    }
                    if inner[i] == b'"' {
                        break;
                    }
                    i += 1;
                }
                if i >= inner.len() {
                    return None;
                }
                let lit_end = i + 1;
                let raw_literal = &inner[lit_start..lit_end];
                i = lit_end;

                if !contains_ignore_ascii_case(raw_literal, manifest_filename) {
                    if count > 0 && !push_slice_checked(out, &mut pos, b",") {
                        return None;
                    }
                    if !push_slice_checked(out, &mut pos, b"\n      ")
                        || !push_slice_checked(out, &mut pos, raw_literal)
                    {
                        return None;
                    }
                    count += 1;
                }
            } else {
                i += 1;
            }
        }

        if let Some(p) = add_manifest_path {
            if count > 0 && !push_slice_checked(out, &mut pos, b",") {
                return None;
            }
            if !push_slice_checked(out, &mut pos, b"\n      \"")
                || !push_json_escaped_checked(out, &mut pos, p)
                || !push_slice_checked(out, &mut pos, b"\"")
            {
                return None;
            }
            count += 1;
        }

        if count > 0 && !push_slice_checked(out, &mut pos, b"\n   ") {
            return None;
        }
        if !push_slice_checked(out, &mut pos, &existing[close_b..]) {
            return None;
        }
        return Some(pos);
    }

    let (close_brace, has_existing_fields) = find_root_object_insertion_point(existing)?;
    let mut prefix_end = close_brace;
    while prefix_end > 0
        && (existing[prefix_end - 1] == b' '
            || existing[prefix_end - 1] == b'\t'
            || existing[prefix_end - 1] == b'\r'
            || existing[prefix_end - 1] == b'\n')
    {
        prefix_end -= 1;
    }

    if !push_slice_checked(out, &mut pos, &existing[..prefix_end]) {
        return None;
    }
    if has_existing_fields && prefix_end > 0 && existing[prefix_end - 1] != b',' {
        if !push_slice_checked(out, &mut pos, b",") {
            return None;
        }
    }
    if !push_slice_checked(out, &mut pos, b"\n   \"manifest_paths\" : [") {
        return None;
    }
    if let Some(p) = add_manifest_path {
        if !push_slice_checked(out, &mut pos, b"\n      \"")
            || !push_json_escaped_checked(out, &mut pos, p)
            || !push_slice_checked(out, &mut pos, b"\"\n   ")
        {
            return None;
        }
    }
    if !push_slice_checked(out, &mut pos, b"]\n")
        || !push_slice_checked(out, &mut pos, &existing[close_brace..])
    {
        return None;
    }

    Some(pos)
}

fn write_vrappconfig(config_dir: &str, enable: bool) -> bool {
    let mut vrappconfig_dir = StackBuf::<520>::new();
    if write!(vrappconfig_dir, "{}{}vrappconfig", config_dir, PATH_SEP).is_err() {
        return false;
    }
    let _ = ensure_dir(vrappconfig_dir.as_bytes());

    let mut vrappconfig_path = StackBuf::<520>::new();
    if write!(
        vrappconfig_path,
        "{}{}{}.vrappconfig",
        core::str::from_utf8(vrappconfig_dir.as_bytes()).unwrap_or(""),
        PATH_SEP,
        APP_KEY
    )
    .is_err()
    {
        return false;
    }

    let data: &[u8] = if enable {
        b"{\n   \"autolaunch\" : true,\n   \"last_launch_time\" : \"0\"\n}\n"
    } else {
        b"{\n   \"autolaunch\" : false,\n   \"last_launch_time\" : \"0\"\n}\n"
    };
    write_file_atomic(vrappconfig_path.as_bytes(), data)
}

fn update_appconfig_file(config_dir: &str, add_manifest_path: Option<&[u8]>) -> bool {
    let mut appconfig_path = StackBuf::<520>::new();
    if write!(appconfig_path, "{}{}appconfig.json", config_dir, PATH_SEP).is_err() {
        return false;
    }

    let mut success = false;
    with_scratch_buffer(APPCONFIG_MAX_BYTES * 2, |scratch| {
        let (in_buf, out_buf) = scratch.split_at_mut(APPCONFIG_MAX_BYTES);

        let Some(n) = read_file_exact_checked(appconfig_path.as_bytes(), in_buf) else {
            return;
        };
        let existing = &in_buf[..n];

        if let Some(target_path) = add_manifest_path {
            if n > 0 && count_ignore_ascii_case(existing, MANIFEST_FILENAME.as_bytes()) == 1 {
                let mut check_esc = StackBuf::<1040>::new();
                let mut pos = 0usize;
                let mut tmp = [0u8; 1040];
                if push_json_escaped_checked(&mut tmp, &mut pos, target_path)
                    && check_esc.push_bytes(&tmp[..pos])
                    && contains_ignore_ascii_case(existing, check_esc.as_bytes())
                {
                    success = true;
                    return;
                }
            }
        } else if n == 0 || !contains_ignore_ascii_case(existing, MANIFEST_FILENAME.as_bytes()) {
            success = true;
            return;
        }

        let Some(new_len) = update_appconfig_manifest_paths(
            existing,
            MANIFEST_FILENAME.as_bytes(),
            add_manifest_path,
            out_buf,
        ) else {
            return;
        };

        success = write_file_atomic(appconfig_path.as_bytes(), &out_buf[..new_len]);
    });

    success
}

/// Registers `manifest/nexashift.vrmanifest` in SteamVR's `appconfig.json` and enables auto-launch
/// in `vrappconfig/nexashift.spacedrag.vrappconfig` without requiring SteamVR to be running.
pub fn register_autolaunch() -> Result<(), AutoLaunchError> {
    let mut vrmanifest_buf = StackBuf::<520>::new();
    if !resolve_vrmanifest_path(&mut vrmanifest_buf) {
        return Err(AutoLaunchError::ManifestNotFound);
    }
    let manifest_path = strip_nul(vrmanifest_buf.as_bytes());

    let mut config_buf = StackBuf::<520>::new();
    if !get_steamvr_config_dir(&mut config_buf) {
        return Err(AutoLaunchError::ConfigDirNotFound);
    }
    let config_dir = core::str::from_utf8(config_buf.as_bytes())
        .map_err(|_| AutoLaunchError::ConfigDirNotFound)?;

    if !write_vrappconfig(config_dir, true) {
        return Err(AutoLaunchError::ConfigWriteFailed);
    }
    if !update_appconfig_file(config_dir, Some(manifest_path)) {
        return Err(AutoLaunchError::ConfigWriteFailed);
    }
    Ok(())
}

/// Removes `nexashift.vrmanifest` from SteamVR's `appconfig.json` and disables auto-launch
/// in `vrappconfig/nexashift.spacedrag.vrappconfig` without requiring SteamVR to be running.
pub fn unregister_autolaunch() -> Result<(), AutoLaunchError> {
    let mut config_buf = StackBuf::<520>::new();
    if !get_steamvr_config_dir(&mut config_buf) {
        return Err(AutoLaunchError::ConfigDirNotFound);
    }
    let config_dir = core::str::from_utf8(config_buf.as_bytes())
        .map_err(|_| AutoLaunchError::ConfigDirNotFound)?;

    if !write_vrappconfig(config_dir, false) {
        return Err(AutoLaunchError::ConfigWriteFailed);
    }
    if !update_appconfig_file(config_dir, None) {
        return Err(AutoLaunchError::ConfigWriteFailed);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() || needle.len() > haystack.len() {
            return None;
        }
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    #[test]
    fn creates_appconfig_from_empty() {
        let mut out = [0u8; 512];
        let n = update_appconfig_manifest_paths(
            b"",
            MANIFEST_FILENAME.as_bytes(),
            Some(b"E:\\vr\\manifest\\nexashift.vrmanifest"),
            &mut out,
        )
        .expect("should create appconfig");
        assert!(
            find_subslice(
                &out[..n],
                b"\"E:\\\\vr\\\\manifest\\\\nexashift.vrmanifest\""
            )
            .is_some()
        );
    }

    #[test]
    fn preserves_unrelated_fields_when_adding_missing_manifest_paths() {
        let mut out = [0u8; 512];
        let input = b"{\n   \"other_setting\" : true,\n   \"nested\" : { \"a\" : [1, 2] }\n}\n";
        let n = update_appconfig_manifest_paths(
            input,
            MANIFEST_FILENAME.as_bytes(),
            Some(b"E:\\vr\\nexashift.vrmanifest"),
            &mut out,
        )
        .expect("should insert manifest_paths");
        let res = &out[..n];
        assert!(find_subslice(res, b"\"other_setting\" : true").is_some());
        assert!(find_subslice(res, b"\"nested\" : { \"a\" : [1, 2] }").is_some());
        assert!(find_subslice(res, b"\"manifest_paths\" : [").is_some());
        assert!(find_subslice(res, b"\"E:\\\\vr\\\\nexashift.vrmanifest\"").is_some());
    }

    #[test]
    fn replaces_existing_and_preserves_escaped_entries() {
        let mut out = [0u8; 512];
        let input = br#"{
   "header" : "val with ] and \"manifest_paths\" : [ \"fake\" ]",
   "manifest_paths" : [
      "C:\\Path\\With \"Quote\" and [Bracket]\\app.vrmanifest",
      "E:\\Old\\nexashift.vrmanifest"
   ],
   "footer" : 42
}"#;
        let n = update_appconfig_manifest_paths(
            input,
            MANIFEST_FILENAME.as_bytes(),
            Some(b"E:\\New\\nexashift.vrmanifest"),
            &mut out,
        )
        .expect("should replace entry");
        let res = &out[..n];
        assert!(find_subslice(res, b"\"header\" : \"val with ]").is_some());
        assert!(find_subslice(res, b"\"footer\" : 42").is_some());
        assert!(find_subslice(res, b"E:\\\\Old\\\\nexashift.vrmanifest").is_none());
        assert!(find_subslice(res, b"E:\\\\New\\\\nexashift.vrmanifest").is_some());
        assert!(find_subslice(res, b"[Bracket]\\\\app.vrmanifest").is_some());
    }

    #[test]
    fn removes_entry_on_unregister() {
        let mut out = [0u8; 512];
        let input = br#"{
   "manifest_paths" : [
      "C:\\Other\\app.vrmanifest",
      "E:\\NexaShift\\manifest\\nexashift.vrmanifest"
   ]
}"#;
        let n = update_appconfig_manifest_paths(input, MANIFEST_FILENAME.as_bytes(), None, &mut out)
            .expect("should remove entry");
        let res = &out[..n];
        assert!(find_subslice(res, b"app.vrmanifest").is_some());
        assert!(find_subslice(res, b"nexashift.vrmanifest").is_none());
    }

    #[test]
    fn rejects_malformed_json_and_tiny_buffer() {
        let mut out = [0u8; 512];
        let malformed: &[&[u8]] = &[
            b"{\"manifest_paths\": [\"unterminated}",
            b"{\"manifest_paths\": [\"a\"",
            b"{\"manifest_paths\": 123}",
            b"{\"manifest_paths\": [\"a\"]} }",
            b"not json at all",
        ];
        for case in malformed {
            assert!(
                update_appconfig_manifest_paths(
                    case,
                    MANIFEST_FILENAME.as_bytes(),
                    Some(b"C:\\nexashift.vrmanifest"),
                    &mut out,
                )
                .is_none()
            );
        }

        let mut tiny = [0u8; 16];
        assert!(
            update_appconfig_manifest_paths(
                b"",
                MANIFEST_FILENAME.as_bytes(),
                Some(b"C:\\nexashift.vrmanifest"),
                &mut tiny,
            )
            .is_none()
        );
    }

    #[test]
    fn deduplicates_multiple_old_and_new_entries_and_normalizes_slashes() {
        assert!(paths_equal_ascii(
            b"D:\\vr\\nexashift/manifest/nexashift.vrmanifest",
            b"d:\\vr\\nexashift\\manifest\\nexashift.vrmanifest",
        ));
        let mut out = [0u8; 512];
        let input = br#"{
   "manifest_paths" : [
      "D:\\Old\\manifest\\nexashift.vrmanifest",
      "D:\\New\\manifest\\nexashift.vrmanifest"
   ]
}"#;
        let n = update_appconfig_manifest_paths(
            input,
            MANIFEST_FILENAME.as_bytes(),
            Some(b"D:\\New\\manifest\\nexashift.vrmanifest"),
            &mut out,
        )
        .expect("should deduplicate");
        let res = &out[..n];
        assert_eq!(count_ignore_ascii_case(res, MANIFEST_FILENAME.as_bytes()), 1);
        assert!(find_subslice(res, b"D:\\\\Old\\\\manifest\\\\nexashift.vrmanifest").is_none());
        assert!(find_subslice(res, b"D:\\\\New\\\\manifest\\\\nexashift.vrmanifest").is_some());
    }
}
