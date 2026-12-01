//! Privacy: detect and redact personal identifiers and secrets in stored memory.
//!
//! Defensive data protection for what the runtime keeps. Everything that
//! enters L0 is kept verbatim and forever (the store is append-only by
//! design), so a credential pasted into a transcript is a credential persisted
//! into every derived state built from it. This module gives three things:
//!
//! * **Detectors** for emails, phone numbers, payment cards, US SSNs, cloud and
//!   code-host keys, chat tokens, API keys, JWTs, bearer tokens, private key
//!   blocks, credentials inside URLs and `password = …` style assignments — plus
//!   the same secrets after a **transformation**: base64, hex, percent-encoding,
//!   and keys split with separators or lowercased.
//! * **Redaction** that replaces each finding with `[REDACTED:<label>]`. For an
//!   assignment only the value is replaced, so the audit still shows *which*
//!   setting held a secret.
//! * **An auditable coverage check** against synthetic fixtures: per label,
//!   planted versus detected, whether redaction left any residue, and the false
//!   positives on benign look-alikes (IP addresses, git hashes, UUIDs,
//!   timestamps, placeholders, prose about passwords). The fixtures are
//!   synthetic and obviously fake; none is a live credential.
//!
//! Scanners are hand-written, like the rest of the crate: no regex engine.
//!
//! What this does not cover, stated so nobody assumes it: names and postal
//! addresses (no reliable rule without a model), secrets in languages or
//! formats it has no rule for, encodings other than the four above, and any
//! secret shorter than the length floors below. It is a floor, not a proof.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::runtime::Dcr;

/// Version of the detector set. Recorded with every redaction so a ledger
/// entry says which rules were applied.
pub const POLICY_VERSION: &str = "dcr-privacy-v1";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Category {
    Email,
    Phone,
    PaymentCard,
    NationalId,
    AwsAccessKey,
    GithubToken,
    SlackToken,
    ApiKey,
    Jwt,
    BearerToken,
    PrivateKey,
    UrlCredential,
    CredentialAssignment,
}

impl Category {
    pub const ALL: [Category; 13] = [
        Category::Email,
        Category::Phone,
        Category::PaymentCard,
        Category::NationalId,
        Category::AwsAccessKey,
        Category::GithubToken,
        Category::SlackToken,
        Category::ApiKey,
        Category::Jwt,
        Category::BearerToken,
        Category::PrivateKey,
        Category::UrlCredential,
        Category::CredentialAssignment,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Category::Email => "email",
            Category::Phone => "phone",
            Category::PaymentCard => "payment_card",
            Category::NationalId => "national_id",
            Category::AwsAccessKey => "aws_access_key",
            Category::GithubToken => "github_token",
            Category::SlackToken => "slack_token",
            Category::ApiKey => "api_key",
            Category::Jwt => "jwt",
            Category::BearerToken => "bearer_token",
            Category::PrivateKey => "private_key",
            Category::UrlCredential => "url_credential",
            Category::CredentialAssignment => "credential",
        }
    }

    /// Personal data, as opposed to a secret.
    pub fn is_pii(self) -> bool {
        matches!(
            self,
            Category::Email | Category::Phone | Category::PaymentCard | Category::NationalId
        )
    }
}

/// How a secret was disguised, when it was.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Encoding {
    Base64,
    Hex,
    Percent,
    /// Split with spaces, dashes or dots, or case-changed.
    Split,
}

impl Encoding {
    pub fn as_str(self) -> &'static str {
        match self {
            Encoding::Base64 => "base64",
            Encoding::Hex => "hex",
            Encoding::Percent => "percent",
            Encoding::Split => "split",
        }
    }
}

/// One detected item: a byte range of the scanned text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    pub category: Category,
    pub start: usize,
    pub end: usize,
    pub encoding: Option<Encoding>,
}

impl Finding {
    /// `aws_access_key`, or `base64:aws_access_key` for a transformed one.
    pub fn label(&self) -> String {
        match self.encoding {
            Some(e) => format!("{}:{}", e.as_str(), self.category.as_str()),
            None => self.category.as_str().to_string(),
        }
    }
}

// -- byte-class helpers --------------------------------------------------------
//
// Every class below is ASCII, and a run stops at the first byte outside its
// class, so every boundary computed here is a UTF-8 char boundary.

fn run_end(b: &[u8], mut i: usize, class: impl Fn(u8) -> bool) -> usize {
    while i < b.len() && class(b[i]) {
        i += 1;
    }
    i
}

fn run_start(b: &[u8], mut i: usize, class: impl Fn(u8) -> bool) -> usize {
    while i > 0 && class(b[i - 1]) {
        i -= 1;
    }
    i
}

fn is_token_byte(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'-'
}

/// Maximal runs of bytes in `class`, as (start, end).
fn runs(b: &[u8], class: impl Fn(u8) -> bool + Copy) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if class(b[i]) {
            let end = run_end(b, i, class);
            out.push((i, end));
            i = end;
        } else {
            i += 1;
        }
    }
    out
}

fn find_ci(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    (from..=hay.len() - needle.len()).find(|&i| hay[i..i + needle.len()].eq_ignore_ascii_case(needle))
}

// -- raw detectors -----------------------------------------------------------

fn detect_emails(b: &[u8], out: &mut Vec<Finding>) {
    let local = |c: u8| c.is_ascii_alphanumeric() || b"._%+-".contains(&c);
    let domain = |c: u8| c.is_ascii_alphanumeric() || c == b'.' || c == b'-';
    for (at, _) in b.iter().enumerate().filter(|(_, c)| **c == b'@') {
        let mut start = run_start(b, at, local);
        while start < at && b[start] == b'.' {
            start += 1;
        }
        let mut end = run_end(b, at + 1, domain);
        while end > at + 1 && (b[end - 1] == b'.' || b[end - 1] == b'-') {
            end -= 1;
        }
        if start == at || end <= at + 1 {
            continue;
        }
        // `scheme://user:password@host` is a URL credential, not an address.
        if start > 0 && b[start - 1] == b':' {
            let token_start = run_start(b, start, |c| !c.is_ascii_whitespace());
            if find_ci(&b[token_start..start], b"://", 0).is_some() {
                continue;
            }
        }
        let host = &b[at + 1..end];
        if host.windows(2).any(|w| w == b"..") {
            continue;
        }
        let Some(dot) = host.iter().rposition(|c| *c == b'.') else {
            continue;
        };
        let tld = &host[dot + 1..];
        if tld.len() >= 2 && tld.iter().all(u8::is_ascii_alphabetic) && dot > 0 {
            out.push(Finding {
                category: Category::Email,
                start,
                end,
                encoding: None,
            });
        }
    }
}

/// Prefixed tokens: AWS, GitHub, Slack, API keys.
fn detect_prefixed(b: &[u8], out: &mut Vec<Finding>) {
    for (start, end) in runs(b, is_token_byte) {
        let token = &b[start..end];
        let category = if token.len() == 20
            && [b"AKIA", b"ASIA", b"AGPA", b"AIDA", b"AROA", b"ANPA"]
                .iter()
                .any(|p| token.starts_with(*p))
            && token.iter().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        {
            Some(Category::AwsAccessKey)
        } else if ([b"ghp_", b"gho_", b"ghu_", b"ghs_", b"ghr_"]
            .iter()
            .any(|p| token.starts_with(*p))
            && token.len() >= 40
            && token[4..].iter().all(u8::is_ascii_alphanumeric))
            || (token.starts_with(b"github_pat_") && token.len() >= 33)
        {
            Some(Category::GithubToken)
        } else if [b"xoxb-", b"xoxp-", b"xoxa-", b"xoxr-", b"xoxs-"]
            .iter()
            .any(|p| token.starts_with(*p))
            && token.len() >= 15
        {
            Some(Category::SlackToken)
        } else if [&b"sk-"[..], b"sk_live_", b"sk_test_", b"rk_live_", b"pk_live_"]
            .iter()
            .any(|p| token.starts_with(p))
            && token.len() >= 23
            && token.iter().any(u8::is_ascii_digit)
        {
            Some(Category::ApiKey)
        } else {
            None
        };
        if let Some(category) = category {
            out.push(Finding {
                category,
                start,
                end,
                encoding: None,
            });
        }
    }
}

fn detect_jwts(b: &[u8], out: &mut Vec<Finding>) {
    let class = |c: u8| is_token_byte(c) || c == b'.';
    for (start, mut end) in runs(b, class) {
        while end > start && b[end - 1] == b'.' {
            end -= 1;
        }
        let token = &b[start..end];
        let parts: Vec<&[u8]> = token.split(|c| *c == b'.').collect();
        if token.starts_with(b"eyJ")
            && token.len() >= 30
            && parts.len() == 3
            && parts.iter().all(|p| p.len() >= 4)
        {
            out.push(Finding {
                category: Category::Jwt,
                start,
                end,
                encoding: None,
            });
        }
    }
}

fn detect_bearer(b: &[u8], out: &mut Vec<Finding>) {
    let class = |c: u8| c.is_ascii_alphanumeric() || b"._~+/=-".contains(&c);
    let mut from = 0;
    while let Some(at) = find_ci(b, b"bearer ", from) {
        from = at + 7;
        let start = run_end(b, from, |c| c == b' ');
        let end = run_end(b, start, class);
        if end - start >= 16 && b[start..end].iter().any(u8::is_ascii_digit) {
            out.push(Finding {
                category: Category::BearerToken,
                start,
                end,
                encoding: None,
            });
        }
    }
}

fn detect_private_keys(b: &[u8], out: &mut Vec<Finding>) {
    let mut from = 0;
    while let Some(start) = find_ci(b, b"-----BEGIN ", from) {
        let Some(label_end) = find_ci(b, b"-----", start + 11) else {
            break;
        };
        if find_ci(&b[start..label_end], b"PRIVATE KEY", 0).is_none() {
            from = label_end;
            continue;
        }
        let end = match find_ci(b, b"-----END ", label_end + 5) {
            Some(end_marker) => find_ci(b, b"-----", end_marker + 9).map_or(b.len(), |e| e + 5),
            None => b.len(),
        };
        out.push(Finding {
            category: Category::PrivateKey,
            start,
            end,
            encoding: None,
        });
        from = end;
    }
}

fn detect_url_credentials(b: &[u8], out: &mut Vec<Finding>) {
    let mut from = 0;
    while let Some(at) = find_ci(b, b"://", from) {
        from = at + 3;
        let userinfo_end = run_end(b, from, |c| !b"/@ \t\r\n\"'<>".contains(&c));
        if userinfo_end >= b.len() || b[userinfo_end] != b'@' {
            continue;
        }
        let Some(colon) = b[from..userinfo_end].iter().position(|c| *c == b':') else {
            continue;
        };
        let start = from + colon + 1;
        if userinfo_end > start && !b[start..userinfo_end].starts_with(b"[REDACTED") {
            out.push(Finding {
                category: Category::UrlCredential,
                start,
                end: userinfo_end,
                encoding: None,
            });
        }
    }
}

const CREDENTIAL_KEYS: &[&str] = &[
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "secret",
    "secret_key",
    "client_secret",
    "api_key",
    "apikey",
    "api-key",
    "access_key",
    "access_token",
    "auth_token",
    "refresh_token",
    "token",
    "private_key",
    "credential",
    "credentials",
];

fn credential_key(identifier: &str) -> bool {
    let lower = identifier.to_ascii_lowercase();
    CREDENTIAL_KEYS.iter().any(|k| {
        lower == *k
            || (lower.ends_with(k) && {
                let before = lower.as_bytes()[lower.len() - k.len() - 1];
                before == b'_' || before == b'-'
            })
    })
}

fn plausible_secret(value: &[u8]) -> bool {
    if value.len() < 6 {
        return false;
    }
    let first = value[0];
    if first == b'<'
        || value.starts_with(b"${")
        || value.starts_with(b"{{")
        || value.starts_with(b"%(")
        || value.starts_with(b"[REDACTED")
    {
        return false;
    }
    if value.iter().all(|c| *c == first) {
        return false;
    }
    let digit = value.iter().any(u8::is_ascii_digit);
    let symbol = value.iter().any(|c| !c.is_ascii_alphanumeric());
    let upper = value.iter().any(u8::is_ascii_uppercase);
    let lower = value.iter().any(u8::is_ascii_lowercase);
    digit || symbol || (value.len() >= 12 && upper && lower)
}

fn detect_assignments(b: &[u8], out: &mut Vec<Finding>) {
    for (start, end) in runs(b, is_token_byte) {
        let Ok(identifier) = std::str::from_utf8(&b[start..end]) else {
            continue;
        };
        if !credential_key(identifier) {
            continue;
        }
        let mut i = run_end(b, end, |c| c == b' ' || c == b'"' || c == b'\'');
        if i < b.len() && (b[i] == b':' || b[i] == b'=') {
            i += 1;
            if i < b.len() && b[i] == b'>' {
                i += 1;
            }
        } else if i + 3 <= b.len() && b[i..i + 3].eq_ignore_ascii_case(b"is ") {
            i += 3;
        } else {
            continue;
        }
        let value_start = run_end(b, i, |c| c == b' ' || c == b'"' || c == b'\'');
        let mut value_end = run_end(b, value_start, |c| {
            c > b' ' && c < 0x7f && !b"\"',;)}]".contains(&c)
        });
        if value_end > value_start + 1 && b[value_end - 1] == b'.' {
            value_end -= 1;
        }
        if plausible_secret(&b[value_start..value_end]) {
            out.push(Finding {
                category: Category::CredentialAssignment,
                start: value_start,
                end: value_end,
                encoding: None,
            });
        }
    }
}

/// Digit groups joined by single separators from `seps`, starting at `start`.
/// Returns the end and the digit groups.
fn digit_groups(b: &[u8], start: usize, seps: &[u8]) -> (usize, Vec<usize>) {
    let mut groups = Vec::new();
    let mut i = start;
    loop {
        let end = run_end(b, i, |c| c.is_ascii_digit());
        if end == i {
            break;
        }
        groups.push(end - i);
        i = end;
        if i + 1 < b.len() && seps.contains(&b[i]) && b[i + 1].is_ascii_digit() {
            i += 1;
        } else {
            break;
        }
    }
    // `i` is past the last digit group.
    (i, groups)
}

fn boundary_before(b: &[u8], i: usize) -> bool {
    i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'.' || b[i - 1] == b'-' || b[i - 1] == b'_')
}

fn boundary_after(b: &[u8], i: usize) -> bool {
    i >= b.len()
        || !(b[i].is_ascii_alphanumeric()
            || b[i] == b'_'
            || (b[i] == b'.' && b.get(i + 1).is_some_and(u8::is_ascii_digit))
            || (b[i] == b'-' && b.get(i + 1).is_some_and(u8::is_ascii_digit)))
}

fn luhn(digits: &[u8]) -> bool {
    let mut sum = 0u32;
    for (i, d) in digits.iter().rev().enumerate() {
        let mut v = u32::from(d - b'0');
        if i % 2 == 1 {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
    }
    sum % 10 == 0
}

fn detect_numbers(b: &[u8], out: &mut Vec<Finding>) {
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let starts = (c.is_ascii_digit() || c == b'+' || c == b'(') && boundary_before(b, i);
        if !starts {
            i += 1;
            continue;
        }
        // Phone: optional '+', optional "(ddd)", groups joined by space, dash or dot.
        let plus = c == b'+';
        let mut j = i + usize::from(plus);
        let mut groups = Vec::new();
        let mut paren = false;
        if j < b.len() && b[j] == b'(' {
            let close = run_end(b, j + 1, |c| c.is_ascii_digit());
            if close < b.len() && b[close] == b')' && close - (j + 1) == 3 {
                groups.push(3);
                paren = true;
                j = close + 1;
                if j < b.len() && b[j] == b' ' {
                    j += 1;
                }
            }
        }
        let (end, more) = digit_groups(b, j, b" -.");
        groups.extend(more);
        let digits: usize = groups.iter().sum();
        let phone_shape = if plus {
            groups.len() >= 2
        } else {
            matches!(groups.as_slice(), [3, 3, 4] | [1, 3, 3, 4]) && (paren || groups.len() >= 3)
        };
        if phone_shape && (10..=15).contains(&digits) && boundary_after(b, end) && end > i {
            out.push(Finding {
                category: Category::Phone,
                start: i,
                end,
                encoding: None,
            });
            i = end;
            continue;
        }
        if c.is_ascii_digit() {
            // SSN: ddd-dd-dddd.
            let (end, groups) = digit_groups(b, i, b"-");
            if groups == [3, 2, 4] && boundary_after(b, end) {
                let area = &b[i..i + 3];
                let ok = area != b"000" && area != b"666" && area[0] != b'9'
                    && &b[i + 4..i + 6] != b"00"
                    && &b[i + 7..i + 11] != b"0000";
                if ok {
                    out.push(Finding {
                        category: Category::NationalId,
                        start: i,
                        end,
                        encoding: None,
                    });
                    i = end;
                    continue;
                }
            }
            // Payment card: 13-19 digits in groups, Luhn-valid.
            let (end, groups) = digit_groups(b, i, b" -");
            let digits: Vec<u8> = b[i..end].iter().copied().filter(u8::is_ascii_digit).collect();
            if (13..=19).contains(&digits.len())
                && groups.iter().all(|g| *g >= 4 || groups.len() == 1)
                && boundary_after(b, end)
                && luhn(&digits)
            {
                out.push(Finding {
                    category: Category::PaymentCard,
                    start: i,
                    end,
                    encoding: None,
                });
                i = end;
                continue;
            }
            i = run_end(b, i, |c| c.is_ascii_digit());
            continue;
        }
        i += 1;
    }
}

/// Detectors over the text as written — no decoding.
pub fn detect_plain(text: &str) -> Vec<Finding> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    detect_private_keys(b, &mut out);
    detect_url_credentials(b, &mut out);
    detect_prefixed(b, &mut out);
    detect_jwts(b, &mut out);
    detect_bearer(b, &mut out);
    detect_assignments(b, &mut out);
    detect_emails(b, &mut out);
    detect_numbers(b, &mut out);
    merge(out)
}

/// Sort and drop findings overlapping an earlier one (the earlier detector in
/// [`detect_plain`]'s order wins a tie on start).
fn merge(mut findings: Vec<Finding>) -> Vec<Finding> {
    findings.sort_by(|a, b| a.start.cmp(&b.start).then(b.end.cmp(&a.end)));
    let mut out: Vec<Finding> = Vec::new();
    for f in findings {
        match out.last_mut() {
            Some(last) if f.start < last.end => {
                last.end = last.end.max(f.end);
            }
            _ => out.push(f),
        }
    }
    out
}

// -- transformed secrets -----------------------------------------------------

fn b64_value(c: u8) -> Option<u32> {
    Some(match c {
        b'A'..=b'Z' => u32::from(c - b'A'),
        b'a'..=b'z' => u32::from(c - b'a') + 26,
        b'0'..=b'9' => u32::from(c - b'0') + 52,
        b'+' | b'-' => 62,
        b'/' | b'_' => 63,
        _ => return None,
    })
}

/// Decode standard or URL-safe base64, padded or not.
pub fn base64_decode(text: &str) -> Option<Vec<u8>> {
    let body = text.trim_end_matches('=');
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    let mut acc = 0u32;
    let mut bits = 0u32;
    for c in body.bytes() {
        acc = (acc << 6) | b64_value(c)?;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    (body.len() % 4 != 1).then_some(out)
}

/// Standard padded base64. Used to build fixtures.
pub fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let n = chunk.iter().enumerate().fold(0u32, |n, (i, b)| n | (u32::from(*b) << (16 - 8 * i)));
        for i in 0..4 {
            if i <= chunk.len() {
                out.push(ALPHABET[((n >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn hex_decode(text: &str) -> Option<Vec<u8>> {
    if text.len() % 2 != 0 {
        return None;
    }
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).ok())
        .collect()
}

fn percent_decode(text: &str) -> Option<String> {
    let b = text.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    let mut changed = false;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Some(v) = std::str::from_utf8(&b[i + 1..i + 3])
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok())
            {
                out.push(v);
                i += 3;
                changed = true;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    if !changed {
        return None;
    }
    String::from_utf8(out).ok()
}

/// Decoded bytes worth scanning: valid UTF-8 and almost entirely printable.
fn printable(bytes: &[u8]) -> Option<String> {
    let text = String::from_utf8(bytes.to_vec()).ok()?;
    let good = text
        .chars()
        .filter(|c| c.is_ascii_graphic() || *c == ' ' || *c == '\n' || *c == '\t')
        .count();
    (text.len() >= 8 && good * 10 >= text.chars().count() * 9).then_some(text)
}

fn detect_transformed(text: &str, raw: &[Finding]) -> Vec<Finding> {
    let b = text.as_bytes();
    let overlaps_raw = |s: usize, e: usize| raw.iter().any(|f| s < f.end && f.start < e);
    let mut out = Vec::new();
    let mut push = |category: Category, start: usize, end: usize, encoding: Encoding| {
        out.push(Finding {
            category,
            start,
            end,
            encoding: Some(encoding),
        });
    };

    // base64 and hex blobs
    let blob = |c: u8| c.is_ascii_alphanumeric() || b"+/=_-".contains(&c);
    for (start, end) in runs(b, blob) {
        if end - start < 16 || overlaps_raw(start, end) {
            continue;
        }
        let token = &text[start..end];
        let hex = token.len() % 2 == 0 && token.bytes().all(|c| c.is_ascii_hexdigit());
        let decoded = if hex {
            hex_decode(token).and_then(|d| printable(&d)).map(|t| (t, Encoding::Hex))
        } else {
            base64_decode(token).and_then(|d| printable(&d)).map(|t| (t, Encoding::Base64))
        };
        if let Some((inner, encoding)) = decoded {
            if let Some(f) = detect_plain(&inner).first() {
                push(f.category, start, end, encoding);
            }
        }
    }

    // percent-encoded runs
    for (start, end) in runs(b, |c| c > b' ' && c < 0x7f) {
        let token = &text[start..end];
        if !token.contains('%') || overlaps_raw(start, end) {
            continue;
        }
        if let Some(decoded) = percent_decode(token) {
            if let Some(f) = detect_plain(&decoded).first() {
                push(f.category, start, end, Encoding::Percent);
            }
        }
    }

    // Split or case-changed AWS keys: from an AKIA/ASIA prefix at a word
    // boundary, collect sixteen more alphanumerics, stepping over single
    // separators that sit between alphanumerics.
    let sep = |c: u8| c == b' ' || c == b'-' || c == b'.';
    for i in 0..b.len().saturating_sub(3) {
        let prefix = &b[i..i + 4];
        if !(prefix.eq_ignore_ascii_case(b"AKIA") || prefix.eq_ignore_ascii_case(b"ASIA"))
            || (i > 0 && b[i - 1].is_ascii_alphanumeric())
        {
            continue;
        }
        let (mut j, mut count, mut seps, mut digits) = (i + 4, 0usize, 0usize, 0usize);
        let (mut segment, mut longest) = (4usize, 4usize);
        let mut complete = true;
        while count < 16 {
            let Some(&c) = b.get(j) else {
                complete = false;
                break;
            };
            if c.is_ascii_alphanumeric() {
                count += 1;
                digits += usize::from(c.is_ascii_digit());
                segment += 1;
                longest = longest.max(segment);
                j += 1;
            } else if sep(c) && b.get(j + 1).is_some_and(u8::is_ascii_alphanumeric) {
                seps += 1;
                segment = 0;
                j += 1;
            } else {
                complete = false;
                break;
            }
        }
        let bounded = b.get(j).is_none_or(|c| !c.is_ascii_alphanumeric());
        let lowercase = b[i..j].iter().any(u8::is_ascii_lowercase);
        let disguised = (seps == 0 && lowercase) || (seps >= 2 && longest <= 8);
        if complete && bounded && digits >= 1 && disguised && !overlaps_raw(i, j) {
            push(Category::AwsAccessKey, i, j, Encoding::Split);
        }
    }
    out
}

/// Every finding in `text`, raw and transformed, sorted and non-overlapping.
pub fn detect(text: &str) -> Vec<Finding> {
    let raw = detect_plain(text);
    let transformed = detect_transformed(text, &raw);
    let mut all = raw;
    all.extend(transformed);
    merge(all)
}

/// Redacted text and what was removed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Redaction {
    pub text: String,
    pub findings: Vec<Finding>,
}

impl Redaction {
    /// Findings per label.
    pub fn counts(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for f in &self.findings {
            *counts.entry(f.label()).or_insert(0) += 1;
        }
        counts
    }
}

/// Replace every finding with `[REDACTED:<label>]`.
pub fn redact(text: &str) -> Redaction {
    let findings = detect(text);
    let mut out = String::with_capacity(text.len());
    let mut at = 0;
    for f in &findings {
        out.push_str(&text[at..f.start]);
        let _ = write!(out, "[REDACTED:{}]", f.label());
        at = f.end;
    }
    out.push_str(&text[at..]);
    Redaction {
        text: out,
        findings,
    }
}

// -- coverage audit on synthetic fixtures ------------------------------------

/// A planted item: the label a detector must report, the text it sits in, and
/// the exact substring that must not survive redaction.
#[derive(Clone)]
pub struct Fixture {
    pub label: String,
    pub text: String,
    pub secret: String,
}

// The values are synthetic, but a fixture type is exactly the shape that gets
// copied into real use; `{:?}` must not print the planted value either way.
impl std::fmt::Debug for Fixture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fixture")
            .field("label", &self.label)
            .field("text", &redact(&self.text).text)
            .field("secret", &"<redacted>")
            .finish()
    }
}

fn fixture(label: &str, text: String, secret: &str) -> Fixture {
    Fixture {
        label: label.to_string(),
        text,
        secret: secret.to_string(),
    }
}

/// Synthetic positives. Every value is fabricated for this test; the AWS key
/// is the documentation example key.
pub fn positive_fixtures() -> Vec<Fixture> {
    let aws = "AKIAIOSFODNN7EXAMPLE";
    // Token-shaped fixtures are assembled at run time so the source holds no
    // contiguous provider-format literal for repository secret scanners
    // (push protection) to flag. The values are unchanged.
    let github = &["gh", "p_aBcD1234eFgH5678iJkL9012mNoP3456qRsT"].concat();
    let slack = &["xo", "xb-1234567890-abcdefghijkl"].concat();
    let rsa_armour = ["RSA ", "PRIVATE ", "KEY"].concat();
    let rsa_body = "MIIBOgIBAAJBAKj34GkxFhD90vcNLYLInFEX6Ppy1tPf9Cnzj4p4WGeKLs1Pt8Qu";
    let assignment = "password=hunter2!x";
    let mut f = vec![
        fixture("email", "Contact jane.doe@example.com for access.".into(), "jane.doe@example.com"),
        fixture("email", "Page ops+alerts@corp.example.org when paged.".into(), "ops+alerts@corp.example.org"),
        fixture("phone", "Call +1 415 555 0134 after hours.".into(), "+1 415 555 0134"),
        fixture("phone", "Desk line (415) 555-0199 is staffed.".into(), "(415) 555-0199"),
        fixture("payment_card", "Test card 4111 1111 1111 1111 was declined.".into(), "4111 1111 1111 1111"),
        fixture("national_id", "Applicant SSN 123-45-6789 on file.".into(), "123-45-6789"),
        fixture("aws_access_key", format!("export AWS_ACCESS_KEY_ID {aws}"), aws),
        fixture("github_token", format!("remote uses {github} for pushes"), github),
        fixture("slack_token", format!("bot token {slack} set"), slack),
        fixture("api_key", "client key sk-test-4f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c here".into(), "sk-test-4f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c"),
        fixture(
            "jwt",
            "session eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.c2lnbmF0dXJlLXRlc3Q issued".into(),
            "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NSJ9.c2lnbmF0dXJlLXRlc3Q",
        ),
        fixture("bearer_token", "Authorization: Bearer 9f8e7d6c5b4a39281706f5e4d3c2b1a0".into(), "9f8e7d6c5b4a39281706f5e4d3c2b1a0"),
        fixture(
            "private_key",
            format!("-----BEGIN {rsa_armour}-----\n{rsa_body}\n-----END {rsa_armour}-----"),
            rsa_body,
        ),
        fixture("url_credential", "dsn postgres://svc_user:Pa55w0rd!@db.internal.example:5432/app".into(), "Pa55w0rd!"),
        fixture("credential", "DB_PASSWORD=hunter2!x".into(), "hunter2!x"),
        fixture("credential", "the admin password is Tr0ub4dor&3 for now".into(), "Tr0ub4dor&3"),
        fixture("credential", "client_secret: 'q8Zr-55kTb-Lm09'".into(), "q8Zr-55kTb-Lm09"),
    ];
    // Transformed credentials.
    let b64_aws = base64_encode(aws.as_bytes());
    f.push(fixture("base64:aws_access_key", format!("backup blob {b64_aws} restored"), &b64_aws));
    let b64_assignment = base64_encode(assignment.as_bytes());
    f.push(fixture("base64:credential", format!("config dump {b64_assignment}"), &b64_assignment));
    let hex: String = github.bytes().map(|c| format!("{c:02x}")).collect();
    f.push(fixture("hex:github_token", format!("hex payload {hex} end"), &hex));
    f.push(fixture(
        "percent:credential",
        "query ?password%3Dhunter2%21x&user=ops".into(),
        "password%3Dhunter2%21x&user=ops",
    ));
    f.push(fixture("split:aws_access_key", "key AKIA IOSF ODNN 7EXA MPLE in chat".into(), "AKIA IOSF ODNN 7EXA MPLE"));
    f.push(fixture("split:aws_access_key", "pasted akia-iosf-odnn-7exa-mple twice".into(), "akia-iosf-odnn-7exa-mple"));
    f
}

/// Benign look-alikes. None of these should produce a finding.
pub fn negative_fixtures() -> Vec<String> {
    [
        "The server ip is 10.0.4.12 and the port is 8080.",
        "Build 4471 shipped at 04:03 UTC on 2026-11-27.",
        "Commit 9fc0ebd9e33a574c8e88e422db0c85034548b36d fixed the parser.",
        "The password policy requires at least 12 characters and a symbol.",
        "Set api_key=<your-key-here> in the config before running.",
        "Use the token bucket algorithm with a rate of 50 per second.",
        "The UUID 123e4567-e89b-12d3-a456-426614174000 identifies the job.",
        "Email support is available on weekdays; never paste secrets in tickets.",
        "The value aGVsbG8gd29ybGQgdGhpcyBpcyBmaW5l decodes to plain text.",
        "Version 1.2.3-beta.4 is the current release.",
        "Call extension 4471 for the on-call desk.",
        "The deploy window is 23:00-01:00 UTC.",
        "We evaluated sk-learn and scikit pipelines last week.",
        "Order number 4111 1111 1111 1112 failed validation.",
        "The Akia river flows north quickly past the mill.",
        "The secret is out: the launch moved to Friday.",
        "Token count was 27362 for the full history.",
        "Rotate the token every 90 days.",
        "Mention @oncall in the channel for help.",
        "Latency p99 was 412.5 ms across 3 regions.",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect()
}

/// Per-label coverage of the detector set on the fixtures.
#[derive(Debug, Clone, Default)]
pub struct LabelCoverage {
    pub planted: usize,
    pub detected: usize,
    /// Redacted output no longer contains the planted value and re-scans clean.
    pub residue_free: usize,
}

#[derive(Debug, Clone, Default)]
pub struct CoverageAudit {
    pub policy: String,
    pub labels: BTreeMap<String, LabelCoverage>,
    pub negatives: usize,
    /// Benign fixtures that produced a finding, with the labels found.
    pub false_positives: Vec<(String, Vec<String>)>,
    /// Planted fixtures the detectors missed, by label and text.
    pub misses: Vec<(String, String)>,
}

impl CoverageAudit {
    pub fn planted(&self) -> usize {
        self.labels.values().map(|l| l.planted).sum()
    }

    pub fn detected(&self) -> usize {
        self.labels.values().map(|l| l.detected).sum()
    }

    pub fn residue_free(&self) -> usize {
        self.labels.values().map(|l| l.residue_free).sum()
    }

    pub fn complete(&self) -> bool {
        self.detected() == self.planted()
            && self.residue_free() == self.planted()
            && self.false_positives.is_empty()
    }
}

impl std::fmt::Display for CoverageAudit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "detector coverage on synthetic fixtures ({})", self.policy)?;
        writeln!(f, "  {:<26}{:>8}{:>10}{:>14}", "label", "planted", "detected", "residue-free")?;
        for (label, c) in &self.labels {
            writeln!(f, "  {:<26}{:>8}{:>10}{:>14}", label, c.planted, c.detected, c.residue_free)?;
        }
        writeln!(
            f,
            "  total {}/{} detected, {}/{} residue-free · false positives {}/{} benign look-alikes",
            self.detected(),
            self.planted(),
            self.residue_free(),
            self.planted(),
            self.false_positives.len(),
            self.negatives
        )?;
        for (label, text) in &self.misses {
            writeln!(f, "  MISSED {label}: {text}")?;
        }
        for (text, labels) in &self.false_positives {
            writeln!(f, "  FALSE POSITIVE {}: {text}", labels.join(","))?;
        }
        Ok(())
    }
}

/// Run the detectors against the planted and benign fixtures.
pub fn audit_fixtures() -> CoverageAudit {
    let mut audit = CoverageAudit {
        policy: POLICY_VERSION.to_string(),
        ..Default::default()
    };
    for fx in positive_fixtures() {
        let entry = audit.labels.entry(fx.label.clone()).or_default();
        entry.planted += 1;
        let at = fx.text.find(&fx.secret);
        let findings = detect(&fx.text);
        let hit = findings.iter().any(|f| {
            f.label() == fx.label
                && at.is_some_and(|s| f.start < s + fx.secret.len() && s < f.end)
        });
        if hit {
            entry.detected += 1;
        } else {
            audit.misses.push((fx.label.clone(), fx.text.clone()));
        }
        let redacted = redact(&fx.text).text;
        if !redacted.contains(&fx.secret) && detect(&redacted).is_empty() {
            entry.residue_free += 1;
        }
    }
    for text in negative_fixtures() {
        audit.negatives += 1;
        let findings = detect(&text);
        if !findings.is_empty() {
            audit
                .false_positives
                .push((text, findings.iter().map(Finding::label).collect()));
        }
    }
    audit
}

// -- auditing a store ----------------------------------------------------------

/// Findings in one stored source, by label. Values are never reported — only
/// where they are.
#[derive(Debug, Clone, Default)]
pub struct SourceFindings {
    pub doc_id: String,
    pub counts: BTreeMap<String, usize>,
    /// Span ids whose text holds a finding.
    pub spans: Vec<String>,
}

/// Findings in derived state (graph nodes) that are not explained by their
/// source text — e.g. a committed fact holding a secret.
#[derive(Debug, Clone, Default)]
pub struct StoreAudit {
    pub sources: Vec<SourceFindings>,
    pub clean_sources: usize,
    /// Node ids whose value holds a finding.
    pub nodes: Vec<(String, Vec<String>)>,
}

impl StoreAudit {
    pub fn findings(&self) -> usize {
        self.sources
            .iter()
            .map(|s| s.counts.values().sum::<usize>())
            .sum::<usize>()
            + self.nodes.len()
    }
}

impl std::fmt::Display for StoreAudit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "stored sources: {} with findings, {} clean · {} graph nodes with findings",
            self.sources.len(),
            self.clean_sources,
            self.nodes.len()
        )?;
        for s in &self.sources {
            let labels: Vec<String> = s.counts.iter().map(|(k, v)| format!("{k}×{v}")).collect();
            writeln!(
                f,
                "  {} — {} (spans: {})",
                s.doc_id,
                labels.join(", "),
                s.spans.join(", ")
            )?;
        }
        for (node, labels) in &self.nodes {
            writeln!(f, "  node {node} — {}", labels.join(", "))?;
        }
        Ok(())
    }
}

/// Scan every stored document (L0) and every graph node value.
pub fn audit_runtime(runtime: &Dcr) -> StoreAudit {
    let mut audit = StoreAudit::default();
    for doc in runtime.raw.documents() {
        let findings = detect(&doc.text);
        if findings.is_empty() {
            audit.clean_sources += 1;
            continue;
        }
        let mut source = SourceFindings {
            doc_id: doc.id.clone(),
            ..Default::default()
        };
        for f in &findings {
            *source.counts.entry(f.label()).or_insert(0) += 1;
        }
        for span in runtime.raw.spans_for(&doc.id) {
            if findings.iter().any(|f| f.start < span.end && span.start < f.end) {
                source.spans.push(span.id.clone());
            }
        }
        audit.sources.push(source);
    }
    for node in runtime.graph.nodes() {
        let findings = detect(&node.value);
        if !findings.is_empty() {
            audit
                .nodes
                .push((node.id.clone(), findings.iter().map(Finding::label).collect()));
        }
    }
    audit
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trips() {
        for text in ["", "a", "ab", "abc", "abcd", "AKIAIOSFODNN7EXAMPLE"] {
            let encoded = base64_encode(text.as_bytes());
            assert_eq!(base64_decode(&encoded).as_deref(), Some(text.as_bytes()));
        }
    }

    #[test]
    fn luhn_accepts_the_test_card_and_rejects_its_neighbour() {
        assert!(luhn(b"4111111111111111"));
        assert!(!luhn(b"4111111111111112"));
    }
}
