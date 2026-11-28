//! Bounded lexical quality checks. Findings are review leads, never a claim of
//! complete semantic analysis of every language or proof that code is safe.

use serde::Serialize;

const SPELLING: &[(&str, &str)] = &[
    ("teh", "the"), ("recieve", "receive"), ("seperate", "separate"), ("occured", "occurred"),
    ("definately", "definitely"), ("functoin", "function"), ("speling", "spelling"),
    ("mispelling", "misspelling"), ("nvidea", "NVIDIA"), ("dynmiac", "dynamic"),
    ("dataptive", "adaptive"), ("adaptaion", "adaptation"), ("deisng", "design"),
    ("imporvements", "improvements"), ("imporve", "improve"), ("ahrnes", "harness"),
    ("eveyr", "every"), ("languga", "language"), ("whihc", "which"),
];

/// Correct a small, explicit English typo vocabulary only in prose. Fenced
/// code, inline code, paths, URLs, identifiers and quoted text stay literal.
#[must_use]
pub fn correct_prose(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut fenced = false;
    let mut inline = false;
    let mut quoted = false;
    for line in text.split_inclusive('\n') {
        if line.trim_start().starts_with("```") || line.trim_start().starts_with("~~~") {
            fenced = !fenced;
            output.push_str(line);
            continue;
        }
        if fenced { output.push_str(line); continue; }
        for token in line.split_inclusive(char::is_whitespace) {
            if token.contains('`') { inline = !inline; output.push_str(token); continue; }
            if token.contains('"') || token.contains('\'') { quoted = !quoted; output.push_str(token); continue; }
            if inline || quoted || token.contains(['/', '\\', '_', '@', '=']) || token.chars().any(|c| c.is_ascii_digit()) {
                output.push_str(token);
                continue;
            }
            let word = token.trim_matches(|c: char| !c.is_ascii_alphabetic());
            let lower = word.to_ascii_lowercase();
            if let Some((_, replacement)) = SPELLING.iter().find(|(typo, _)| *typo == lower) {
                let start = token.find(word).unwrap_or(0);
                output.push_str(&token[..start]);
                if word.chars().all(|c| c.is_ascii_uppercase()) {
                    output.push_str(&replacement.to_ascii_uppercase());
                } else if word.chars().next().is_some_and(|c| c.is_ascii_uppercase()) {
                    let mut chars = replacement.chars();
                    if let Some(first) = chars.next() { output.extend(first.to_uppercase()); }
                    output.extend(chars);
                } else { output.push_str(replacement); }
                output.push_str(&token[start + word.len()..]);
            } else { output.push_str(token); }
        }
        inline = false;
        quoted = false;
    }
    output
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CodeFinding {
    pub line: usize,
    pub rule: &'static str,
    pub detail: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct CodeAudit {
    pub language: &'static str,
    pub coverage: &'static str,
    pub findings: Vec<CodeFinding>,
}

fn language(path: &str) -> &'static str {
    match path.rsplit('.').next().unwrap_or("") {
        "rs" => "rust", "py" | "pyi" => "python", "js" | "jsx" | "mjs" | "cjs" => "javascript",
        "ts" | "tsx" => "typescript", "go" => "go", "java" => "java", "cs" => "csharp",
        "c" | "h" | "cpp" | "cc" | "hpp" => "c/c++", "rb" => "ruby", "php" => "php",
        "swift" => "swift", "kt" | "kts" => "kotlin", "sh" | "bash" | "zsh" => "shell",
        "lua" => "lua", "scala" => "scala", "ex" | "exs" => "elixir", _ => "generic",
    }
}

/// Strip comments and literal contents while preserving line numbers. This is
/// deliberately lexical; macros, dynamic dispatch and arbitrary encodings need
/// a language parser and a human review.
fn code_mask(text: &str, language: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut index = 0;
    let mut quote = None;
    let mut block = false;
    let mut line = false;
    while let Some(&c) = chars.get(index) {
        let next = chars.get(index + 1).copied();
        if c == '\n' { result.push(c); line = false; index += 1; continue; }
        if line { result.push(' '); index += 1; continue; }
        if block {
            if c == '*' && next == Some('/') { block = false; result.push_str("  "); index += 2; }
            else { result.push(' '); index += 1; }
            continue;
        }
        if let Some(delimiter) = quote {
            if c == '\\' { result.push_str("  "); index += 2; continue; }
            if c == delimiter { quote = None; }
            result.push(' '); index += 1; continue;
        }
        if c == '/' && next == Some('*') { block = true; result.push_str("  "); index += 2; continue; }
        if c == '/' && next == Some('/') || c == '#' && matches!(language, "python" | "ruby" | "shell" | "php" | "elixir")
            || c == '-' && next == Some('-') && language == "lua"
        { line = true; result.push(' '); index += 1; continue; }
        if matches!(c, '"' | '\'' | '`') {
            // A Rust lifetime is not a quoted string.
            if c == '\'' && language == "rust" && next.is_some_and(|c| c.is_ascii_alphabetic()) && chars.get(index + 2) != Some(&'\'') {
                result.push(c); index += 1; continue;
            }
            quote = Some(c); result.push(' '); index += 1; continue;
        }
        result.push(c); index += 1;
    }
    result
}

#[must_use]
pub fn audit_code(path: &str, text: &str) -> CodeAudit {
    let language = language(path);
    let bounded: String = text.chars().take(262_144).collect();
    let masked = code_mask(&bounded, language);
    let lines: Vec<&str> = masked.lines().collect();
    let mut findings = Vec::new();
    for (index, line) in lines.iter().enumerate() {
        let compact: String = line.chars().filter(|c| !c.is_whitespace()).collect();
        let mut add = |rule, detail| {
            if findings.len() < 256 { findings.push(CodeFinding { line: index + 1, rule, detail }); }
        };
        if ["unwrap", "expect", "unwrap_err", "expect_err"].iter().any(|method| compact.contains(&format!(".{method}("))) {
            add("panic-on-error", "Replace panicking extraction with explicit error propagation or a reviewed branch.");
        }
        if compact.contains(".unwrap_or(") || compact.contains(".unwrap_or_default(") || compact.contains(".unwrap_or_else(") {
            add("fallback-review", "Verify this fallback does not hide a failure; fallbacks on Option may be intentional.");
        }
        if compact.contains("let_=") || compact.contains("ifletErr(_)") || compact.contains(&format!(".{}();", "ok"))
            || compact.starts_with("_,_=") || compact.starts_with("_=recover(")
            || compact.contains("onErrorResume") || compact.contains("onErrorReturn")
        { add("discarded-error", "A result or error may be discarded; handle it or report why recovery is valid."); }
        if (line.contains("catch") || line.contains("rescue") || line.contains("except")) && !line.trim_start().starts_with("//") {
            let tail = lines[index..].iter().take(8).copied().collect::<Vec<_>>().join(" ");
            let tail: String = tail.chars().filter(|c| !c.is_whitespace()).collect();
            if tail.contains("{}") || tail.contains(":pass") || tail.contains(":...") || tail.contains("{returnnull;}")
                || tail.contains("{returnfalse;}") || tail.contains(":continue") || tail.contains("{continue;}")
            { add("swallowed-exception", "An empty or silent exception handler may hide a failure."); }
            if compact.starts_with("except:") || compact.starts_with("exceptException") || compact.contains("catch(...)")
                || compact.contains("catch(Exception") || compact.contains("catch(Throwable") || compact.contains("catch{}")
            { add("broad-exception", "Review broad exception handling and preserve the underlying failure."); }
        }
        if language == "shell" && (compact.contains("||true") || compact.contains("2>/dev/null") || compact == "set+e") {
            add("suppressed-shell-error", "Check exit status and retain useful error output.");
        }
        if compact.contains("rm-rf") || compact.contains("rm-fr") || compact.contains("Remove-Item") && compact.contains("-Recurse") {
            add("destructive-command", "Destructive commands are unavailable to the live harness.");
        }
    }
    for (index, line) in bounded.lines().enumerate() {
        if findings.len() >= 256 { break; }
        let lower = line.to_ascii_lowercase();
        if ["base64", "fromhex(", "frombase64string", "\\x", "\\u00", "decodeuricomponent", "encodedcommand"]
            .iter().any(|pattern| lower.contains(pattern))
        { findings.push(CodeFinding { line: index + 1, rule: "encoded-content", detail: "Inspect the encoding. Decoding requires manual approval and the decoded result remains untrusted data." }); }
    }
    CodeAudit { language, coverage: "bounded lexical heuristics; findings require review; absence of findings is not proof of safety", findings }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spelling_preserves_code_paths_identifiers_and_quotes() {
        let input = "Fix teh functoin in recieve.rs and `teh`:\n```rust\nlet teh = 1;\n```\n\"teh quote\" and foo/recieve and teh_value\n";
        let corrected = correct_prose(input);
        assert!(corrected.starts_with("Fix the function"));
        assert!(corrected.contains("recieve.rs") && corrected.contains("`teh`"));
        assert!(corrected.contains("let teh = 1;") && corrected.contains("\"teh quote\""));
        assert!(corrected.contains("foo/recieve") && corrected.contains("teh_value"));
    }

    #[test]
    fn exception_patterns_cover_language_families_with_a_clean_control() {
        for (path, code) in [
            ("a.rs", include_str!("../tests/fixtures/errors.rs.txt")),
            ("a.py", "try:\n  f()\nexcept Exception:\n  pass"),
            ("a.ts", "try { f(); } catch (e) { /* swallowed */ }"),
            ("a.java", "try { f(); } catch (Exception e) {}"),
            ("a.cs", "try { F(); } catch {}"),
            ("a.go", "_, _ = f()"),
            ("a.sh", "run || true"),
            ("a.cpp", "try { f(); } catch (...) {}"),
        ] { assert!(!audit_code(path, code).findings.is_empty(), "{path}"); }
        assert!(audit_code("a.rs", include_str!("../tests/fixtures/clean.rs.txt")).findings.is_empty());
        assert!(audit_code("a.py", "try:\n f()\nexcept ValueError as e:\n log(e)\n raise").findings.is_empty());
        assert!(audit_code("a.unknown", include_str!("../tests/fixtures/errors.rs.txt")).findings.iter().any(|finding| finding.rule == "panic-on-error"));
    }
}
