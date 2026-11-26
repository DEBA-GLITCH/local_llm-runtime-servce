//! Turn a file stem or user-provided name into a unique, URL-safe slug.

/// Lowercase ASCII letters and digits, with runs of other characters replaced
/// by a single dash. An empty result becomes `"model"`.
#[must_use]
pub fn slugify(input: &str) -> String {
    let mut out = String::new();
    let mut pending_dash = false;

    for character in input.chars() {
        let lower = character.to_ascii_lowercase();
        if lower.is_ascii_alphanumeric() {
            if pending_dash && !out.is_empty() {
                out.push('-');
            }
            pending_dash = false;
            out.push(lower);
        } else {
            pending_dash = true;
        }
    }

    if out.is_empty() {
        "model".to_string()
    } else {
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_names() {
        assert_eq!(slugify("Qwen2.5-7B-Instruct"), "qwen2-5-7b-instruct");
        assert_eq!(slugify("llama_3.1_8b"), "llama-3-1-8b");
        assert_eq!(slugify("  Tiny Model  "), "tiny-model");
    }

    #[test]
    fn punctuation_and_unicode_are_separators() {
        assert_eq!(slugify("模型 v1"), "v1");
        assert_eq!(slugify("a/b\\c"), "a-b-c");
    }

    #[test]
    fn empty_becomes_model() {
        assert_eq!(slugify(""), "model");
        assert_eq!(slugify("!!!"), "model");
    }
}
