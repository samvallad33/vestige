#![no_main]

use libfuzzer_sys::fuzz_target;
use serde_json::Value;
use vestige_core::codebase::DecisionWhy;
use vestige_rules::mission::{MissionContract, prompt_requires_net_loc_shrink};
use vestige_rules::{
    CompiledRuleSet, RULES_SCHEMA_VERSION, RuleEngine, RuleSurface, compile_memory_to_rules,
    is_imperative_directive_prompt,
};

fuzz_target!(|data: &[u8]| {
    let text_owned = String::from_utf8_lossy(data);
    let text = text_owned.as_ref();

    // 1. DecisionWhy parsing and counterfactual guard must never panic on arbitrary input.
    if let Some(dw) = DecisionWhy::parse_from_content(text) {
        let rendered = dw.render_canonical_block();
        let _ = DecisionWhy::parse_from_content(&rendered);
        let _ = dw.index_tags();
        let _ = dw.compact_guard_summary();
        let _ = dw.check_counterfactual_violation(None, text);
    }

    // 2. Structured JSON/MCP payload parsing across DecisionWhy, MissionContract, and CompiledRuleSet.
    if let Ok(val) = serde_json::from_slice::<Value>(data) {
        let _ = DecisionWhy::from_args_or_content(&val, text);
        let _ = DecisionWhy::validate_required(&val, text);

        let tool_name = val
            .get("tool_name")
            .or_else(|| val.get("toolName"))
            .and_then(Value::as_str)
            .unwrap_or("Write");
        let file_path = val
            .pointer("/tool_input/file_path")
            .or_else(|| val.get("file_path"))
            .and_then(Value::as_str);
        let command = val
            .pointer("/tool_input/command")
            .or_else(|| val.get("command"))
            .and_then(Value::as_str);

        let tags = vec!["owner-directive".to_string(), "pinned".to_string()];
        let compiled = compile_memory_to_rules("mem-fuzz", text, "decision", &tags, "user", 0);
        let set = CompiledRuleSet {
            schema_version: RULES_SCHEMA_VERSION,
            revision: 1,
            updated_at_ms: 0,
            sha256: String::new(),
            rules: compiled,
        };
        let engine = RuleEngine::new(&set);
        let _ = engine.evaluate_stop_message(text);
        let _ = engine.evaluate_text(text, RuleSurface::AllOutput);
        let _ = engine.evaluate_tool_payload(tool_name, file_path, Some(text), command, None);
        let _ = engine.evaluate_tool_order(tool_name, command, &[]);
    }

    // 3. Direct deserialization fuzzing of persisted JSON schemas.
    let _ = serde_json::from_str::<MissionContract>(text);
    if let Ok(set) = serde_json::from_str::<CompiledRuleSet>(text) {
        let engine = RuleEngine::new(&set);
        let _ = engine.evaluate_stop_message(text);
    }

    // 4. Directive & mission classifiers must never panic on malformed text.
    let _ = is_imperative_directive_prompt(text);
    let _ = prompt_requires_net_loc_shrink(text, false);
});
