//! Bringing a tool call's input into the shape its tool's schema declares, just before it runs.
//!
//! Models often send the right value as the wrong JSON type: a number as a string (`"10"`), a
//! whole number as `10.0`, a list or an object as a JSON string of itself, one item where a list
//! was asked for, or `null` for a field they mean to leave out. Each costs a turn when the tool
//! refuses it, so it is converted here instead.
//!
//! Invariants:
//! - A value that already fits a type its schema declares is never touched, so a call that is
//!   right runs exactly as sent. Unions (`anyOf`, `oneOf`) are left as they are.
//! - Only what the tool runs with changes; the call the model made is saved as it sent it.
//! - `null` is dropped only from an optional field whose schema says it cannot be null.

use serde_json::{Map, Number, Value};

/// `input` brought into the shape `schema` declares, as far as it can be without guessing.
pub fn coerced(input: &Value, schema: &Value) -> Value {
    let mut value = input.clone();
    coerce(&mut value, schema);
    value
}

fn coerce(value: &mut Value, schema: &Value) {
    let types = types(schema);
    if !types.is_empty()
        && !types.iter().any(|kind| fits(value, kind))
        && let Some(converted) = types.iter().find_map(|kind| convert(value, kind, schema))
    {
        *value = converted;
    }
    match value {
        Value::Object(map) => coerce_object(map, schema),
        Value::Array(items) => {
            if let Some(item) = schema.get("items").filter(|item| item.is_object()) {
                for value in items {
                    coerce(value, item);
                }
            }
        }
        _ => {}
    }
}

fn coerce_object(map: &mut Map<String, Value>, schema: &Value) {
    let Some(properties) = schema.get("properties").and_then(Value::as_object) else {
        return;
    };
    let required: Vec<&str> = schema.get("required").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_str).collect();
    map.retain(|key, value| {
        let optional = !required.contains(&key.as_str());
        !(value.is_null() && optional && properties.get(key).is_some_and(|property| !allows_null(property)))
    });
    for (key, value) in map.iter_mut() {
        if let Some(property) = properties.get(key) {
            coerce(value, property);
        }
    }
}

fn types(schema: &Value) -> Vec<&str> {
    match schema.get("type") {
        Some(Value::String(kind)) => vec![kind.as_str()],
        Some(Value::Array(kinds)) => kinds.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

fn allows_null(schema: &Value) -> bool {
    let types = types(schema);
    types.is_empty() || types.contains(&"null")
}

fn fits(value: &Value, kind: &str) -> bool {
    match kind {
        "string" => value.is_string(),
        "integer" => value.is_i64() || value.is_u64(),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        _ => true,
    }
}

/// `value` as `kind`, when there is one obvious way to read it so.
fn convert(value: &Value, kind: &str, schema: &Value) -> Option<Value> {
    match (kind, value) {
        ("integer", Value::String(text)) => integer(text.trim()),
        ("integer", Value::Number(number)) => {
            let float = number.as_f64()?;
            (float.is_finite() && float.fract() == 0.0 && float.abs() < 9_007_199_254_740_992.0).then(|| Value::from(float as i64))
        }
        ("number", Value::String(text)) => {
            let text = text.trim();
            integer(text).or_else(|| text.parse::<f64>().ok().and_then(Number::from_f64).map(Value::Number))
        }
        ("boolean", Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "true" => Some(Value::Bool(true)),
            "false" => Some(Value::Bool(false)),
            _ => None,
        },
        ("boolean", Value::Number(number)) => match number.as_f64() {
            Some(1.0) => Some(Value::Bool(true)),
            Some(0.0) => Some(Value::Bool(false)),
            _ => None,
        },
        ("string", Value::Number(number)) => Some(Value::String(number.to_string())),
        ("string", Value::Bool(flag)) => Some(Value::String(flag.to_string())),
        ("array", Value::String(text)) => match serde_json::from_str::<Value>(text.trim()) {
            Ok(parsed @ Value::Array(_)) => Some(parsed),
            Ok(parsed @ Value::Object(_)) if item_types(schema).contains(&"object") => Some(Value::Array(vec![parsed])),
            _ if item_types(schema).contains(&"string") => Some(Value::Array(vec![value.clone()])),
            _ => None,
        },
        // One item where a list was asked for.
        ("array", Value::Object(_)) if item_types(schema).is_empty() || item_types(schema).contains(&"object") => {
            Some(Value::Array(vec![value.clone()]))
        }
        ("object", Value::String(text)) => serde_json::from_str::<Value>(text.trim()).ok().filter(Value::is_object),
        _ => None,
    }
}

fn item_types(schema: &Value) -> Vec<&str> {
    schema.get("items").map(types).unwrap_or_default()
}

fn integer(text: &str) -> Option<Value> {
    text.parse::<i64>().map(Value::from).or_else(|_| text.parse::<u64>().map(Value::from)).ok()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn read_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "offset": { "type": "integer" },
                "limit": { "type": "integer" },
                "literal": { "type": "boolean" },
                "maybe": { "type": ["string", "null"] }
            },
            "required": ["path"]
        })
    }

    #[test]
    fn a_right_call_is_untouched() {
        let input = json!({ "path": "a.rs", "offset": 3, "literal": true, "extra": "kept" });
        assert_eq!(coerced(&input, &read_schema()), input);
    }

    #[test]
    fn primitives_take_the_declared_type() {
        let input = json!({ "path": 42, "offset": "10", "limit": 20.0, "literal": "true" });
        assert_eq!(coerced(&input, &read_schema()), json!({ "path": "42", "offset": 10, "limit": 20, "literal": true }));
        // A fraction is not a whole number, and words are not numbers: left for the tool to refuse.
        let wrong = json!({ "path": "a", "offset": 1.5, "limit": "many" });
        assert_eq!(coerced(&wrong, &read_schema()), wrong);
    }

    #[test]
    fn null_is_dropped_only_from_optional_fields_that_cannot_be_null() {
        let input = json!({ "path": null, "offset": null, "maybe": null });
        assert_eq!(coerced(&input, &read_schema()), json!({ "path": null, "maybe": null }));
    }

    #[test]
    fn lists_come_out_of_strings_and_single_items() {
        let schema = json!({
            "type": "object",
            "properties": {
                "edits": { "type": "array", "items": { "type": "object", "properties": { "old_text": { "type": "string" } } } },
                "files": { "type": "array", "items": { "type": "string" } }
            }
        });
        let stringified = json!({ "edits": "[{\"old_text\": \"a\"}]", "files": "a.rs" });
        assert_eq!(coerced(&stringified, &schema), json!({ "edits": [{ "old_text": "a" }], "files": ["a.rs"] }));
        let single = json!({ "edits": { "old_text": "a" }, "files": "[\"a.rs\", \"b.rs\"]" });
        assert_eq!(coerced(&single, &schema), json!({ "edits": [{ "old_text": "a" }], "files": ["a.rs", "b.rs"] }));
        let one_in_a_string = json!({ "edits": "{\"old_text\": 7}" });
        assert_eq!(coerced(&one_in_a_string, &schema), json!({ "edits": [{ "old_text": "7" }] }));
    }

    #[test]
    fn unions_are_left_alone() {
        let schema = json!({ "type": "object", "properties": { "x": { "anyOf": [{ "type": "integer" }, { "type": "string" }] } } });
        let input = json!({ "x": "10" });
        assert_eq!(coerced(&input, &schema), input);
    }
}
