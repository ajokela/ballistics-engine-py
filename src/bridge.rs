// The engine's versioned JSON command bridge, exposed as one string-in/string-out
// pyfunction. This is deliberately NOT a typed mirror of the v1 solve DTOs: the bridge
// is a single entry point onto every command the engine's service layer exposes, so
// wrapping the one `&str -> String` function keeps the whole surface reachable — and
// keeps it reachable as the engine grows commands — without this crate having to grow a
// wrapper per field.

use pyo3::prelude::*;

/// Call the engine's versioned JSON command bridge.
///
/// One request envelope in, one response envelope out, both as JSON strings. The
/// bridge is a transport onto the engine's service layer, not a second
/// implementation, so a command routed through here returns exactly what the
/// library service returns.
///
/// Request envelope::
///
///     {"api_version": 1, "command": "solve", "request": {...}}
///
/// `request` is the command's own payload (for ``solve`` that is a v1 solve request,
/// whose own ``schema_version`` is separate from the envelope's ``api_version``).
/// Commands that take no payload — ``meta.capabilities``, ``meta.version`` — may omit
/// it.
///
/// Success envelope::
///
///     {"ok": true, "api_version": 1, "engine_version": "0.51.0",
///      "command": "solve", "result": {...}}
///
/// Failure envelope::
///
///     {"ok": false, "api_version": 1, "engine_version": "0.51.0",
///      "error": {"code": "...", "message": "..."}}
///
/// **Failures come back inside the returned JSON, not as a Python exception.** A
/// malformed envelope, an unknown command, an invalid field, a request over the size
/// limit, and even an internal panic (the bridge is ``catch_unwind`` guarded) all
/// return a well-formed ``{"ok": false, ...}`` document. This function does not parse
/// the response, does not inspect ``ok``, and does not raise on an error envelope —
/// the caller owns the envelope and can ``json.loads`` it if they want objects.
///
/// **A BC always comes with its drag model.** A request that carries a
/// ``ballistic_coefficient`` (or, under ``true.wind`` and ``profile.*``, a ``bc``) without a
/// ``drag_model`` beside it is refused here, as an ``{"ok": false}`` envelope with
/// ``error.code`` ``invalid_value``, before the engine's card service can read it as G7.
///
/// Commands include ``meta.capabilities``, ``meta.version``, ``solve``,
/// ``card.come_ups``, ``card.range_table``, ``card.wind``, ``profile.validate``,
/// ``profile.normalize``, ``true.fit``, ``true.wind``, ``true.tall_target``,
/// ``true.dsf``, ``true.plan``, ``true.dial_plan`` and ``bc5d.info``. The list is
/// build-dependent — this wheel links the engine with default features off, so the
/// PDF- and profile-import-gated commands (``pdf``, ``card.pdf``,
/// ``profile.import_a7p``) are not compiled in. Ask ``meta.capabilities`` rather than
/// assuming; it reports exactly what this build can run.
///
/// ``solve`` is the only route to ``corrections.bc5d_table_path`` and
/// ``atmosphere.pressure_reference``, which the typed inputs in this module cannot
/// carry at all.
///
/// It is also the better route to ``effects.wind_shear_model``, though not the only
/// one: the inputs dict has taken ``wind_shear_model`` for some time, but it accepts
/// only the CLI's five names (anything else is a ``ValueError``). The bridge validates it
/// against a typed enum and tells you which field was wrong.
///
/// Example::
///
///     import json
///     from ballistics_engine import bridge_call
///
///     out = json.loads(bridge_call(json.dumps({
///         "api_version": 1,
///         "command": "meta.version",
///     })))
///     out["result"]["engine_version"]
#[pyfunction]
#[pyo3(text_signature = "(request_json)")]
pub fn bridge_call(py: Python<'_>, request_json: &str) -> PyResult<String> {
    // A BC is never flown without the drag model it was published for. The engine's card
    // service reads a request that omits `drag_model` as G7 (so stored requests reprint), so
    // the refusal comes first, as a failure envelope like every other bridge failure.
    if let Some(path) = bc_without_model(py, request_json)? {
        return Ok(refusal_envelope(py, &path)?);
    }
    // Pure Rust with no Python interaction for the whole call, and a solve is long
    // enough to be worth not blocking other threads on.
    Ok(py.detach(|| ::ballistics_engine::bridge::bridge_call(request_json)))
}

/// The JSON path of the first object in the request that carries a BC (`ballistic_coefficient`
/// as a number, or `bc` as a number under `true.wind` / the profile commands) without a
/// `drag_model` beside it, or `None`. Arrays named `bc_segments` are skipped: their bands read
/// against the request's own model. A request that does not parse is left to the engine.
fn bc_without_model(py: Python<'_>, request_json: &str) -> PyResult<Option<String>> {
    let json = py.import("json")?;
    let Ok(doc) = json.call_method1("loads", (request_json,)) else {
        return Ok(None);
    };
    let Ok(env) = doc.downcast::<pyo3::types::PyDict>() else { return Ok(None) };
    let command: String = env
        .get_item("command")?
        .and_then(|c| c.extract().ok())
        .unwrap_or_default();
    let Some(request) = env.get_item("request")? else { return Ok(None) };
    let bc_key_too = command == "true.wind" || command.starts_with("profile.");
    walk(&request, "$.request", bc_key_too)
}

fn walk(v: &Bound<'_, PyAny>, path: &str, bc_key_too: bool) -> PyResult<Option<String>> {
    use pyo3::types::{PyDict, PyList};
    if let Ok(d) = v.downcast::<PyDict>() {
        let is_num = |k: &str| -> PyResult<bool> {
            Ok(match d.get_item(k)? {
                Some(x) => x.extract::<f64>().is_ok() && !x.is_instance_of::<pyo3::types::PyBool>(),
                None => false,
            })
        };
        let has_bc = is_num("ballistic_coefficient")? || (bc_key_too && is_num("bc")?);
        let has_model = matches!(d.get_item("drag_model")?, Some(m) if !m.is_none());
        if has_bc && !has_model {
            return Ok(Some(path.to_string()));
        }
        for (k, child) in d.iter() {
            let key: String = k.extract().unwrap_or_default();
            if key == "bc_segments" {
                continue;
            }
            if let Some(found) = walk(&child, &format!("{path}.{key}"), bc_key_too)? {
                return Ok(Some(found));
            }
        }
    } else if let Ok(l) = v.downcast::<PyList>() {
        for (i, child) in l.iter().enumerate() {
            if let Some(found) = walk(&child, &format!("{path}[{i}]"), bc_key_too)? {
                return Ok(Some(found));
            }
        }
    }
    Ok(None)
}

/// The failure envelope for a BC without its drag model, in the bridge's own envelope shape.
fn refusal_envelope(py: Python<'_>, path: &str) -> PyResult<String> {
    let json = py.import("json")?;
    let version: String = json
        .call_method1("loads", (::ballistics_engine::bridge::bridge_call(r#"{"api_version":1,"command":"meta.version"}"#),))?
        .get_item("engine_version")?
        .extract()?;
    let message = format!(
        "a BC was given without drag_model at {path}; a BC means nothing without the drag model it was published for, so pass drag_model (g1, g2, g5, g6, g7, g8, gi, gs or ra4)."
    );
    let out = pyo3::types::PyDict::new(py);
    out.set_item("ok", false)?;
    out.set_item("api_version", 1)?;
    out.set_item("engine_version", version)?;
    let err = pyo3::types::PyDict::new(py);
    err.set_item("code", "invalid_value")?;
    err.set_item("message", message)?;
    err.set_item("path", format!("{path}.drag_model"))?;
    out.set_item("error", err)?;
    json.call_method1("dumps", (out,))?.extract()
}
