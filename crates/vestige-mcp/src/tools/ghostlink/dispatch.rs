use super::*;

pub(super) async fn execute_strata(
    storage: &Arc<Storage>,
    mode: &str,
    args: &Value,
) -> Result<Value, String> {
    match mode {
        "propose" => engine::propose(storage.as_ref(), &propose_request(args)?),
        "open" => {
            let s = |k: &str| normalize_card_text(str_arg(args, k).unwrap_or(""));
            let card = engine::HypothesisCard {
                claim: s("claim"),
                bridge: s("bridge"),
                discriminator: s("discriminator"),
                predict_if_true: s("predict_if_true"),
                predict_if_false: s("predict_if_false"),
            };
            let (Some(first), Some(second)) =
                (str_arg(args, "first_id"), str_arg(args, "second_id"))
            else {
                return Err("open needs first_id and second_id".into());
            };
            engine::open(storage.as_ref(), first, second, &card)
        }
        "bounty" => {
            let mut request = propose_request(args)?;
            request.lens = Lens::Bridge;
            request.cursor = None;
            engine::bounty(storage.as_ref(), &request)
        }
        "weave" => {
            let outcome =
                str_arg(args, "outcome_type").ok_or("outcome_type is required for weave")?;
            let (Some(first), Some(second)) =
                (str_arg(args, "first_id"), str_arg(args, "second_id"))
            else {
                return Err("weave on a Strata log takes first_id and second_id (the two composed memories) and outcome_type; event_id names a legacy SQLite composition event".into());
            };
            let evidence = parse_evidence_ext(args.get("evidence"))?;
            engine::weave_closing(
                storage.as_ref(),
                first,
                second,
                outcome,
                args.get("lens").and_then(Value::as_str),
                &evidence,
                str_arg(args, "hypothesis_id"),
            )
        }
        "map" => {
            let mut forwarded = args.clone();
            if let Some(object) = forwarded.as_object_mut() {
                object.remove("mode");
            }
            super::super::graph::execute(storage, Some(forwarded)).await
        }
        "inspect" => engine::inspect(
            storage.as_ref(),
            &sub_selector(mode, args)?,
            str_arg(args, "event_id"),
            str_arg(args, "memory_id"),
            limit_arg(args, 10),
        ),
        "explore" => {
            let kind = sub_selector(mode, args)?;
            let from = str_arg(args, "from")
                .or_else(|| str_arg(args, "center_id"))
                .ok_or(
                    "Missing 'from' (or its alias center_id): the exact memory id to explore from",
                )?;
            engine::explore(
                storage.as_ref(),
                &kind,
                from,
                str_arg(args, "to"),
                limit_arg(args, 10),
            )
        }
        "predict" => engine::predict(storage.as_ref(), args.get("context")),
        "harden" => harden(storage, true).await,
        "heal" => {
            let storage_cloned = Arc::clone(storage);
            let args_cloned = args.clone();
            tokio::task::spawn_blocking(move || heal(&storage_cloned, &args_cloned))
                .await
                .map_err(|e| format!("ghostlink heal task failed: {e}"))?
        }
        "reanchor" => execute_reanchor_node(storage.as_ref(), args),
        other => Err(format!("Unknown mode '{other}'.")),
    }
}

pub(super) async fn execute_legacy(
    storage: &Arc<Storage>,
    cognitive: &Arc<Mutex<CognitiveEngine>>,
    mode: &str,
    mut args: Value,
) -> Result<Value, String> {
    let action = match mode {
        "open" => return Err("open is Strata-only: it seals a hypothesis into the log before the test".into()),
        "harden" => return harden(storage, false).await,
        "heal" => return Err("heal is Strata-only: it weaves verdicts onto recorded composition pairs in a Strata log".into()),
        "reanchor" => return execute_reanchor_node(storage.as_ref(), &args),
        "propose" => {
            if Lens::parse(args.get("lens").and_then(Value::as_str))? == Lens::Divergent {
                return Err("lens 'divergent' needs a Strata log (Vestige 4.0); a legacy SQLite store answers lens 'bridge' only".into());
            }
            "never_composed".to_string()
        }
        "bounty" => "bounty_mode".to_string(),
        "weave" => "label".to_string(),
        "map" => "memory_graph".to_string(),
        "predict" => "predict".to_string(),
        "inspect" | "explore" => sub_selector(mode, &args)?,
        other => return Err(format!("Unknown mode '{other}'.")),
    };
    if let Some(object) = args.as_object_mut() {
        for key in [
            "mode",
            "view",
            "kind",
            "lens",
            "cursor",
            "first_id",
            "second_id",
        ] {
            object.remove(key);
        }
        object.insert("action".into(), Value::String(action));
    }
    super::super::graph_unified::execute(storage, cognitive, Some(args)).await
}

pub async fn execute_graph_action_on_strata(
    storage: &Arc<Storage>,
    action: &str,
    args: Option<Value>,
) -> Result<Value, String> {
    let (mode, sub) = mode_for_graph_action(action).ok_or_else(|| {
        format!(
            "Unknown graph action '{action}'. Use chain|associations|bridges|predict|memory_graph|recent|get|memory|neighbors|never_composed|bounty_mode|label."
        )
    })?;
    let mut args = args.unwrap_or_else(|| json!({}));
    if let Some(object) = args.as_object_mut() {
        object.remove("action");
        object.insert("mode".into(), json!(mode));
        if let Some((key, value)) = sub {
            object.insert(key.into(), json!(value));
        }
    }
    let mut result = execute_strata(storage, mode, &args).await?;
    if let Some(object) = result.as_object_mut() {
        object
            .entry("action".to_string())
            .or_insert_with(|| json!(action));
    }
    Ok(result)
}

pub(super) fn drain_pipe<R: std::io::Read + Send + 'static>(
    mut pipe: Option<R>,
) -> std::sync::mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut r) = pipe {
            let _ = r.take(4 * 1024 * 1024).read_to_end(&mut buf);
        }
        let _ = tx.send(buf);
    });
    rx
}
