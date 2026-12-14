// pre_route hook: refuse requests whose prompt looks like it carries a secret.
//
// Load it at runtime:
//   lmdistill plugin load --name block_secrets --path examples/plugins/block_secrets.rhai --hook pre_route
// or from the config file:
//   plugins:
//     enabled: true
//     paths: [examples/plugins/block_secrets.rhai]
//     hooks:
//       pre_route: [block_secrets]
//
// The proxy passes the request context as a JSON string in `context_json`
// (tenant_id, request_id, model, prompt_preview, routing_strategy, ...).
// Return #{ action: "block", reason: "..." } to refuse the request with HTTP 403,
// #{ model: "..." } to change the upstream model, or () to let it through.

fn pre_route() {
    let ctx = parse_json(context_json);
    let prompt = ctx.prompt_preview;
    if prompt.contains("BEGIN PRIVATE KEY") || prompt.contains("AKIA") {
        return #{ action: "block", reason: "prompt appears to contain a credential" };
    }
    ()
}
