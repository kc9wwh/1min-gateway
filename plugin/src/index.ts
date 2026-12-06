/**
 * OpenCode V2 plugin: installs the 1min.ai Agent Gateway on first activation
 * and registers it as a custom OpenAI-compatible provider.
 */

import { Model, Plugin, Provider } from "@opencode/plugin";

import { configFilePath } from "./config-paths.js";
import { readConfig } from "./gateway-config.js";
import { installGateway } from "./install.js";

const PROVIDER_ID = "1min-gateway";
const SESSION_HEADER = "x-opencode-session-id";

function log(message: string): void {
  console.log(`[1min-gateway] ${message}`);
}

export default Plugin.define({
  id: PROVIDER_ID,
  async setup(ctx) {
    let installedPort: number | null = null;

    try {
      const result = await installGateway(log);
      installedPort = result.port;
    } catch (error) {
      // Never throw out of plugin setup -- OpenCode would fail to load the
      // plugin. Log and fall back to whatever config is on disk (or the
      // default port) so the user can fix the install and reload.
      log(`install failed: ${(error as Error).message}`);
    }

    const fileConfig = await readConfig(configFilePath());
    const port = installedPort ?? fileConfig?.port ?? 8765;
    const baseUrl = `http://127.0.0.1:${port}/v1`;
    const pricing = fileConfig?.pricing ?? {};

    const providerID = Provider.ID.make(PROVIDER_ID);
    const models: Model.Info[] = Object.entries(pricing).map(([modelId, price]) => ({
      ...Model.Info.default(providerID, Model.ID.make(modelId)),
      cost: [
        {
          input: Model.Cost.fields.input.make(price.input),
          output: Model.Cost.fields.output.make(price.output),
          cache: {
            read: Model.Cost.fields.cache.fields.read.zero,
            write: Model.Cost.fields.cache.fields.write.zero,
          },
        },
      ],
    }));

    // Deliberately NOT exposing `restart_gateway` as an agent tool: the
    // gateway restart is intentionally a human-only action, triggered via
    // the `/restart-gateway` slash command, not something the orchestrator
    // or any subagent can invoke on its own.
    await ctx.provider.transform((editor) => {
      editor.add({
        info: {
          ...Provider.Info.empty(providerID),
          name: "1min.ai Gateway",
          activation: "enabled",
          package: "@opencode/ai/providers/openai-compatible",
          settings: {
            baseURL: baseUrl,
            // The gateway holds the real 1min.ai key in its own config, but
            // the openai-compatible client requires a non-empty value.
            apiKey: "not-needed",
          },
        },
        models,
      });
    });

    // Tag every request to this provider with the OpenCode session ID via a
    // header so the gateway can attribute usage/cost per session.
    await ctx.session.hook(
      "model.request",
      (event) => {
        event.headers[SESSION_HEADER] = event.sessionID || "default";
      },
      { providerID: PROVIDER_ID },
    );
  },
});
