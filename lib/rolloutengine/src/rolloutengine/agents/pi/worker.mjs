// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

import { createInterface } from "node:readline";
import { resolve } from "node:path";

const lines = createInterface({ input: process.stdin })[Symbol.asyncIterator]();
const receive = async () => JSON.parse((await lines.next()).value);
const config = await receive();

// Pi can issue concurrent tool calls. Keep each request paired with its reply.
let pending = Promise.resolve();
function request(message) {
  const result = pending.then(async () => {
    process.stdout.write(JSON.stringify(message) + "\n");
    return receive();
  });
  pending = result.then(() => {});
  return result;
}

globalThis.fetch = async (input, init) => {
  const req = new Request(input, init);
  const url = new URL(req.url);
  if (url.origin !== new URL(config.apiBase).origin || req.method !== "POST") {
    throw new Error("Unexpected Pi network request");
  }
  const reply = await request({ path: url.pathname, body: await req.text() });
  return new Response(reply.body, { status: reply.status, headers: { "Content-Type": reply.type } });
};

const pi = await import(process.argv[2]);
const budget = await import(resolve("budget.mjs"));
async function command(argv, input) {
  const reply = await request({ argv, input });
  if (reply.error) throw new Error(reply.error);
  const output = Buffer.from(reply.output, "base64");
  if (reply.exitCode !== 0) throw new Error(output.toString() || "Guest file operation failed");
  return output;
}

// Pi calls worker realpath for mutation queue keys before remote operations.
// Keep those probes in an empty private namespace.
const root = resolve("guest");
function guest(path) {
  if (path === root) return "/";
  if (!path.startsWith(root + "/")) throw new Error("Invalid guest path");
  return path.slice(root.length);
}
const operations = {
  readFile: path => command(["cat", "--", guest(path)]),
  access: path => command(["test", "-r", guest(path)]),
  mkdir: path => command(["mkdir", "-p", "--", guest(path)]),
  writeFile: (path, content) => command(["sh", "-c", 'cat > "$1"', "write", guest(path)], content),
  async exec(source, _cwd, { onData, timeout }) {
    const reply = await request({ argv: ["bash", "-c", source], timeout });
    if (reply.error) throw new Error(reply.error);
    onData(Buffer.from(reply.output, "base64"));
    return { exitCode: reply.exitCode };
  },
};

const customTools = [
  pi.createReadToolDefinition, pi.createWriteToolDefinition,
  pi.createEditToolDefinition, pi.createBashToolDefinition,
].map(create => {
  const tool = create(config.cwd, { operations });
  // SDK tool contexts normally carry the worker's discovery directory.
  return {
    ...tool,
    async execute(id, args, signal, update) {
      if (tool.name !== "bash") {
        const path = resolve(config.cwd, args.path.replace(/^@/, ""));
        args = { ...args, path: root + path };
      }
      try {
        const result = await tool.execute(id, args, signal, update);
        for (const block of result.content) {
          if (block.type === "text") block.text = block.text.replaceAll(root, "");
        }
        return result;
      } catch (error) {
        throw new Error(error.message.replaceAll(root, ""), { cause: error });
      }
    },
  };
});
const settingsManager = pi.SettingsManager.inMemory({ ...config.settings, retry: { enabled: false } });
const resourceLoader = new pi.DefaultResourceLoader({
  cwd: process.cwd(), agentDir: process.cwd(), settingsManager,
  noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
  extensionFactories: [budget.default, api => {
    api.on("before_agent_start", event => ({
      systemPrompt: event.systemPrompt.replaceAll(process.cwd(), () => config.cwd),
    }));
  }],
});
await resourceLoader.reload();
const modelRuntime = await pi.ModelRuntime.create({ modelsPath: resolve("models.json") });
const model = modelRuntime.getModel(config.provider, config.model);
if (!model) throw new Error("Missing Pi relay model");
const { session, extensionsResult } = await pi.createAgentSession({
  model, modelRuntime, settingsManager, resourceLoader, customTools,
  tools: customTools.map(tool => tool.name), thinkingLevel: config.thinking ?? undefined,
  sessionManager: pi.SessionManager.inMemory(),
});
if (extensionsResult.errors.length) throw new Error(JSON.stringify(extensionsResult.errors));
try {
  process.stdout.write("ready\n");
  await session.prompt(config.instruction, { expandPromptTemplates: false });
  const last = session.messages.at(-1);
  if (last?.stopReason !== "stop") throw new Error(last?.errorMessage ?? "Pi did not finish");
} finally {
  session.dispose();
  process.stdin.destroy();
}
