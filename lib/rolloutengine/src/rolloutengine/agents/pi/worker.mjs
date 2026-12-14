// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

import { randomUUID } from "node:crypto";
import { createInterface } from "node:readline";
import { resolve } from "node:path";

const lines = createInterface({ input: process.stdin })[Symbol.asyncIterator]();
const receive = async () => JSON.parse((await lines.next()).value);
const config = await receive();

// Pi can issue concurrent tool calls. Keep each request paired with its reply.
function requestQueue() {
  let pending = Promise.resolve();
  return function request(message) {
    const result = pending.then(async () => {
      process.stdout.write(JSON.stringify(message) + "\n");
      return receive();
    });
    pending = result.then(() => {});
    return result;
  };
}
const request = requestQueue();

// Pi and its budget extension both use fetch. This process serves one attempt
// and only allows requests to its local relay.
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
const budget = await import(config.budgetPath);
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
  async readFile(path) {
    const reply = await request({ readFile: guest(path) });
    if (reply.error) throw new Error(reply.error);
    return Buffer.from(reply.output, "base64");
  },
  access: path => command(["test", "-r", guest(path)]),
  mkdir: path => command(["mkdir", "-p", "--", guest(path)]),
  writeFile: (path, content) => command(["sh", "-c", 'cat > "$1"', "write", guest(path)], content),
};

// Pi's local Bash accumulator spills to a worker temp file. Keep the log in the
// guest instead, and fetch one extra byte so Pi can detect byte truncation.
async function bash({ command: source, timeout }) {
  const path = `/tmp/pi-bash-${randomUUID()}.log`;
  const reply = await request({
    argv: ["sh", "-c", 'bash -c "$1" > "$2" 2>&1', "pi", source, path], timeout,
  });
  if (reply.error) throw new Error(reply.error);
  const output = await command(["tail", "-c", String(pi.DEFAULT_MAX_BYTES + 1), path]);
  const tail = pi.truncateTail(output.toString());
  let text = tail.content;
  if (tail.truncated) {
    text += `\n\n[Showing last ${tail.outputLines} lines. Full output: ${path}]`;
  } else {
    await command(["rm", "-f", path]);
  }
  if (reply.exitCode !== 0) {
    const status = reply.exitCode === null ? "Command terminated" : `Command exited with code ${reply.exitCode}`;
    throw new Error(`${text}\n\n${status}`);
  }
  return {
    content: [{ type: "text", text: text || "(no output)" }],
    details: tail.truncated ? { fullOutputPath: path } : undefined,
  };
}

const customTools = [
  pi.createReadToolDefinition, pi.createWriteToolDefinition,
  pi.createEditToolDefinition, pi.createBashToolDefinition,
].map(create => {
  const tool = create(config.cwd, { operations });
  // SDK tool contexts normally carry the worker's discovery directory.
  return {
    ...tool,
    async execute(id, args, signal, update) {
      if (tool.name === "bash") return bash(args);
      const path = resolve(config.cwd, args.path.replace(/^@/, ""));
      args = { ...args, path: root + path };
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
const modelRuntime = await pi.ModelRuntime.create({ modelsPath: config.modelsPath });
const model = modelRuntime.getModel(config.provider, config.model);
if (!model) throw new Error("Missing Pi relay model");
const { session, extensionsResult } = await pi.createAgentSession({
  model, modelRuntime, settingsManager, resourceLoader, customTools,
  tools: customTools.map(tool => tool.name), thinkingLevel: config.thinking ?? undefined,
  sessionManager: pi.SessionManager.inMemory(),
});
if (extensionsResult.errors.length) throw new Error(JSON.stringify(extensionsResult.errors));
// The session history can omit a length-limited reply. Observe the same
// message_end events as the in-machine Pi validator.
async function prompt() {
  let last;
  let completed = false;
  session.subscribe(event => {
    if (event.type !== "message_end" || event.message.role !== "assistant") return;
    last = event.message;
    if (["stop", "length", "toolUse"].includes(last.stopReason)) completed = true;
  });
  try {
    process.stdout.write("ready\n");
    await session.prompt(config.instruction, { expandPromptTemplates: false });
    if (last?.stopReason === "error") {
      const error = last.errorMessage ?? "Pi did not finish";
      const contextLimit = new RegExp(config.contextLengthPattern, "i").test(error);
      if (new RegExp(config.authenticationPattern, "i").test(error) || !(completed || contextLimit)) {
        throw new Error(error);
      }
    } else if (!["stop", "length"].includes(last?.stopReason)) {
      throw new Error(last?.errorMessage ?? `Pi did not finish (${last?.stopReason})`);
    }
  } finally {
    session.dispose();
    process.stdin.destroy();
  }
}
await prompt();
