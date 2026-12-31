// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";
import { includeSampledCharts } from "./sampledCharts.mjs";

const here = (path) => fileURLToPath(new URL(path, import.meta.url));
const samples = process.env.MOCHI_SAMPLED_CHARTS_DIR;
if (process.env.MARINA_PRODUCTION_RELEASE === "1" && !samples) {
  throw new Error("Use web/release_with_charts.py to carry the private sampled charts forward.");
}

const evaldash = createRequire(new URL("../../evaldash/web/package.json", import.meta.url));
const { createRsbuild } = evaldash("@rsbuild/core");
const { pluginVue } = evaldash("@rsbuild/plugin-vue");

const builder = await createRsbuild({
  cwd: here("../../evaldash/web/"),
  rsbuildConfig: {
    plugins: [pluginVue()],
    html: {
      template: "./src/template.html",
      templateParameters: { title: "Mochi rollouts" },
    },
    resolve: {
      alias: {
        vue: here("../../evaldash/web/node_modules/vue"),
        "@": here("../../evaldash/web/src"),
        "@marina": here("../../../web"),
      },
    },
    source: { entry: { index: here("./main.ts") } },
    output: {
      assetPrefix: "./",
      cleanDistPath: true,
      distPath: { root: here("../dist") },
    },
  },
});
await builder.build();

if (samples) await includeSampledCharts(samples, here("../dist/sampled"));
