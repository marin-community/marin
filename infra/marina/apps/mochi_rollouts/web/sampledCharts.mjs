// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";

const manifest = new URL("./sampled-assets.json", import.meta.url);

export async function includeSampledCharts(source, destination) {
  const assets = Object.entries(JSON.parse(await readFile(manifest, "utf8")));
  for (const [name, expected] of assets) {
    const data = await readFile(join(source, name));
    const actual = createHash("sha256").update(data).digest("hex");
    if (actual !== expected) throw new Error(`Sampled chart asset has changed: ${name}`);
    const target = join(destination, name);
    await mkdir(dirname(target), { recursive: true });
    await writeFile(target, data);
  }
}
