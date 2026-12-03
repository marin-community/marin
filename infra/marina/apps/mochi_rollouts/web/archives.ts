// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

const campaign = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/rl-data-campaign";
const runs = [
  ["v2-mix-009", "2026.11.27.712"],
  ["v2-mix-009", "2026.11.27.717"],
  ["v2-mix-017", "2026.11.28.728"],
  ["v2-mix-019", "2026.11.27.721"],
  ["v2-mix-026", "2026.11.27.715"],
  ["v2-mix-028", "2026.11.28.726"],
  ["v2-mix-033", "2026.11.27.719"],
  ["v2-mix-043", "2026.11.26.534"],
  ["v3-mix-007", "2026.11.26.533"],
  ["v3-mix-014", "2026.11.27.714"],
  ["v3-mix-036", "2026.11.26.540"],
  ["v3-mix-048", "2026.11.26.532"],
];
export const presets = runs.map(([mix, version]) => ({
  label: `${mix} · ${version}`,
  url: [campaign, mix, version, "trajectories-retained", "schema_v7", "archives", "phase=train", ""].join("/"),
}));

export interface Location {
  path: string;
  archive?: string;
  record?: string;
}

interface FolderPage {
  kind: "folder";
  entries: { name: string; url: string }[];
  next_token: string | null;
}

export type OpenResult = FolderPage
  | { kind: "archive"; members: string[]; preview: string | null }
  | { kind: "record"; text: string };

export interface Archive {
  url: string;
  name: string;
  step: number | null;
}

const MAX_CACHED_LISTINGS = 4;

export function readLocation(): Location {
  const params = new URLSearchParams(location.hash.slice(1));
  const path = params.get("path") ?? "";
  const archive = params.get("archive") ?? undefined;
  const record = params.get("record") ?? undefined;
  if (path.endsWith(".zip") && !archive) {
    const folder = path.match(/^(.*\/phase=[^/]+\/)/)?.[1] ?? path.slice(0, path.lastIndexOf("/") + 1);
    return { path: folder, archive: path, record };
  }
  const training = path.replace(/(\/schema_v7\/archives)\/?$/, "$1/phase=train/");
  return { path: training, archive, record };
}

export function locationLink({ path, archive, record }: Location): string {
  const params = new URLSearchParams({ path });
  if (archive) params.set("archive", archive);
  if (record) params.set("record", record);
  return `#${params}`;
}

export async function openPath(url: string, options: Record<string, string> = {}, signal?: AbortSignal): Promise<OpenResult> {
  const params = new URLSearchParams({ url, ...options });
  const response = await fetch(`./api/open?${params}`, { signal });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Could not open the rollout path.");
  }
  return data;
}

async function fetchArchives(path: string): Promise<Archive[]> {
  const archives: Archive[] = [];
  let token: string | null = null;
  do {
    const page = await openPath(path, token ? { recursive: "true", token } : { recursive: "true" });
    if (page.kind !== "folder") throw new Error("This path did not return a rollout directory.");
    for (const entry of page.entries) {
      const step = entry.url.match(/\/step=(\d+)\//)?.[1];
      archives.push({ ...entry, step: step === undefined ? null : Number(step) });
    }
    token = page.next_token;
  } while (token);
  return archives.sort((a, b) => (a.step ?? 0) - (b.step ?? 0) || a.url.localeCompare(b.url));
}

/** Share pending scans and retain recent successful listings in this tab. */
export function archiveCache() {
  const listings = new Map<string, Promise<Archive[]>>();
  return (path: string) => {
    const existing = listings.get(path);
    if (existing) return existing;
    const pending = fetchArchives(path).catch((error) => {
      if (listings.get(path) === pending) listings.delete(path);
      throw error;
    });
    if (listings.size === MAX_CACHED_LISTINGS) listings.delete(listings.keys().next().value!);
    listings.set(path, pending);
    return pending;
  };
}
