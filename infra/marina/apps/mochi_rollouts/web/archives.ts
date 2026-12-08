// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

const campaign = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/rl-data-campaign";
const ARCHIVES = "schema_v7/archives";
const TRAIN = "phase=train";
const ZIP = ".zip";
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
  url: new URL(`${mix}/${version}/trajectories-retained/${ARCHIVES}/${TRAIN}/`, `${campaign.replace(/\/+$/, "")}/`).href,
}));

export interface Location {
  path: string;
  archive?: string;
  record?: string;
}

interface ArchivePage {
  entries: { name: string; url: string }[];
  next_token: string | null;
}

type OpenResult =
  | { kind: "archive"; members: string[]; preview: string | null; summary: RolloutSummary | null }
  | { kind: "record"; text: string };

export interface Archive {
  url: string;
  name: string;
  step: number | null;
  number: number;
}

export interface RolloutSummary {
  outcome: "pass" | "partial" | "fail" | "no_response" | "verifier_error" | "unscored";
  stop_reason: string | null;
  reward: number | null;
  member_count: number;
}

const MAX_CACHED_LISTINGS = 4;

export function readLocation(): Location {
  const params = new URLSearchParams(location.hash.slice(1));
  const path = params.get("path") ?? "";
  const archive = params.get("archive") ?? undefined;
  const record = params.get("record") ?? undefined;
  if (path.endsWith(ZIP) && !archive) {
    const folder = path.match(/^(.*\/phase=[^/]+\/)/)?.[1] ?? path.slice(0, path.lastIndexOf("/") + 1);
    return { path: folder, archive: path, record };
  }
  const folder = path.replace(/\/+$/, "");
  const training = folder.endsWith(`/${ARCHIVES}`) ? `${folder}/${TRAIN}/` : path;
  return { path: training, archive, record };
}

export function locationLink({ path, archive, record }: Location): string {
  const params = new URLSearchParams({ path });
  if (archive) params.set("archive", archive);
  if (record) params.set("record", record);
  return `#${params}`;
}

async function request<Result>(endpoint: string, query: URLSearchParams, signal?: AbortSignal): Promise<Result> {
  const response = await fetch(`./api/${endpoint}?${query}`, { signal });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Could not open the rollout path.");
  }
  return data;
}

export function openRecord(url: string, member: string | undefined, signal: AbortSignal) {
  const params = new URLSearchParams({ url });
  if (member) params.set("member", member);
  return request<OpenResult>("open", params, signal);
}

export function summarizeRollout(url: string, signal: AbortSignal) {
  return request<RolloutSummary>("summary", new URLSearchParams({ url }), signal);
}

async function fetchArchives(path: string): Promise<Archive[]> {
  const archives: Omit<Archive, "number">[] = [];
  const params = new URLSearchParams({ url: path });
  while (true) {
    const page = await request<ArchivePage>("archives", params);
    for (const entry of page.entries) {
      const step = entry.url.match(/\/step=(\d+)\//)?.[1];
      archives.push({ ...entry, step: step === undefined ? null : Number(step) });
    }
    if (!page.next_token) break;
    params.set("token", page.next_token);
  }
  return archives
    .sort((a, b) => (a.step ?? 0) - (b.step ?? 0) || a.url.localeCompare(b.url))
    .map((archive, index) => ({ ...archive, number: index + 1 }));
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
