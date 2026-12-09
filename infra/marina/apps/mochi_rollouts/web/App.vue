<script setup lang="ts">
// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

import { computed, nextTick, onMounted, onUnmounted, ref, watch } from "vue";
import RolloutTranscript from "./RolloutTranscript.vue";
import RolloutStatus from "./RolloutStatus.vue";
import { archiveCache, locationLink, openRecord, presets, readLocation, type Archive, type Location, type RolloutSummary } from "./archives";
import { useVisibleSummaries } from "./visibleSummaries";

const PAGE_SIZE = 50;
const SAMPLED_CHARTS = "./sampled/index.html";
const cachedArchives = archiveCache();
const state = ref(readLocation());
const inputPath = ref(state.value.path);
const archives = ref<Archive[]>([]);
const listingStatus = ref("");
const listingFailed = ref(false);
const retry = ref(0);
const step = ref("");
const filter = ref("");
const page = ref(0);
const members = ref<string[]>([]);
const selectedMember = ref("");
const selectedSummary = ref<RolloutSummary | null>(null);
const text = ref("");
const recordStatus = ref("");
const showCharts = ref(false);
const archiveList = ref<HTMLElement | null>(null);
const archivePanel = ref<HTMLElement | null>(null);
const detailPanel = ref<HTMLElement | null>(null);
let revealOnLoad = false;

const selectedRun = computed(() => presets.find((run) => run.url === state.value.path));
const directRecord = computed(() => /\.jsonl?(\.gz)?$/.test(state.value.path));
const steps = computed(() => [...new Set(archives.value.flatMap((archive) => archive.step === null ? [] : [archive.step]))]);
const filtered = computed(() => {
  const needle = filter.value.trim().toLowerCase();
  return archives.value.filter((archive) =>
    (!step.value || String(archive.step) === step.value) && archive.name.toLowerCase().includes(needle)
  );
});
const shown = computed(() => filtered.value.slice(page.value * PAGE_SIZE, (page.value + 1) * PAGE_SIZE));
const summaries = useVisibleSummaries(archiveList, shown);
const start = computed(() => page.value * PAGE_SIZE);
const end = computed(() => Math.min(start.value + PAGE_SIZE, filtered.value.length));
const position = computed(() => filtered.value.findIndex((archive) => archive.url === state.value.archive));

function shortId(name: string) {
  const id = name.replace(/\.zip$/, "");
  return id.length > 24 ? `${id.slice(0, 12)}…${id.slice(-8)}` : id;
}

function navigate(target: Location, replace = false) {
  if (replace) {
    history.replaceState(null, "", locationLink(target));
    state.value = readLocation();
  } else {
    location.hash = locationLink(target);
  }
}

function syncLocation() {
  state.value = readLocation();
}

function openInput() {
  const path = inputPath.value.trim();
  if (!path) return;
  if (path === state.value.path) retry.value++;
  else navigate({ path });
}

function changePage(next: number) {
  page.value = next;
  archiveList.value?.scrollTo(0, 0);
}

function adjacent(offset: number) {
  const index = position.value + offset;
  const archive = filtered.value[index];
  if (!archive) return;
  changePage(Math.floor(index / PAGE_SIZE));
  navigate({ path: state.value.path, archive: archive.url });
}

async function alignSelection(list: Archive[], url: string) {
  const index = list.findIndex((archive) => archive.url === url);
  if (index < 0) return;
  changePage(Math.floor(index / PAGE_SIZE));
  await nextTick();
  const selected = archiveList.value?.querySelector<HTMLElement>("[aria-current]");
  if (selected && archiveList.value) {
    archiveList.value.scrollTo(0, selected.offsetTop - archiveList.value.offsetTop);
  }
}

watch([step, filter], () => changePage(0));

watch([() => state.value.path, retry], async ([path], _previous, onCleanup) => {
  let current = true;
  onCleanup(() => { current = false; });
  inputPath.value = path;
  archives.value = [];
  step.value = "";
  filter.value = "";
  changePage(0);
  listingStatus.value = "";
  listingFailed.value = false;
  if (!path || directRecord.value) return;
  listingStatus.value = "Loading rollouts…";
  try {
    const all = await cachedArchives(path);
    if (!current) return;
    archives.value = all;
    listingStatus.value = all.length ? "" : "No rollouts found under this path.";
    if (!state.value.archive && all.length) {
      navigate({ path, archive: all[0].url }, true);
    } else {
      await alignSelection(all, state.value.archive ?? "");
    }
  } catch (error) {
    if (current) {
      listingFailed.value = true;
      listingStatus.value = (error as Error).message;
    }
  }
}, { immediate: true });

watch([
  () => state.value.path,
  () => state.value.archive,
  () => state.value.record,
], async ([path, archive, member], _previous, onCleanup) => {
  const request = new AbortController();
  onCleanup(() => request.abort());
  text.value = "";
  members.value = [];
  selectedMember.value = "";
  selectedSummary.value = null;
  recordStatus.value = "";
  if (!archive && !directRecord.value) return;
  recordStatus.value = "Opening rollout…";
  try {
    const data = await openRecord(archive ?? path, member, request.signal);
    if (request.signal.aborted) return;
    recordStatus.value = "";
    if (data.kind === "record") {
      text.value = data.text;
    } else if (data.kind === "archive") {
      members.value = data.members;
      selectedMember.value = member ?? data.members[0] ?? "";
      selectedSummary.value = data.summary;
      text.value = data.preview ?? "";
      if (!text.value) recordStatus.value = "This rollout has no conversations.";
    }
  } catch (error) {
    if (!request.signal.aborted) recordStatus.value = (error as Error).message;
  }
  if (!request.signal.aborted && revealOnLoad) {
    revealOnLoad = false;
    await nextTick();
    detailPanel.value?.focus({ preventScroll: true });
    detailPanel.value?.scrollIntoView({ block: "start" });
  }
}, { immediate: true });

onMounted(async () => {
  window.addEventListener("hashchange", syncLocation);
  try {
    showCharts.value = (await fetch(SAMPLED_CHARTS, { method: "HEAD" })).ok;
  } catch (error) {
    console.warn("Could not check whether the sampled charts are available.", error);
  }
});
onUnmounted(() => window.removeEventListener("hashchange", syncLocation));

function revealTranscript(event: MouseEvent, url: string) {
  if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  if (!detailPanel.value || !archivePanel.value) return;
  if (detailPanel.value.offsetLeft > archivePanel.value.offsetLeft) return;
  if (url === state.value.archive && text.value) {
    detailPanel.value?.scrollIntoView({ block: "start" });
  } else {
    revealOnLoad = true;
  }
}
</script>

<template>
  <main class="workspace">
    <header class="workspace-header">
      <div class="brand">
        <h1>Mochi rollouts</h1>
        <nav class="brand-links" aria-label="Mochi views">
          <a v-if="showCharts" class="chart-tab" :href="SAMPLED_CHARTS">Sampled charts</a>
          <details class="references">
            <summary>Campaign sources</summary>
            <div class="reference-links">
              <a href="https://github.com/marin-community/marin-logbooks/issues/91">Campaign logbook</a>
              <a href="https://huggingface.co/datasets/open-athena/mochi-rl-129-rollout-sample">.129 sample dataset</a>
              <a href="https://huggingface.co/datasets/open-athena/mochi-rl-v2-mix-026-sample-traces">v2-mix-026 sample dataset</a>
            </div>
          </details>
        </nav>
      </div>
      <div class="source-controls">
        <label class="preset">
          <span>Mochi run</span>
          <select :value="selectedRun?.url ?? ''" @change="navigate({ path: ($event.target as HTMLSelectElement).value })">
            <option value="" disabled>Choose a run</option>
            <option v-for="run in presets" :key="run.url" :value="run.url">{{ run.label }}</option>
          </select>
        </label>
        <form class="source-form" @submit.prevent="openInput">
          <label for="path">Rollout path</label>
          <div>
            <input id="path" v-model="inputPath" :title="inputPath" spellcheck="false" required placeholder="s3://bucket/path or gs://bucket/path" />
            <button class="primary">Open</button>
          </div>
        </form>
      </div>
    </header>

    <div class="panels">
      <aside ref="archivePanel" class="archive-panel" aria-label="Training rollout list">
        <header class="panel-heading">
          <h2>Rollouts</h2>
          <span v-if="archives.length" class="count">{{ filtered.length.toLocaleString() }}</span>
        </header>
        <div v-if="archives.length" class="archive-controls">
          <label>
            <span class="sr-only">Training step</span>
            <select v-model="step" aria-label="Training step">
              <option value="">All steps</option>
              <option v-for="item in steps" :key="item" :value="String(item)">Step {{ item }}</option>
            </select>
          </label>
          <input v-model="filter" type="search" aria-label="Filter by ID" placeholder="Filter by ID" />
        </div>
        <div v-if="listingStatus" class="empty" role="status">
          {{ listingStatus }}
          <button v-if="listingFailed" type="button" @click="retry++">Retry</button>
        </div>
        <p v-else-if="!state.path" class="empty">Choose a Mochi run or open a rollout path.</p>
        <p v-else-if="!filtered.length && archives.length" class="empty">No rollouts match these filters.</p>
        <nav ref="archiveList" class="archive-list" aria-label="Rollouts">
          <a
            v-for="archive in shown"
            :key="archive.url"
            :href="locationLink({ path: state.path, archive: archive.url })"
            :aria-current="archive.url === state.archive ? 'true' : undefined"
            :title="archive.name"
            :data-rollout-url="archive.url"
            @click="revealTranscript($event, archive.url)"
          >
            <span class="rollout-row-title">
              <span v-if="archive.step !== null" class="step-label">Step {{ archive.step }}</span>
              <span class="rollout-label">Rollout {{ archive.number }}</span>
              <span class="archive-id">{{ shortId(archive.name) }}</span>
            </span>
            <RolloutStatus
              :summary="(archive.url === state.archive ? selectedSummary : null) ?? summaries.get(archive.url)"
              :selected="archive.url === state.archive && selectedSummary !== null"
            />
          </a>
        </nav>
        <div v-if="filtered.length > PAGE_SIZE" class="paging">
          <button type="button" :disabled="page === 0" aria-label="Previous rollouts" @click="changePage(page - 1)">←</button>
          <span>{{ start + 1 }}–{{ end }} of {{ filtered.length }}</span>
          <button type="button" :disabled="end >= filtered.length" aria-label="Next rollouts" @click="changePage(page + 1)">→</button>
        </div>
      </aside>

      <section ref="detailPanel" class="detail-panel" aria-label="Rollout transcript" tabindex="-1">
        <div v-if="position >= 0 || members.length > 1" class="detail-actions">
          <label v-if="members.length > 1" class="member-picker">
            <span>Conversation</span>
            <select
              aria-label="Conversation"
              :value="selectedMember"
              @change="navigate({ path: state.path, archive: state.archive, record: ($event.target as HTMLSelectElement).value })"
            >
              <option v-for="(member, index) in members" :key="member" :value="member">{{ index + 1 }} of {{ members.length }}</option>
            </select>
          </label>
          <div v-if="position >= 0" class="adjacent">
            <button type="button" :disabled="position === 0" aria-label="Previous rollout" @click="adjacent(-1)">←</button>
            <span>{{ position + 1 }} of {{ filtered.length }}</span>
            <button type="button" :disabled="position + 1 >= filtered.length" aria-label="Next rollout" @click="adjacent(1)">→</button>
          </div>
        </div>
        <p v-if="recordStatus" role="status" class="empty">{{ recordStatus }}</p>
        <RolloutTranscript v-else-if="text" :text="text" />
        <div v-else class="detail-empty">
          <h2>Rollout transcript</h2>
          <p>{{ state.path ? "Select a rollout to read its conversation." : "Open a run to browse its conversations." }}</p>
        </div>
      </section>
    </div>
  </main>
</template>
