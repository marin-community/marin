// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

import { ref, watch, type Ref } from "vue";
import { summarizeRollout, type Archive, type RolloutSummary } from "./archives";

const CONCURRENT_READS = 4;
const MAX_SUMMARIES = 400;

export function useVisibleSummaries(list: Ref<HTMLElement | null>, rows: Readonly<Ref<Archive[]>>) {
  const summaries = ref(new Map<string, RolloutSummary | null>());

  watch([list, rows], ([element], _previous, onCleanup) => {
    if (!element) return;
    const controller = new AbortController();
    const waiting = new Map<string, Element>();
    const unavailable = new Set<string>();
    let active = 0;

    function readNext() {
      while (active < CONCURRENT_READS && !controller.signal.aborted) {
        const queued = waiting.entries().next().value;
        if (!queued) return;
        const [url, target] = queued;
        waiting.delete(url);
        observer.unobserve(target);
        active++;
        summarizeRollout(url, controller.signal)
          .catch((error: unknown) => {
            if (!controller.signal.aborted) {
              console.debug("Could not load rollout status.", error);
              unavailable.add(url);
            }
            return null;
          })
          .then((summary) => {
            if (controller.signal.aborted) return;
            if (summaries.value.size === MAX_SUMMARIES) {
              const oldest = summaries.value.keys().next().value;
              if (oldest !== undefined) summaries.value.delete(oldest);
            }
            summaries.value.set(url, summary);
          })
          .finally(() => {
            active--;
            readNext();
          });
      }
    }

    const observer = new IntersectionObserver((entries) => {
      for (const entry of entries) {
        const target = entry.target as HTMLElement;
        const url = target.dataset.rolloutUrl;
        if (!url) continue;
        if (entry.isIntersecting) waiting.set(url, target);
        else waiting.delete(url);
      }
      readNext();
    }, { root: element, rootMargin: "64px 0px" });

    for (const row of element.querySelectorAll<HTMLElement>("[data-rollout-url]")) {
      const url = row.dataset.rolloutUrl;
      if (url && !summaries.value.has(url)) observer.observe(row);
    }

    onCleanup(() => {
      observer.disconnect();
      controller.abort();
      for (const url of unavailable) summaries.value.delete(url);
    });
  }, { flush: "post" });

  return summaries;
}
