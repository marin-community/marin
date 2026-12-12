import { apiGet } from '@/composables/useApi'
import type { ArtifactResponse } from '@/types/api'

/** Fetch one sample-referenced artifact (a trajectory, an episode summary, verifier output) as text. */
export function fetchSampleArtifact(runId: string, uri: string): Promise<ArtifactResponse> {
  const params = new URLSearchParams({ uri })
  return apiGet<ArtifactResponse>(`api/runs/${runId}/samples/artifact?${params.toString()}`)
}
