// SkyRL names each training job <run ID>-<attempt ID> in marin/rl/skyrl.py.
// The controller can omit the launch command for jobs on peer clusters.
export function hublotLink(host: string, jobId: string, startMs?: number): string | null {
  if (host !== 'iris.oa.dev' || !/-a[0-9a-f]{11}$/.test(jobId)) return null
  const url = new URL('https://marina.oa.dev/hublot/')
  url.searchParams.set('run', jobId)
  if (startMs) url.searchParams.set('date', new Date(startMs).toISOString().slice(0, 10))
  return url.href
}
