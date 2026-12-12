// SkyRL names each training job <run ID>-<attempt ID> in marin/rl/skyrl.py.
// The controller can omit the launch command for jobs on peer clusters.
export function hublotLink(host: string, jobId: string): string | null {
  if (host !== 'iris.oa.dev' || !/-a[0-9a-f]{11}$/.test(jobId)) return null
  return `https://marina.oa.dev/hublot/?run=${encodeURIComponent(jobId)}`
}
