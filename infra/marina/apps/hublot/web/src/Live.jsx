import { useEffect, useEffectEvent, useState } from 'react';

const clock = new Intl.DateTimeFormat(undefined, { timeStyle: 'medium' });

// Schedule from completion so a slow read never queues more work.
export function usePoll(key, delay, read, immediate = false) {
  const tick = useEffectEvent(read);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!key) return;
    const controller = new AbortController();
    let timer;
    async function poll(first = false) {
      if (first || !document.hidden) {
        setBusy(true);
        await tick(controller.signal);
        if (controller.signal.aborted) return;
        setBusy(false);
      }
      timer = setTimeout(poll, delay);
    }
    if (immediate) poll(true);
    else timer = setTimeout(poll, delay);
    return () => {
      clearTimeout(timer);
      controller.abort();
      setBusy(false);
    };
  }, [key, delay, immediate]);
  return busy;
}

export function LiveStatus({ ended, paused, checked, latest, error, waiting, loading, refreshing, finished,
  onPause, onResume, once, children }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (ended || paused) return;
    const timer = setInterval(() => setNow(Date.now()), 5000);
    return () => clearInterval(timer);
  }, [ended, paused]);
  const stale = (checked && now - checked > 45000) || (latest && now - latest > 120000);
  let label = 'Live';
  if (ended) label = 'Run ended';
  else if (paused) label = 'Paused';
  else if (error) label = checked ? 'Stale' : 'Error';
  else if (loading) label = 'Loading';
  else if (waiting) label = 'Waiting';
  else if (stale) label = 'Stale';
  return <div className="live-strip">
    <strong data-state={label} aria-busy={label === 'Live' && refreshing}>{label}</strong>
    {latest && <span>Latest activity {ended ? new Date(latest).toLocaleString() : clock.format(latest)}</span>}
    {finished != null && <span>Latest saved attempt finished {new Date(finished).toLocaleString()}</span>}
    {checked && <span>Checked {clock.format(checked)}</span>}
    {error && <span role="alert">{error}</span>}
    {children}
    {onResume && (ended || paused
      ? <button type="button" onClick={onResume}>{ended || once ? 'Check latest' : 'Follow latest'}</button>
      : <button type="button" onClick={onPause}>Pause</button>)}
  </div>;
}
