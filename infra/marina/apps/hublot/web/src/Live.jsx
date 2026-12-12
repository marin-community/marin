import { useEffect, useEffectEvent, useState } from 'react';

const clock = new Intl.DateTimeFormat(undefined, { timeStyle: 'medium' });

// Schedule from completion so a slow read never queues more work.
export function usePoll(key, delay, read) {
  const tick = useEffectEvent(read);
  useEffect(() => {
    if (!key) return;
    const controller = new AbortController();
    let timer;
    async function poll() {
      if (!document.hidden) await tick(controller.signal);
      if (!controller.signal.aborted) timer = setTimeout(poll, delay);
    }
    timer = setTimeout(poll, delay);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [key, delay]);
}

export function LiveStatus({ ended, paused, checked, latest, error, waiting, onPause, onResume, once, children }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    if (ended || paused) return;
    const timer = setInterval(() => setNow(Date.now()), 5000);
    return () => clearInterval(timer);
  }, [ended, paused]);
  const stale = (checked && now - checked > 45000) || (latest && now - latest > 120000);
  const label = ended ? 'Run ended' : paused ? 'Paused' : error ? 'Stale' : waiting ? 'Waiting' : stale ? 'Stale' : 'Live';
  return <div className="live-strip">
    <strong data-state={label}>{label}</strong>
    {latest && <span>Latest activity {clock.format(latest)}</span>}
    {checked && <span>Checked {clock.format(checked)}</span>}
    {error && <span role="alert">{error}</span>}
    {children}
    {onResume && (ended || paused
      ? <button type="button" onClick={onResume}>{ended || once ? 'Check latest' : 'Follow latest'}</button>
      : <button type="button" onClick={onPause}>Pause</button>)}
  </div>;
}
