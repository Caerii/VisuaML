import { useEffect, useState } from 'react';

export function useTimeline(length: number, delay: number) {
  const [index, setIndex] = useState(0);
  const [running, setRunning] = useState(false);
  const last = Math.max(0, length - 1);
  const playing = running && index < last;

  useEffect(() => {
    if (!playing) return;
    const timer = window.setTimeout(() => setIndex(index + 1), delay);
    return () => window.clearTimeout(timer);
  }, [playing, index, delay]);

  function seek(next: number) {
    setRunning(false);
    setIndex(Math.max(0, Math.min(last, next)));
  }

  function toggle() {
    if (playing) {
      setRunning(false);
    } else {
      if (index === last) setIndex(0);
      setRunning(true);
    }
  }

  return { index, playing, seek, toggle, reset: () => seek(0) };
}
