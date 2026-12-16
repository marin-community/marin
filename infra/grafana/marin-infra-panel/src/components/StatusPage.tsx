import React from 'react';
import { css } from '@emotion/css';
import { DataFrame } from '@grafana/data';
import { useTheme2 } from '@grafana/ui';
import { frameByRefId } from '../data';
import { WandbChart } from './WandbChart';

interface Props {
  frames: DataFrame[];
  width: number;
  height: number;
}

const REF = {
  trainLoss: 'T',
  paloma: 'L',
  mfu: 'M',
} as const;

function one(frames: DataFrame[], refId: string): DataFrame[] {
  const frame = frameByRefId(frames, refId);
  return frame ? [frame] : [];
}

function SectionTitle({ children, detail }: { children: React.ReactNode; detail?: string }) {
  const theme = useTheme2();
  return (
    <div className={css`display:flex;align-items:baseline;gap:10px;margin:0 0 10px;`}>
      <h2 className={css`font-size:19px;line-height:1.2;margin:0;font-weight:600;color:${theme.colors.text.primary};`}>{children}</h2>
      {detail && <span className={css`font-size:13px;color:${theme.colors.text.secondary};`}>{detail}</span>}
    </div>
  );
}

function Card({ children }: { children: React.ReactNode }) {
  const theme = useTheme2();
  return <div className={css`border:1px solid ${theme.colors.border.weak};border-radius:7px;background:${theme.colors.background.secondary};padding:14px;box-shadow:0 12px 30px rgba(0,0,0,.10);`}>{children}</div>;
}

export function StatusPage({ frames, width, height }: Props) {
  const theme = useTheme2();
  const contentWidth = Math.max(320, width - 32);
  return (
    <main className={css`width:${width}px;min-height:${height}px;padding:18px 16px 28px;box-sizing:border-box;color:${theme.colors.text.primary};background:${theme.colors.background.canvas};overflow:hidden;`} aria-label="Marin infrastructure status">
      <header className={css`display:flex;align-items:baseline;justify-content:space-between;gap:20px;margin-bottom:16px;`}>
        <div>
          <h1 className={css`font-size:27px;line-height:1.2;margin:0;font-weight:700;letter-spacing:-.02em;`}>Marin Infra Status</h1>
          <span className={css`font-size:13px;color:${theme.colors.text.secondary};`}>Grafana refresh controls update all sources</span>
        </div>
        <nav className={css`display:flex;flex-wrap:wrap;justify-content:flex-end;gap:5px 14px;font-size:13px;`}>
          <a href="/d/marin-home">Home</a><a href="/d/marin-accel">Accelerators</a><a href="/d/marin-jobs">Jobs</a>
          <a href="/d/marin-runs">Runs</a><a href="/d/marin-clusters">Clusters</a><a href="/d/marin-cluster-capacity">Capacity</a>
          <a href="https://github.com/marin-community/marin/actions" target="_blank" rel="noreferrer">GitHub Actions ↗</a>
        </nav>
      </header>

      <div className={css`display:flex;flex-direction:column;gap:20px;`}>
        <section aria-label="Hero run charts">
          <SectionTitle detail="public W&B report · cumulative training tokens">Hero run</SectionTitle>
          <div className={css`display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;@media(max-width:1000px){grid-template-columns:1fr;}`}>
            {[REF.trainLoss, REF.paloma, REF.mfu].map((refId) => (
              <Card key={refId}><WandbChart frames={one(frames, refId)} width={Math.max(280, (contentWidth - 90) / 3)} height={260} /></Card>
            ))}
          </div>
        </section>
      </div>
    </main>
  );
}
