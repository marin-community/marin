import React from 'react';
import { PanelProps } from '@grafana/data';
import { CommitStrip } from './CommitStrip';
import { AllocationStrips } from './AllocationStrips';
import { ClusterCapacity } from './ClusterCapacity';
import { NightlyMatrix } from './NightlyMatrix';
import { SmUtilizationRaster } from './SmUtilizationRaster';
import { StatusPage } from './StatusPage';
import { WandbChart } from './WandbChart';
import { InfraPanelOptions } from '../types';

export function InfraPanel({ options, data, width, height }: PanelProps<InfraPanelOptions>) {
  if (options.view === 'status') {
    return <StatusPage frames={data.series} width={width} height={height} />;
  }
  if (options.view === 'cluster') {
    return <ClusterCapacity frames={data.series} width={width} height={height} />;
  }
  if (options.view === 'commits') {
    return <CommitStrip frames={data.series} width={width} height={height} />;
  }
  if (options.view === 'wandb') {
    return <WandbChart frames={data.series} width={width} height={height} />;
  }
  if (options.view === 'allocation') {
    return <AllocationStrips frames={data.series} width={width} height={height} />;
  }
  if (options.view === 'sm') {
    return <SmUtilizationRaster frames={data.series} width={width} height={height} />;
  }
  return <NightlyMatrix frames={data.series} width={width} height={height} />;
}
