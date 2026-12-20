// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom/vitest';
import { afterEach, describe, expect, it } from 'vitest';
import type { LongTermMacroScorecard } from '../../types';
import { CopperRadarCard } from './CopperRadarCard';

afterEach(cleanup);

const FULL_SCORECARD: LongTermMacroScorecard = {
  composite_score: 0.42,
  composite_stance: 'BULLISH',
  pillars: {
    trend_structure: {
      key: 'trend_structure',
      label: 'Trend Structure',
      score: 0.48,
      score_pct: 74,
      stance: 'BULLISH',
      summary: 'Spot trades firmly above 40W average.',
      metrics: [],
    },
    usd_macro: {
      key: 'usd_macro',
      label: 'USD & Macro',
      score: 0.16,
      score_pct: 58,
      stance: 'NEUTRAL',
      summary: 'Dollar range-bound near 12W mean.',
      metrics: [],
    },
    china_industrial_demand: {
      key: 'china_industrial_demand',
      label: 'China & Industrial Demand',
      score: 0.36,
      score_pct: 68,
      stance: 'BULLISH',
      summary: 'Grid capex and industrial equities supportive.',
      metrics: [],
    },
    cross_asset_confirmation: {
      key: 'cross_asset_confirmation',
      label: 'Cross-Asset Confirmation',
      score: 0.62,
      score_pct: 81,
      stance: 'BULLISH',
      summary: 'Miners leading front futures higher.',
      metrics: [],
    },
    physical_positioning: {
      key: 'physical_positioning',
      label: 'Physical & Positioning',
      score: -0.22,
      score_pct: 39,
      stance: 'BEARISH',
      summary: 'LME stocks rebuilding modestly.',
      metrics: [],
    },
  },
};

describe('CopperRadarCard', () => {
  it('plots all 5 canonical pillars in metallic copper SVG radar and toggles cleanly to Data table', () => {
    render(
      <CopperRadarCard
        scorecard={FULL_SCORECARD}
        opportunities={['Warehouse withdrawals tightened prompt spreads.']}
        risks={['Dollar bounce could cap near-term follow-through.']}
        biasWarning="Positioning is slightly crowded ahead of PMI data."
      />,
    );

    expect(screen.getByTestId('copper-radar-composite')).toHaveTextContent('BULLISH · +0.42');
    expect(screen.getByTestId('copper-radar-polygon')).toBeInTheDocument();
    expect(screen.getByTestId('radar-vertex-trend_structure')).toBeInTheDocument();
    expect(screen.getByTestId('radar-vertex-physical_positioning')).toBeInTheDocument();
    expect(screen.getByText('Warehouse withdrawals tightened prompt spreads.')).toBeVisible();
    expect(screen.getByText('Dollar bounce could cap near-term follow-through.')).toBeVisible();
    expect(screen.getByRole('note')).toHaveTextContent('Positioning is slightly crowded');

    // Toggle to Data table
    fireEvent.click(screen.getByRole('button', { name: 'Data' }));
    const table = screen.getByRole('table');
    expect(within(table).getByRole('rowheader', { name: 'Trend Structure' })).toBeVisible();
    expect(within(table).getByText('74/100')).toBeVisible();
    expect(within(table).getByText('39/100')).toBeVisible();
  });

  it('never fabricates missing pillar scores and omits polygon when fewer than 3 pillars are present', () => {
    const partialScorecard: LongTermMacroScorecard = {
      composite_score: 0.25,
      composite_stance: 'NEUTRAL',
      pillars: {
        trend_structure: FULL_SCORECARD.pillars.trend_structure,
        usd_macro: FULL_SCORECARD.pillars.usd_macro,
      },
    };

    render(<CopperRadarCard scorecard={partialScorecard} />);

    // Only 2 valid pillars -> polygon must NOT be fabricated
    expect(screen.queryByTestId('copper-radar-polygon')).not.toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent(/Fewer than three macro pillars/i);
    expect(screen.getByTestId('radar-vertex-trend_structure')).toBeInTheDocument();
    expect(screen.queryByTestId('radar-vertex-physical_positioning')).not.toBeInTheDocument();
    expect(screen.getByTestId('macro-pillar-physical_positioning')).toHaveTextContent('—');
  });

  it('handles missing 5th pillar gracefully while plotting the remaining 4 vertices', () => {
    const fourPillar: LongTermMacroScorecard = {
      composite_score: 0.34,
      composite_stance: 'BULLISH',
      pillars: {
        trend_structure: FULL_SCORECARD.pillars.trend_structure,
        usd_macro: FULL_SCORECARD.pillars.usd_macro,
        china_industrial_demand: FULL_SCORECARD.pillars.china_industrial_demand,
        cross_asset_confirmation: FULL_SCORECARD.pillars.cross_asset_confirmation,
      },
    };

    render(<CopperRadarCard scorecard={fourPillar} />);

    expect(screen.getByTestId('copper-radar-polygon')).toBeInTheDocument();
    expect(screen.queryByTestId('radar-vertex-physical_positioning')).not.toBeInTheDocument();
    expect(screen.getByTestId('macro-pillar-physical_positioning')).toHaveTextContent('—');
    expect(screen.getByTestId('macro-pillar-cross_asset_confirmation')).toHaveTextContent('81/100');
  });
});
