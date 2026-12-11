import { describe, it, expect } from 'vitest';
import { DEFAULT_XAI_ATTRIBUTIONS } from './ModelExplainabilityPanel';

describe('ModelExplainabilityPanel Suite', () => {
  it('verifies all six physics modality drivers exist with valid [0, 1] scores', () => {
    expect(DEFAULT_XAI_ATTRIBUTIONS).toHaveLength(6);
    for (const item of DEFAULT_XAI_ATTRIBUTIONS) {
      expect(item.contributionScore).toBeGreaterThanOrEqual(0.0);
      expect(item.contributionScore).toBeLessThanOrEqual(1.0);
      expect(item.payloadSource.length).toBeGreaterThan(2);
    }
  });

  it('orders SXR thermal and HEL1OS Neupert signals among primary flare drivers', () => {
    const sorted = [...DEFAULT_XAI_ATTRIBUTIONS].sort(
      (a, b) => b.contributionScore - a.contributionScore
    );
    expect(sorted[0].driverKey).toBe('sxr_thermal_flux');
    expect(sorted[1].driverKey).toBe('hxr_neupert_burst');
  });
});
