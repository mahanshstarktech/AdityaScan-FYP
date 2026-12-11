import React from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '../ui/card';
import { Badge } from '../ui/badge';

export interface FeatureAttributionEntry {
  driverKey: string;
  label: string;
  payloadSource: string;
  contributionScore: number; // 0 to 1 normalized occlusion attribution
}

interface ModelExplainabilityPanelProps {
  attributions?: FeatureAttributionEntry[];
  engineBackend?: 'onnxruntime' | 'onnx_hybrid_ensemble' | 'pytorch';
  epistemicStd?: number;
}

export const DEFAULT_XAI_ATTRIBUTIONS: FeatureAttributionEntry[] = [
  {
    driverKey: 'sxr_thermal_flux',
    label: 'SXR Thermal Rise & Slope',
    payloadSource: 'SoLEXS / GOES XRS',
    contributionScore: 0.78,
  },
  {
    driverKey: 'hxr_neupert_burst',
    label: 'HXR Non-Thermal Neupert Proxy',
    payloadSource: 'HEL1OS CdTe/CZT',
    contributionScore: 0.64,
  },
  {
    driverKey: 'sharp_magnetic_shear',
    label: 'Active Region Magnetic Shear',
    payloadSource: 'SDO/HMI SHARP',
    contributionScore: 0.52,
  },
  {
    driverKey: 'qpp_wavelet_power',
    label: 'Morlet CWT QPP Resonance',
    payloadSource: '10-300s Bandpass',
    contributionScore: 0.41,
  },
  {
    driverKey: 'coronal_arcade_gnn',
    label: 'Coronal Loop Arcade Coupling',
    payloadSource: 'Spatial GNN Graph',
    contributionScore: 0.36,
  },
  {
    driverKey: 'mhd_solar_wind_bz',
    label: 'IMF Southward Bz & Plasma Beta',
    payloadSource: 'MAG L2 + ASPEX-SWIS',
    contributionScore: 0.28,
  },
];

export const ModelExplainabilityPanel: React.FC<ModelExplainabilityPanelProps> = ({
  attributions = DEFAULT_XAI_ATTRIBUTIONS,
  engineBackend = 'onnx_hybrid_ensemble',
  epistemicStd = 0.032,
}) => {
  const sorted = [...attributions].sort((a, b) => b.contributionScore - a.contributionScore);

  return (
    <Card className="bg-slate-950/85 border-slate-800 text-slate-100">
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between gap-2">
          <div>
            <CardTitle className="text-sm font-mono tracking-wider text-cyan-400 uppercase">
              Explainable AI (XAI) Physical Driver Attribution
            </CardTitle>
            <p className="text-[11px] font-mono text-slate-400 mt-0.5">
              Real-time occlusion sensitivity across Aditya-L1 &amp; SDO modalities
            </p>
          </div>
          <div className="flex items-center gap-2">
            <Badge className="bg-cyan-950/70 text-cyan-300 border border-cyan-700 font-mono text-[10px]">
              {engineBackend}
            </Badge>
            <Badge className="bg-slate-900 text-slate-300 border border-slate-700 font-mono text-[10px]">
              sigma_epi: {(epistemicStd * 100).toFixed(1)}%
            </Badge>
          </div>
        </div>
      </CardHeader>
      <CardContent className="space-y-2.5">
        {sorted.map((item) => {
          const pct = Math.min(100, Math.max(0, item.contributionScore * 100));
          return (
            <div key={item.driverKey} className="space-y-1">
              <div className="flex items-center justify-between text-xs font-mono">
                <span className="text-slate-200 font-medium">
                  {item.label}{' '}
                  <span className="text-[10px] text-slate-500">[{item.payloadSource}]</span>
                </span>
                <span className="text-cyan-400 font-semibold">{pct.toFixed(0)}%</span>
              </div>
              <div className="w-full h-1.5 bg-slate-900 rounded-full overflow-hidden">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-cyan-500 to-amber-400 transition-all duration-300"
                  style={{ width: `${pct}%` }}
                />
              </div>
            </div>
          );
        })}
      </CardContent>
    </Card>
  );
};
