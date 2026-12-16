import React from 'react';
import { Card, CardHeader, CardTitle, CardContent } from '../ui/card';
import { Badge } from '../ui/badge';

export interface PlasmaMHDTelemetryProps {
  plasmaBeta?: number;
  alfvenMach?: number;
  alfvenSpeedKms?: number;
  bzGsmNt?: number;
  newellCoupling?: number;
  isMagneticCloud?: boolean;
}

export const PlasmaMHDTelemetryCard: React.FC<PlasmaMHDTelemetryProps> = ({
  plasmaBeta = 0.09,
  alfvenMach = 8.4,
  alfvenSpeedKms = 92.5,
  bzGsmNt = -16.4,
  newellCoupling = 18420.0,
  isMagneticCloud = true,
}) => {
  const isSouthwardShock = bzGsmNt < -5.0;

  return (
    <Card className="bg-slate-950/90 border-slate-800 text-slate-100">
      <CardHeader className="pb-2">
        <div className="flex items-center justify-between">
          <CardTitle className="text-sm font-mono tracking-wider text-amber-400 uppercase">
            L1 In-Situ MHD Plasma &amp; IMF GSM Coupling
          </CardTitle>
          <Badge
            className={`font-mono text-[10px] ${
              isMagneticCloud
                ? 'bg-rose-950/70 text-rose-300 border border-rose-700'
                : 'bg-emerald-950/70 text-emerald-300 border border-emerald-700'
            }`}
          >
            {isMagneticCloud ? 'ICME FLUX ROPE DETECTED' : 'AMBIENT SOLAR WIND'}
          </Badge>
        </div>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono">
          <div className="rounded border border-slate-800 bg-slate-900/50 p-2.5">
            <div className="text-slate-400 text-[10px]">Plasma Beta (β_p)</div>
            <div className="text-base font-bold text-cyan-300 mt-0.5">{plasmaBeta.toFixed(3)}</div>
          </div>
          <div className="rounded border border-slate-800 bg-slate-900/50 p-2.5">
            <div className="text-slate-400 text-[10px]">Alfvén Mach (M_A)</div>
            <div className="text-base font-bold text-amber-300 mt-0.5">{alfvenMach.toFixed(2)}</div>
          </div>
          <div className="rounded border border-slate-800 bg-slate-900/50 p-2.5">
            <div className="text-slate-400 text-[10px]">IMF GSM Bz</div>
            <div className={`text-base font-bold mt-0.5 ${isSouthwardShock ? 'text-rose-400' : 'text-emerald-400'}`}>
              {bzGsmNt.toFixed(1)} nT
            </div>
          </div>
          <div className="rounded border border-slate-800 bg-slate-900/50 p-2.5">
            <div className="text-slate-400 text-[10px]">v_A Speed / Newell</div>
            <div className="text-base font-bold text-slate-200 mt-0.5">
              {alfvenSpeedKms.toFixed(0)} km/s
            </div>
            <div className="text-[9px] text-slate-500">dPhi/dt: {newellCoupling.toLocaleString()}</div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
};
