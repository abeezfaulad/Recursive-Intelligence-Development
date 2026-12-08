export interface CoalitionLoss {
  coalition: string[];
  loss: number;
}

export interface CoalitionValue {
  coalition: string[];
  value: number;
}

export interface ShapleyValue {
  intervention: string;
  value: number;
}

export interface FlisResult {
  interventions: string[];
  baselineLoss: number;
  improvements: CoalitionValue[];
  interactions: CoalitionValue[];
  shapleyValues: ShapleyValue[];
}

export declare function computeFlis(
  interventions: string[],
  coalitionLosses: CoalitionLoss[],
): FlisResult;

export declare const flisLimits: Readonly<{ maxInterventions: number }>;
