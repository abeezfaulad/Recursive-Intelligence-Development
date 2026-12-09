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

export interface FlisV2Request {
  spec_version: "2.0";
  operation: "compute_flis";
  interventions: string[];
  coalition_losses: CoalitionLoss[];
}

export interface FlisV2ErrorEnvelope {
  spec_version: "2.0";
  operation: "compute_flis";
  error: { code: string; message: string };
}

export interface FlisV2ResultEnvelope {
  spec_version: "2.0";
  operation: "compute_flis";
  result: {
    interventions: string[];
    baseline_loss: number;
    improvements: Array<{ coalition: string[]; value: number }>;
    interactions: Array<{ coalition: string[]; value: number }>;
    shapley_values: Array<{ intervention: string; value: number }>;
  };
}

export declare class FlisV2Error extends Error {
  readonly code: string;
}

export declare function computeFlisV2(request: FlisV2Request): FlisV2ResultEnvelope;
export declare function computeFlisV2Json(request: FlisV2Request): string;
export declare function flisV2ErrorEnvelope(error: FlisV2Error): FlisV2ErrorEnvelope;
export declare function serializeFlisV2Error(error: FlisV2Error): string;
