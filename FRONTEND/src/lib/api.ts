export type ExperimentId = "exp1" | "exp2" | "exp3";

export interface ScanApkParams {
  file: File;
  experiment: ExperimentId;
  threshold?: number;
}

export interface ScanResponse {
  experiment: ExperimentId;
  threshold: number;
  image_size: number;
  best_match: {
    family: string;
    matched_sample: string;
    score: number;
  };
  decision: {
    is_malware: boolean;
    family: string;
  };
  user_image?: {
    experiment: ExperimentId;
    size: number;
    saved_image_path: string;
  };
}

export interface ExperimentEvaluation {
  experiment: string;
  threshold: number;
  seen_families: string[];
  unseen_families: string[];
  overall_accuracy: number;
  seen_accuracy: number;
  unseen_accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  counts: {
    correct: number;
    total: number;
    seen_correct: number;
    seen_total: number;
    unseen_correct: number;
    unseen_total: number;
  };
  per_family: Record<
    string,
    {
      correct: number;
      total: number;
      accuracy: number;
      precision: number;
      recall: number;
      f1: number;
    }
  >;
  confusion: Record<string, Record<string, number>>;
}

export interface TrainingHistory {
  experiment: string;
  epochs: { epoch: number; loss: number }[];
  train_families: string[];
  batch_size: number;
  lr: number;
  best_loss: number;
}

export interface PerformanceResponse {
  exp1?: { evaluation: ExperimentEvaluation | null; history: TrainingHistory | null };
  exp2?: { evaluation: ExperimentEvaluation | null; history: TrainingHistory | null };
  exp3?: { evaluation: ExperimentEvaluation | null; history: TrainingHistory | null };
}

const BACKEND_URL = process.env.NEXT_PUBLIC_BACKEND_URL;

function getBackendUrl(): string {
  if (!BACKEND_URL) {
    throw new Error("NEXT_PUBLIC_BACKEND_URL is not configured in .env.local");
  }
  return BACKEND_URL;
}

async function parseResponse<T>(response: Response, fallback: string): Promise<T> {
  if (!response.ok) {
    let errorMessage = fallback;
    try {
      const data = await response.json();
      errorMessage = data?.detail || data?.message || fallback;
    } catch {
      errorMessage = await response.text();
    }
    throw new Error(errorMessage);
  }
  return (await response.json()) as T;
}

export async function scanApk(params: ScanApkParams): Promise<ScanResponse> {
  const formData = new FormData();
  formData.append("apk", params.file);
  formData.append("experiment", params.experiment);
  if (params.threshold !== undefined) {
    formData.append("threshold", String(params.threshold));
  }

  const response = await fetch(`${getBackendUrl()}/scan`, {
    method: "POST",
    body: formData,
  });

  return parseResponse<ScanResponse>(response, "Scan failed");
}

export async function convertDataset() {
  const response = await fetch(`${getBackendUrl()}/convert/dataset`, { method: "POST" });
  return parseResponse<any>(response, "Dataset conversion failed");
}

export async function convertSupport() {
  const response = await fetch(`${getBackendUrl()}/convert/support`, { method: "POST" });
  return parseResponse<any>(response, "Support conversion failed");
}

export async function trainExperiment(params: {
  experiment: ExperimentId;
  epochs: number;
  batch: number;
  lr: number;
  trainFamilies: string[];
}) {
  const formData = new FormData();
  formData.append("experiment", params.experiment);
  formData.append("epochs", String(params.epochs));
  formData.append("batch", String(params.batch));
  formData.append("lr", String(params.lr));
  formData.append("train_families", params.trainFamilies.join(","));

  const response = await fetch(`${getBackendUrl()}/train`, {
    method: "POST",
    body: formData,
  });

  return parseResponse<any>(response, "Training failed");
}

export async function generateSupportEmbeddings(experiment: ExperimentId) {
  const formData = new FormData();
  formData.append("experiment", experiment);

  const response = await fetch(`${getBackendUrl()}/support/generate`, {
    method: "POST",
    body: formData,
  });

  return parseResponse<any>(response, "Support embedding generation failed");
}

export async function evaluateExperiment(params: {
  experiment: ExperimentId;
  threshold?: number;
  trainFamilies: string[];
}) {
  const formData = new FormData();
  formData.append("experiment", params.experiment);
  formData.append("train_families", params.trainFamilies.join(","));
  if (params.threshold !== undefined) {
    formData.append("threshold", String(params.threshold));
  }

  const response = await fetch(`${getBackendUrl()}/evaluate`, {
    method: "POST",
    body: formData,
  });

  return parseResponse<ExperimentEvaluation>(response, "Evaluation failed");
}

export async function getPerformance(): Promise<PerformanceResponse> {
  const response = await fetch(`${getBackendUrl()}/performance`);
  return parseResponse<PerformanceResponse>(response, "Failed to fetch performance");
}
