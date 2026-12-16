import type {
  AppMetadata,
  BatchResponse,
  PredictResponse,
  SensorReadings,
  SimulationProfile,
} from "@/types/api";

type ColdStartHandler = () => Promise<boolean>;

let coldStartHandler: ColdStartHandler | null = null;

export function registerColdStartHandler(handler: ColdStartHandler | null): void {
  coldStartHandler = handler;
}

function isColdStartStatus(status: number): boolean {
  return status === 502 || status === 503 || status === 504;
}

function isHtmlContentType(res: Response): boolean {
  const ct = res.headers.get("content-type") ?? "";
  return ct.toLowerCase().includes("text/html");
}

async function isRealModelUnavailable503(res: Response): Promise<boolean> {
  if (res.status !== 503) return false;
  const ct = res.headers.get("content-type") ?? "";
  if (!ct.toLowerCase().includes("application/json")) return false;
  try {
    const cloned = res.clone();
    const data = await cloned.json();
    return typeof data?.detail === "string" && data.detail.startsWith("Models unavailable:");
  } catch {
    return false;
  }
}

export async function apiFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  if (init?.signal?.aborted) {
    throw new DOMException("The operation was aborted.", "AbortError");
  }

  let shouldRecover = false;
  let lastError: unknown = null;

  try {
    const res = await fetch(input, init);
    if (isHtmlContentType(res) || (isColdStartStatus(res.status) && !(await isRealModelUnavailable503(res)))) {
      shouldRecover = true;
    } else {
      return res;
    }
  } catch (err) {
    if (init?.signal?.aborted) {
      throw err;
    }
    lastError = err;
    shouldRecover = true;
  }

  if (shouldRecover && coldStartHandler) {
    const recovered = await coldStartHandler();
    if (!recovered) {
      throw new Error("Backend server is unavailable. Please try again.");
    }
    if (init?.signal?.aborted) {
      throw new DOMException("The operation was aborted.", "AbortError");
    }
    return fetch(input, init);
  }

  if (lastError instanceof Error) {
    throw lastError;
  }
  throw new Error("Failed to reach backend API.");
}

async function parseError(res: Response): Promise<string> {
  try {
    const data = await res.json();
    if (typeof data?.detail === "string") return data.detail;
    return JSON.stringify(data);
  } catch {
    return `HTTP ${res.status} ${res.statusText}`;
  }
}

export async function fetchMetadata(): Promise<AppMetadata> {
  const res = await apiFetch("/api/metadata");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchSimulationProfile(): Promise<SimulationProfile> {
  const res = await apiFetch("/api/simulation-profile");
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function runPrediction(
  readings: SensorReadings,
  options: { useAi: boolean; forceRegenerate?: boolean; signal?: AbortSignal }
): Promise<PredictResponse> {
  const res = await apiFetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: options.signal,
    body: JSON.stringify({
      ...readings,
      use_ai: options.useAi,
      force_regenerate: Boolean(options.forceRegenerate),
    }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function runBatchPrediction(
  file: File,
  useAi: boolean
): Promise<BatchResponse> {
  const form = new FormData();
  form.append("file", file);
  form.append("use_ai", String(useAi));

  const res = await apiFetch("/api/batch", {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
