import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { registerColdStartHandler } from "@/lib/api";

export type BackendStatus = "waking" | "ready" | "failed";

interface BackendStatusContextValue {
  status: BackendStatus;
  elapsedSeconds: number;
  errorMessage: string | null;
  retry: () => void;
}

const HEALTH_ATTEMPT_TIMEOUT_MS = 10_000;
const MAX_WAKE_DURATION_MS = 180_000;
const BACKOFF_MS = [2_000, 3_000, 5_000] as const;
const KEEPALIVE_INTERVAL_MS = 5 * 60 * 1000;

const BackendStatusContext = createContext<BackendStatusContextValue | null>(null);

async function probeHealthOnce(outerSignal: AbortSignal): Promise<boolean> {
  const attemptController = new AbortController();
  const timeoutId = window.setTimeout(() => attemptController.abort(), HEALTH_ATTEMPT_TIMEOUT_MS);

  const onOuterAbort = () => attemptController.abort();
  if (outerSignal.aborted) {
    window.clearTimeout(timeoutId);
    return false;
  }
  outerSignal.addEventListener("abort", onOuterAbort, { once: true });

  try {
    const res = await fetch("/api/health", {
      method: "GET",
      signal: attemptController.signal,
    });
    if (!res.ok) return false;
    const ct = res.headers.get("content-type") ?? "";
    if (ct.toLowerCase().includes("text/html")) return false;
    const data = await res.json();
    return Boolean(data && data.status === "ok" && data.models_loaded === true);
  } catch {
    return false;
  } finally {
    window.clearTimeout(timeoutId);
    outerSignal.removeEventListener("abort", onOuterAbort);
  }
}

function sleepWithAbort(ms: number, signal: AbortSignal): Promise<boolean> {
  return new Promise((resolve) => {
    if (signal.aborted) {
      resolve(false);
      return;
    }
    const timer = window.setTimeout(() => {
      signal.removeEventListener("abort", onAbort);
      resolve(true);
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      resolve(false);
    };
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

export function BackendStatusProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<BackendStatus>("waking");
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const loopRunningRef = useRef(false);
  const loopAbortRef = useRef<AbortController | null>(null);
  const waitersRef = useRef<Array<(ready: boolean) => void>>([]);
  const mountedRef = useRef(true);

  const resolveWaiters = useCallback((ready: boolean) => {
    const waiters = waitersRef.current.splice(0);
    for (const resolve of waiters) {
      resolve(ready);
    }
  }, []);

  const startWakeLoop = useCallback((): Promise<boolean> => {
    if (loopRunningRef.current) {
      return new Promise((resolve) => {
        waitersRef.current.push(resolve);
      });
    }

    loopRunningRef.current = true;
    const controller = new AbortController();
    loopAbortRef.current = controller;

    if (mountedRef.current) {
      setStatus("waking");
      setElapsedSeconds(0);
      setErrorMessage(null);
    }

    const wakePromise = new Promise<boolean>((resolve) => {
      waitersRef.current.push(resolve);
    });

    void (async () => {
      const startedAt = Date.now();
      let attempt = 0;

      while (!controller.signal.aborted && mountedRef.current) {
        const ok = await probeHealthOnce(controller.signal);
        if (controller.signal.aborted || !mountedRef.current) {
          break;
        }
        if (ok) {
          loopRunningRef.current = false;
          setStatus("ready");
          setErrorMessage(null);
          resolveWaiters(true);
          return;
        }

        const elapsedMs = Date.now() - startedAt;
        if (elapsedMs >= MAX_WAKE_DURATION_MS) {
          loopRunningRef.current = false;
          setStatus("failed");
          setErrorMessage(
            "The server did not become ready within 3 minutes. It may still be starting or temporarily unavailable."
          );
          resolveWaiters(false);
          return;
        }

        const delayMs = BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)];
        attempt += 1;
        const slept = await sleepWithAbort(delayMs, controller.signal);
        if (!slept) break;
      }

      loopRunningRef.current = false;
      resolveWaiters(false);
    })();

    return wakePromise;
  }, [resolveWaiters]);

  const retry = useCallback(() => {
    if (loopRunningRef.current) return;
    void startWakeLoop();
  }, [startWakeLoop]);

  // Start initial health polling on mount; ensure cleanup on unmount
  useEffect(() => {
    mountedRef.current = true;
    registerColdStartHandler(() => startWakeLoop());
    void startWakeLoop();

    return () => {
      mountedRef.current = false;
      registerColdStartHandler(null);
      if (loopAbortRef.current) {
        loopAbortRef.current.abort();
        loopAbortRef.current = null;
      }
      loopRunningRef.current = false;
      resolveWaiters(false);
    };
  }, [resolveWaiters, startWakeLoop]);

  // Elapsed-seconds counter while waking
  useEffect(() => {
    if (status !== "waking") return;
    const timer = window.setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);
    return () => window.clearInterval(timer);
  }, [status]);

  // Light keep-alive ping every 5 minutes while tab is visible and ready
  useEffect(() => {
    if (status !== "ready") return;

    let intervalId: number | null = null;

    const ping = () => {
      if (document.visibilityState !== "visible") return;
      void fetch("/api/health", { method: "GET" }).catch(() => {
        // Keep-alive is best-effort; active requests handle cold-start recovery
      });
    };

    const startTimer = () => {
      if (intervalId !== null) return;
      intervalId = window.setInterval(ping, KEEPALIVE_INTERVAL_MS);
    };

    const stopTimer = () => {
      if (intervalId !== null) {
        window.clearInterval(intervalId);
        intervalId = null;
      }
    };

    const onVisibilityChange = () => {
      if (document.visibilityState === "visible") {
        startTimer();
      } else {
        stopTimer();
      }
    };

    if (document.visibilityState === "visible") {
      startTimer();
    }
    document.addEventListener("visibilitychange", onVisibilityChange);

    return () => {
      stopTimer();
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
  }, [status]);

  return (
    <BackendStatusContext.Provider value={{ status, elapsedSeconds, errorMessage, retry }}>
      {children}
    </BackendStatusContext.Provider>
  );
}

export function useBackendStatus(): BackendStatusContextValue {
  const ctx = useContext(BackendStatusContext);
  if (!ctx) {
    throw new Error("useBackendStatus must be used within a BackendStatusProvider");
  }
  return ctx;
}
