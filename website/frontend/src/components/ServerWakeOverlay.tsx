import { useEffect, useState } from "react";
import { AlertTriangle, RotateCw, Settings } from "lucide-react";
import { Button } from "@/components/ui/button";
import { useBackendStatus } from "@/context/BackendStatusContext";

const HELPER_MESSAGES = [
  "The free server sleeps when idle. The first visit can take up to a minute.",
  "Loading predictive models and explainability engine…",
  "Preparing the diagnostic workspace…",
];

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return false;
    }
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });

  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
      return;
    }
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => setReduced(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  return reduced;
}

export function ServerWakeOverlay() {
  const { status, elapsedSeconds, errorMessage, retry } = useBackendStatus();
  const prefersReducedMotion = usePrefersReducedMotion();
  const [msgIndex, setMsgIndex] = useState(0);

  const visible = status === "waking" || status === "failed";
  const [rendered, setRendered] = useState(visible);

  useEffect(() => {
    if (visible) {
      setRendered(true);
      return;
    }
    const delay = prefersReducedMotion ? 0 : 300;
    const timer = window.setTimeout(() => setRendered(false), delay);
    return () => window.clearTimeout(timer);
  }, [visible, prefersReducedMotion]);

  useEffect(() => {
    if (status !== "waking") {
      setMsgIndex(0);
      return;
    }
    const timer = window.setInterval(() => {
      setMsgIndex((prev) => (prev + 1) % HELPER_MESSAGES.length);
    }, 6000);
    return () => window.clearInterval(timer);
  }, [status]);

  if (!rendered) return null;

  return (
    <div
      role="status"
      aria-live={status === "failed" ? "assertive" : "polite"}
      aria-busy={status === "waking"}
      className={`fixed inset-0 z-50 flex items-center justify-center bg-[#0b1220]/90 px-4 backdrop-blur-md transition-opacity duration-300 motion-reduce:transition-none ${
        visible ? "opacity-100" : "pointer-events-none opacity-0"
      }`}
    >
      <div className="w-full max-w-md rounded-2xl border border-white/15 bg-[#0f182a]/95 p-7 text-center text-slate-100 shadow-2xl">
        {status === "waking" ? (
          <div className="flex flex-col items-center space-y-5">
            <div className="relative flex h-16 w-16 items-center justify-center rounded-2xl bg-[#1a73e8]/20 ring-1 ring-[#5ad1ff]/40">
              <Settings
                className={`h-8 w-8 text-[#5ad1ff] ${
                  prefersReducedMotion ? "" : "animate-spin"
                }`}
                style={prefersReducedMotion ? undefined : { animationDuration: "4s" }}
              />
            </div>

            <div className="space-y-2">
              <h2 className="text-xl font-bold tracking-tight text-white">
                Waking up the server…
              </h2>
              <p className="text-xs font-medium uppercase tracking-wider text-[#5ad1ff] tabular-nums">
                Elapsed: {elapsedSeconds}s
              </p>
            </div>

            {/* Indeterminate progress bar */}
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className={`h-full w-1/2 rounded-full bg-gradient-to-r from-[#1a73e8] via-[#5ad1ff] to-[#1a73e8] ${
                  prefersReducedMotion ? "" : "animate-pulse"
                }`}
                style={
                  prefersReducedMotion
                    ? { width: "100%" }
                    : { animationDuration: "1.4s" }
                }
              />
            </div>

            <div className="space-y-2 text-sm text-slate-300">
              <p>{HELPER_MESSAGES[msgIndex]}</p>
              {elapsedSeconds >= 20 && (
                <p className="text-xs font-medium text-amber-200">
                  Still starting, thank you for waiting
                </p>
              )}
            </div>
          </div>
        ) : (
          <div className="flex flex-col items-center space-y-4">
            <div className="flex h-14 w-14 items-center justify-center rounded-2xl bg-rose-500/20 ring-1 ring-rose-400/40">
              <AlertTriangle className="h-7 w-7 text-rose-400" />
            </div>
            <div className="space-y-1.5">
              <h2 className="text-lg font-bold text-white">Server Unavailable</h2>
              <p className="text-sm text-slate-300">
                {errorMessage ??
                  "Could not reach the backend server. Please try again."}
              </p>
            </div>
            <Button
              type="button"
              onClick={retry}
              className="mt-2 rounded-xl bg-[#1a73e8] px-5 text-sm font-semibold text-white hover:bg-[#1562c8]"
            >
              <RotateCw className="h-4 w-4" />
              Retry
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}
