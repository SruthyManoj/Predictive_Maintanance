import { act, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { BackendStatusProvider, useBackendStatus } from "@/context/BackendStatusContext";
import { ServerWakeOverlay } from "@/components/ServerWakeOverlay";
import { runPrediction } from "@/lib/api";
import type { SensorReadings } from "@/types/api";

const SAMPLE_READINGS: SensorReadings = {
  type: "M",
  air_temp_k: 300,
  process_temp_k: 310,
  rotational_speed_rpm: 1500,
  torque_nm: 40,
  tool_wear_min: 100,
};

function html504Response() {
  return new Response("<html><body>504 Gateway Timeout</body></html>", {
    status: 504,
    headers: { "Content-Type": "text/html" },
  });
}

function okHealthResponse() {
  return new Response(
    JSON.stringify({ status: "ok", models_loaded: true, api_key_found: true, api_keys_found: 1 }),
    {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }
  );
}

function okPredictResponse() {
  return new Response(
    JSON.stringify({
      inputs: SAMPLE_READINGS,
      warnings: [],
      prediction: {
        failure_probability: 0.02,
        threshold: 0.54,
        status: "OK",
        failure_predicted: false,
        failure_type: null,
        confidence: null,
        low_confidence: false,
        is_stub: false,
      },
      shap: { stage1: { target: "Failure", top_features: [] }, stage2: null, is_stub: false },
      genai: {
        summary: "OK",
        likely_cause: "Normal",
        troubleshooting_steps: ["a", "b", "c"],
        preventive_actions: ["d", "e"],
        verification_note: "Verify",
        source: "template",
        notice: null,
      },
      cached: false,
    }),
    { status: 200, headers: { "Content-Type": "application/json" } }
  );
}

function TestHarness({
  onTriggerPredict,
}: {
  onTriggerPredict?: () => void;
}) {
  const { status } = useBackendStatus();

  return (
    <div>
      <ServerWakeOverlay />
      <span data-testid="backend-status">{status}</span>
      {status === "ready" && (
        <button type="button" onClick={onTriggerPredict}>
          Run Predict
        </button>
      )}
    </div>
  );
}

describe("BackendStatusProvider and ServerWakeOverlay", () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("shows overlay when /api/health returns 504 HTML twice then ok, and runs only one polling loop", async () => {
    let healthCalls = 0;
    let predictCalls = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/health") {
        healthCalls += 1;
        if (healthCalls <= 2) {
          return html504Response();
        }
        return okHealthResponse();
      }
      if (url === "/api/predict") {
        predictCalls += 1;
        return okPredictResponse();
      }
      throw new Error(`Unexpected URL: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    function AutoPredictChild() {
      const { status } = useBackendStatus();
      if (status === "ready" && predictCalls === 0) {
        void runPrediction(SAMPLE_READINGS, { useAi: false });
      }
      return <TestHarness />;
    }

    render(
      <BackendStatusProvider>
        <AutoPredictChild />
      </BackendStatusProvider>
    );

    // Initially waking, overlay visible, no prediction sent yet
    expect(screen.getByText("Waking up the server…")).toBeInTheDocument();
    expect(screen.getByTestId("backend-status")).toHaveTextContent("waking");
    expect(predictCalls).toBe(0);

    // Flush 1st health attempt (504), then advance 2000ms for 2nd attempt (504)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(healthCalls).toBe(1);
    expect(predictCalls).toBe(0);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    expect(healthCalls).toBe(2);
    expect(predictCalls).toBe(0);
    expect(screen.getByText("Waking up the server…")).toBeInTheDocument();

    // Advance 3000ms for 3rd attempt (ok), then 350ms for fade-out animation
    await act(async () => {
      await vi.advanceTimersByTimeAsync(3000);
    });
    expect(healthCalls).toBe(3);
    expect(screen.getByTestId("backend-status")).toHaveTextContent("ready");
    expect(predictCalls).toBe(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    expect(screen.queryByText("Waking up the server…")).not.toBeInTheDocument();
  });

  it("shows failed state with Retry button after 3 minutes and retries on click", async () => {
    let shouldSucceed = false;
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input) === "/api/health") {
        return shouldSucceed ? okHealthResponse() : html504Response();
      }
      throw new Error("Unexpected URL");
    });
    vi.stubGlobal("fetch", fetchMock);

    render(
      <BackendStatusProvider>
        <TestHarness />
      </BackendStatusProvider>
    );

    // Advance past 3 minutes (180s)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(185_000);
    });

    expect(screen.getByTestId("backend-status")).toHaveTextContent("failed");
    const retryBtn = screen.getByRole("button", { name: /retry/i });
    expect(retryBtn).toBeInTheDocument();

    shouldSucceed = true;
    await act(async () => {
      fireEvent.click(retryBtn);
      await vi.advanceTimersByTimeAsync(0);
    });

    expect(screen.getByTestId("backend-status")).toHaveTextContent("ready");
  });

  it("returns to waking on mid-session 504 and retries the failed request once", async () => {
    let healthCalls = 0;
    let predictCalls = 0;

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url === "/api/health") {
        healthCalls += 1;
        // Initial health passes; on mid-session wake, fail once then pass
        if (healthCalls === 2) {
          return html504Response();
        }
        return okHealthResponse();
      }
      if (url === "/api/predict") {
        predictCalls += 1;
        if (predictCalls === 1) {
          return html504Response();
        }
        return okPredictResponse();
      }
      throw new Error(`Unexpected URL: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    let predictPromise: Promise<unknown> | null = null;
    render(
      <BackendStatusProvider>
        <TestHarness
          onTriggerPredict={() => {
            predictPromise = runPrediction(SAMPLE_READINGS, { useAi: false });
          }}
        />
      </BackendStatusProvider>
    );

    // Wait for initial ready
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByTestId("backend-status")).toHaveTextContent("ready");

    // Trigger predict -> hits 504 -> switches back to waking -> health fails once -> waits 2s -> health ok -> retries predict once
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: /run predict/i }));
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByTestId("backend-status")).toHaveTextContent("waking");
    expect(predictCalls).toBe(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(2000);
    });
    expect(screen.getByTestId("backend-status")).toHaveTextContent("ready");
    expect(predictCalls).toBe(2);
    await expect(predictPromise).resolves.toBeDefined();
  });
});
