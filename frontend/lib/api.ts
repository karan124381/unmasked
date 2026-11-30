export interface FrameFlag { timestamp: number; score: number; }
export interface AnalysisJob { id: string; filename: string; status: "queued" | "processing" | "complete" | "failed"; }
export type Verdict = "likely-authentic" | "inconclusive" | "likely-manipulated";
export interface EvidenceSignal { id: string; label: string; strength: "low" | "medium" | "high" | "unknown"; timestampRange: [number, number] | null; explanation: string; }
export interface Report {
  job: AnalysisJob;
  verdict: Verdict;
  range: [number, number] | null;
  videoScore: number | null;
  audioScore: number | null;
  frameCount: number;
  explanation: string;
  evidence: EvidenceSignal[];
  flags: FrameFlag[];
  raw: unknown;
}

type Prediction = { label?: string; score?: number };
type FrameResult = {
  timestamp?: number;
  fake_probability?: number | null;
  predictions?: Prediction[];
};
type AnalysisPayload = {
  request_id?: string;
  video_score?: number | null;
  audio_score?: number | null;
  fake_probability?: number | null;
  verdict?: string;
  note?: string;
  errors?: string[];
  video?: { frames?: FrameResult[]; frames_analyzed?: number };
};

const API = process.env.NEXT_PUBLIC_API_BASE ?? "";

function percentage(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 1
    ? Math.round(value * 100)
    : null;
}

function frameFakeProbability(frame: FrameResult): number | null {
  if (typeof frame.fake_probability === "number" && Number.isFinite(frame.fake_probability)) {
    return frame.fake_probability;
  }

  let fake = 0;
  let real = 0;
  for (const prediction of frame.predictions ?? []) {
    const label = String(prediction.label ?? "").toLowerCase().replace(/[^a-z0-9]/g, "");
    const score = Number(prediction.score);
    if (!Number.isFinite(score)) continue;
    if (["fake", "deepfake", "spoof", "synthetic", "generated", "manipulated"].includes(label)) fake += score;
    else if (["real", "authentic", "genuine", "human", "original", "bonafide"].includes(label)) real += score;
  }
  const total = fake + real;
  return total > 0 ? fake / total : null;
}

export async function analyze(file: File, onProgress: (n: number) => void, signal: AbortSignal, onAnalyzing?: () => void): Promise<Report> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", `${API}/analyze`);
    xhr.responseType = "json";
    xhr.timeout = 6 * 60 * 1000;
    xhr.upload.onload = () => onAnalyzing?.();
    xhr.upload.onprogress = event => {
      if (event.lengthComputable) onProgress(event.loaded / event.total);
    };
    xhr.onerror = () => reject(new Error("The connection to the analysis service was interrupted. Check the service and try again."));
    xhr.ontimeout = () => reject(new Error("Analysis took longer than six minutes and timed out. Try a shorter clip or retry when the service is less busy."));
    xhr.onabort = () => reject(new DOMException("Cancelled", "AbortError"));
    xhr.onload = () => {
      if (xhr.status < 200 || xhr.status >= 300) {
        const detail = typeof xhr.response?.detail === "string" ? xhr.response.detail : "";
        reject(new Error(detail || `Analysis service returned HTTP ${xhr.status}. Please retry shortly.`));
        return;
      }

      const data = xhr.response as AnalysisPayload | null;
      if (!data) {
        reject(new Error("The analysis service returned an empty response. Please try again."));
        return;
      }

      const videoScore = percentage(data.video_score);
      const audioScore = percentage(data.audio_score);
      const combinedScore = percentage(data.fake_probability);
      const availableScores = [videoScore, audioScore].filter((score): score is number => score !== null);
      const estimatedScore = combinedScore ?? (availableScores.length
        ? Math.round(availableScores.reduce((sum, score) => sum + score, 0) / availableScores.length)
        : null);
      const verdict: Verdict = estimatedScore === null
        ? "inconclusive"
        : estimatedScore >= 65 ? "likely-manipulated"
        : estimatedScore <= 35 ? "likely-authentic"
        : "inconclusive";
      const frames = data.video?.frames ?? [];
      const flags = frames.flatMap(frame => {
        const score = frameFakeProbability(frame);
        return score === null ? [] : [{ timestamp: Number(frame.timestamp ?? 0), score }];
      });
      const frameCount = Number(data.video?.frames_analyzed ?? frames.length);
      const errors = Array.isArray(data.errors) ? data.errors.filter(error => typeof error === "string") : [];
      const analysisFailed = videoScore === null && audioScore === null;
      const explanation = analysisFailed
        ? errors.join(" ") || "No usable video or audio score was returned. Try a different clip or check that the analysis models are available."
        : videoScore !== null
          ? `Video analysis returned a model estimate from ${frameCount} sampled frames.${audioScore === null ? ` ${errors[0] || "Audio analysis was unavailable for this clip."}` : " Audio was also analyzed."}`
          : "Audio analysis returned a model estimate. Video analysis was unavailable for this clip.";

      resolve({
        job: {
          id: data.request_id || crypto.randomUUID(),
          filename: file.name,
          status: analysisFailed ? "failed" : "complete",
        },
        verdict,
        range: availableScores.length
          ? [Math.min(...availableScores), Math.max(...availableScores)]
          : null,
        videoScore,
        audioScore,
        frameCount,
        explanation,
        evidence: [],
        flags,
        raw: data,
      });
    };
    signal.addEventListener("abort", () => xhr.abort(), { once: true });
    const body = new FormData();
    body.append("file", file);
    xhr.send(body);
  });
}

// The UI uses the real FastAPI adapter by default. No mock verdicts are shown as real analyses.
