export interface NormalizedPoint {
  x: number;
  y: number;
}

export interface NormalizedBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface StepTimings {
  plan_ms: number;
  ground_ms: number;
  act_ms: number;
  verify_ms: number;
  total_ms: number;
}

export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  thoughts_tokens?: number;
  image_tokens?: number;
  text_tokens?: number | null;
}

export interface SourceLine {
  line: number;
  text: string;
  current?: boolean;
}

export interface SourceLocation {
  file: string;
  line?: number;
  function?: string;
  snippet?: SourceLine[];
}

export interface BatchInfo {
  id: string;
  index: number;
  size: number;
  planned_actions?: string[];
}

export interface TraceArtifacts {
  raw_screenshot?: string;
  annotated_screenshot?: string;
  after_screenshot?: string;
}

export interface TraceEvent {
  step: number;
  kind: string;
  timestamp?: string;
  invocation_id?: string | null;
  api?: string | null;
  goal?: string | null;
  action_args?: Record<string, unknown>;
  source?: SourceLocation | null;
  batch?: BatchInfo | null;
  target?: string | null;
  point?: NormalizedPoint | null;
  planner_point?: NormalizedPoint | null;
  planner_grounder_delta_px?: number | null;
  box?: NormalizedBox | null;
  grounding_source?: string | null;
  succeeded: boolean;
  latency_ms?: number;
  timings?: StepTimings | null;
  usage?: TokenUsage | null;
  diff_ratio?: number | null;
  reasoning?: string | null;
  reflection?: string | null;
  expected_outcome?: string | null;
  verified?: boolean | null;
  verification_reason?: string | null;
  error?: string | null;
  prompt_context?: Record<string, unknown>;
  metadata?: {
    artifacts?: TraceArtifacts;
    screen_changed?: boolean | null;
    [key: string]: unknown;
  };
}

export interface TraceSummary {
  step_count?: number;
  succeeded_count?: number;
  failed_count?: number;
  plan_turns?: number;
  batch_count?: number;
  batched_steps?: number;
  saved_plans?: number;
  total_ms?: number;
  plan_ms?: number;
  ground_ms?: number;
  act_ms?: number;
  verify_ms?: number;
  input_tokens?: number;
  output_tokens?: number;
  thoughts_tokens?: number;
  answer_tokens?: number;
  image_tokens?: number;
  text_tokens?: number | null;
  total_tokens?: number;
  thoughts_ratio?: number | null;
  drift_samples?: number;
  mean_drift_px?: number | null;
  max_drift_px?: number | null;
  drift_status?: string;
  drift_recommendation?: string;
  grounded_count?: number;
  cache_hits?: number;
  cache_hit_rate?: number | null;
  started_at?: string | null;
  ended_at?: string | null;
  primary_api?: string | null;
  primary_goal?: string | null;
  primary_source?: string | null;
}

export interface ReportPayload {
  run_name: string;
  summary: TraceSummary;
  events: TraceEvent[];
  local_mode?: boolean;
}

export interface RunListItem {
  run_name: string;
  run_dir?: string;
  mtime?: number;
  has_report?: boolean;
  has_summary?: boolean;
  corrupt?: boolean;
  error?: string | null;
  summary?: TraceSummary;
}

export interface HubConfig {
  trace_root: string;
  root_name: string;
  allow_index: boolean;
}

export type ViewMode = "before" | "after" | "compare";
export type ZoomMode = "fit" | "smart" | "100";

export interface UserPrefs {
  preferredTab: ViewMode;
  preferredMarkers: boolean | null;
  preferredZoomMode: ZoomMode;
  inspectorCollapsed: boolean;
  sidebarCollapsed: boolean;
  telemetryCompact: boolean | null;
  openDetails: Record<string, boolean>;
}
