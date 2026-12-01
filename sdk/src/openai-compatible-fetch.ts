/**
 * A `fetch` wrapper for OpenAI-compatible Chat Completions endpoints whose
 * wire format drifts from what the AI SDK's OpenAI provider parses.
 *
 * Two repairs, both needed for Gemini's OpenAI-compatible endpoint
 * (`generativelanguage.googleapis.com/v1beta/openai/`):
 *
 * 1. Streamed `choices[].delta.tool_calls[]` entries may omit `index`. The
 *    provider's chunk schema requires it, so the whole turn fails with
 *    "Type validation failed". Gemini also sends parallel calls in separate
 *    chunks, each a complete call, so the index is assigned per call id: a new
 *    id takes the next index, a repeated id keeps its own, and an entry with
 *    no id continues the call before it.
 *
 * 2. Tool calls may carry `extra_content` (Gemini's `thought_signature`),
 *    which the provider drops. Gemini 3 and later reject the next request
 *    with HTTP 400 when a function call comes back without it. The wrapper
 *    records `extra_content` by tool call id as responses arrive and puts it
 *    back on the matching assistant `tool_calls` of later requests.
 *
 * Both repairs only fill what is missing; a compliant endpoint's traffic
 * passes through unchanged.
 */

type FetchFn = typeof globalThis.fetch;

/** Tool call ids are unique per provider response; this bounds memory only. */
const MAX_RECORDED_TOOL_CALLS = 2000;
const extraContentByToolCallId = new Map<string, unknown>();

function recordExtraContent(id: unknown, extraContent: unknown): void {
  if (typeof id !== "string" || !id || extraContent === undefined) return;
  extraContentByToolCallId.delete(id);
  extraContentByToolCallId.set(id, extraContent);
  if (extraContentByToolCallId.size > MAX_RECORDED_TOOL_CALLS) {
    const oldest = extraContentByToolCallId.keys().next().value;
    if (oldest !== undefined) extraContentByToolCallId.delete(oldest);
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** Restores recorded `extra_content` on outgoing assistant tool calls. */
function restoreExtraContent(body: string): string {
  if (extraContentByToolCallId.size === 0) return body;
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return body;
  }
  if (!isRecord(parsed) || !Array.isArray(parsed.messages)) return body;
  let changed = false;
  for (const message of parsed.messages) {
    if (!isRecord(message) || message.role !== "assistant") continue;
    if (!Array.isArray(message.tool_calls)) continue;
    for (const call of message.tool_calls) {
      if (!isRecord(call) || call.extra_content !== undefined) continue;
      if (typeof call.id !== "string") continue;
      const recorded = extraContentByToolCallId.get(call.id);
      if (recorded === undefined) continue;
      call.extra_content = recorded;
      changed = true;
    }
  }
  return changed ? JSON.stringify(parsed) : body;
}

interface ChoiceIndexState {
  indexById: Map<string, number>;
  nextIndex: number;
  lastIndex: number | undefined;
}

/** Repairs one streamed chunk in place; returns whether it changed. */
function repairChunk(
  chunk: unknown,
  states: Map<number, ChoiceIndexState>,
): boolean {
  if (!isRecord(chunk) || !Array.isArray(chunk.choices)) return false;
  let changed = false;
  for (const choice of chunk.choices) {
    if (!isRecord(choice) || !isRecord(choice.delta)) continue;
    const calls = choice.delta.tool_calls;
    if (!Array.isArray(calls)) continue;
    const choiceIndex = typeof choice.index === "number" ? choice.index : 0;
    let state = states.get(choiceIndex);
    if (!state) {
      state = { indexById: new Map(), nextIndex: 0, lastIndex: undefined };
      states.set(choiceIndex, state);
    }
    for (const call of calls) {
      if (!isRecord(call)) continue;
      const id = typeof call.id === "string" && call.id ? call.id : undefined;
      recordExtraContent(id, call.extra_content);
      if (typeof call.index === "number") {
        if (id) state.indexById.set(id, call.index);
        state.nextIndex = Math.max(state.nextIndex, call.index + 1);
        state.lastIndex = call.index;
        continue;
      }
      let index: number;
      if (id) {
        index = state.indexById.get(id) ?? state.nextIndex++;
        state.indexById.set(id, index);
      } else {
        index = state.lastIndex ?? state.nextIndex++;
      }
      call.index = index;
      state.lastIndex = index;
      changed = true;
    }
  }
  return changed;
}

function repairSseLine(
  line: string,
  states: Map<number, ChoiceIndexState>,
): string {
  const match = /^data:\s?(.*?)(\r?)$/.exec(line);
  if (!match || match[1] === "[DONE]" || match[1] === "") return line;
  let chunk: unknown;
  try {
    chunk = JSON.parse(match[1]);
  } catch {
    return line;
  }
  return repairChunk(chunk, states)
    ? `data: ${JSON.stringify(chunk)}${match[2]}`
    : line;
}

function repairEventStream(
  body: ReadableStream<Uint8Array>,
): ReadableStream<Uint8Array> {
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  const states = new Map<number, ChoiceIndexState>();
  let pending = "";
  return body.pipeThrough(
    new TransformStream<Uint8Array, Uint8Array>({
      transform(bytes, controller) {
        pending += decoder.decode(bytes, { stream: true });
        const lines = pending.split("\n");
        pending = lines.pop() ?? "";
        if (lines.length === 0) return;
        const repaired = lines.map((line) => repairSseLine(line, states));
        controller.enqueue(encoder.encode(`${repaired.join("\n")}\n`));
      },
      flush(controller) {
        pending += decoder.decode();
        if (pending) controller.enqueue(encoder.encode(repairSseLine(pending, states)));
      },
    }),
  );
}

function recordFromCompletion(text: string): void {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    return;
  }
  if (!isRecord(parsed) || !Array.isArray(parsed.choices)) return;
  for (const choice of parsed.choices) {
    if (!isRecord(choice) || !isRecord(choice.message)) continue;
    const calls = choice.message.tool_calls;
    if (!Array.isArray(calls)) continue;
    for (const call of calls) {
      if (isRecord(call)) recordExtraContent(call.id, call.extra_content);
    }
  }
}

export function withOpenAICompatibleRepairs(baseFetch?: FetchFn): FetchFn {
  return async (input, init) => {
    const doFetch = baseFetch ?? globalThis.fetch;
    const nextInit =
      typeof init?.body === "string"
        ? { ...init, body: restoreExtraContent(init.body) }
        : init;
    const response = await doFetch(input, nextInit);
    if (!response.ok || !response.body) return response;
    const contentType = response.headers.get("content-type") ?? "";
    if (contentType.includes("text/event-stream")) {
      return new Response(repairEventStream(response.body), {
        status: response.status,
        statusText: response.statusText,
        headers: response.headers,
      });
    }
    if (contentType.includes("application/json")) {
      const text = await response.text();
      recordFromCompletion(text);
      return new Response(text, {
        status: response.status,
        statusText: response.statusText,
        headers: response.headers,
      });
    }
    return response;
  };
}

/** Test hook: forget recorded `extra_content`. */
export function resetOpenAICompatibleRepairsForTesting(): void {
  extraContentByToolCallId.clear();
}
