import { createOpenAI } from "@ai-sdk/openai";
import { stepCountIs, streamText, tool } from "ai";
import { z } from "zod";
import {
  resetOpenAICompatibleRepairsForTesting,
  withOpenAICompatibleRepairs,
} from "../src/openai-compatible-fetch";

const SIGNATURE = { google: { thought_signature: "sig-abc" } };

/** Gemini's OpenAI-compatible stream: complete calls, no `index`, separate chunks. */
function geminiToolCallStream(): string {
  const chunk = (delta: unknown, finish?: string) =>
    `data: ${JSON.stringify({
      id: "resp-1",
      object: "chat.completion.chunk",
      created: 1,
      model: "gemini-3.8-flash",
      choices: [{ index: 0, delta, ...(finish ? { finish_reason: finish } : {}) }],
    })}\n\n`;
  return [
    chunk({
      role: "assistant",
      tool_calls: [
        {
          extra_content: SIGNATURE,
          id: "call_1",
          type: "function",
          function: { name: "get_part", arguments: '{"part_number":"A1"}' },
        },
      ],
    }),
    chunk({
      role: "assistant",
      tool_calls: [
        {
          id: "call_2",
          type: "function",
          function: { name: "get_part", arguments: '{"part_number":"B2"}' },
        },
      ],
    }),
    chunk({ role: "assistant" }, "stop"),
    "data: [DONE]\n\n",
  ].join("");
}

function textStream(text: string): string {
  return [
    `data: ${JSON.stringify({
      id: "resp-2",
      object: "chat.completion.chunk",
      created: 2,
      model: "gemini-3.8-flash",
      choices: [{ index: 0, delta: { role: "assistant", content: text }, finish_reason: "stop" }],
    })}\n\n`,
    "data: [DONE]\n\n",
  ].join("");
}

/** Splits the body into small byte chunks so SSE lines straddle reads. */
function sse(body: string): Response {
  const bytes = new TextEncoder().encode(body);
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (let i = 0; i < bytes.length; i += 7) controller.enqueue(bytes.slice(i, i + 7));
      controller.close();
    },
  });
  return new Response(stream, { headers: { "content-type": "text/event-stream" } });
}

describe("withOpenAICompatibleRepairs", () => {
  beforeEach(() => resetOpenAICompatibleRepairsForTesting());

  it("runs Gemini-style parallel tool calls and returns their signatures", async () => {
    const requests: Array<Record<string, any>> = [];
    const replies = [geminiToolCallStream(), textStream("done")];
    const upstream = vi.fn(async (_input: unknown, init?: RequestInit) => {
      requests.push(JSON.parse(String(init?.body)));
      return sse(replies[requests.length - 1]!);
    });
    const model = createOpenAI({
      apiKey: "k",
      baseURL: "https://example.test/v1",
      fetch: withOpenAICompatibleRepairs(upstream as unknown as typeof fetch),
    }).chat("gemini-3.8-flash");

    const seen: string[] = [];
    const result = streamText({
      model,
      prompt: "look up A1 and B2",
      stopWhen: stepCountIs(2),
      tools: {
        get_part: tool({
          inputSchema: z.object({ part_number: z.string() }),
          execute: async ({ part_number }) => {
            seen.push(part_number);
            return { part_number };
          },
        }),
      },
    });

    expect(await result.text).toBe("done");
    expect(seen.sort()).toEqual(["A1", "B2"]);
    const assistant = requests[1]!.messages.find(
      (m: { role: string }) => m.role === "assistant",
    );
    expect(assistant.tool_calls).toEqual([
      expect.objectContaining({ id: "call_1", extra_content: SIGNATURE }),
      expect.not.objectContaining({ extra_content: expect.anything() }),
    ]);
  });

  it("leaves a compliant stream byte-for-byte unchanged", async () => {
    const body = [
      `data: ${JSON.stringify({
        choices: [
          {
            index: 0,
            delta: {
              tool_calls: [
                { index: 0, id: "c", type: "function", function: { name: "f", arguments: "" } },
              ],
            },
          },
        ],
      })}`,
      `data: ${JSON.stringify({
        choices: [{ index: 0, delta: { tool_calls: [{ index: 0, function: { arguments: "{}" } }] } }],
      })}`,
      "data: [DONE]",
      "",
    ].join("\n");
    const wrapped = withOpenAICompatibleRepairs((async () => sse(body)) as unknown as typeof fetch);
    const response = await wrapped("https://example.test/v1/chat/completions", {
      method: "POST",
      body: "{}",
    });
    expect(await response.text()).toBe(body);
  });

  it("gives an id-less continuation the index of the call before it", async () => {
    const body = [
      `data: ${JSON.stringify({
        choices: [{ index: 0, delta: { tool_calls: [{ id: "c", function: { name: "f", arguments: "{" } }] } }],
      })}`,
      `data: ${JSON.stringify({
        choices: [{ index: 0, delta: { tool_calls: [{ function: { arguments: "}" } }] } }],
      })}`,
      "",
    ].join("\n");
    const wrapped = withOpenAICompatibleRepairs((async () => sse(body)) as unknown as typeof fetch);
    const text = await (await wrapped("https://example.test", { method: "POST" })).text();
    const indexes = text
      .split("\n")
      .filter((line) => line.startsWith("data: "))
      .map((line) => JSON.parse(line.slice(6)).choices[0].delta.tool_calls[0].index);
    expect(indexes).toEqual([0, 0]);
  });

  it("records signatures from non-streamed completions", async () => {
    const completion = {
      choices: [
        {
          index: 0,
          message: {
            role: "assistant",
            tool_calls: [
              { id: "call_9", type: "function", extra_content: SIGNATURE, function: { name: "f", arguments: "{}" } },
            ],
          },
        },
      ],
    };
    const bodies: string[] = [];
    const wrapped = withOpenAICompatibleRepairs((async (_input: unknown, init?: RequestInit) => {
      bodies.push(String(init?.body));
      return new Response(JSON.stringify(completion), {
        headers: { "content-type": "application/json" },
      });
    }) as unknown as typeof fetch);
    await (await wrapped("https://example.test", { method: "POST", body: "{}" })).json();
    await wrapped("https://example.test", {
      method: "POST",
      body: JSON.stringify({
        messages: [
          { role: "assistant", tool_calls: [{ id: "call_9", type: "function", function: { name: "f", arguments: "{}" } }] },
        ],
      }),
    });
    expect(JSON.parse(bodies[1]!).messages[0].tool_calls[0].extra_content).toEqual(SIGNATURE);
  });
});
