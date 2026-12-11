import { describe, expect } from "bun:test"
import { Deferred, Effect, Schema, Stream } from "effect"
import { AI, ai, LanguageModel, Message, tool, type LLMRequest, type ToolCallPart } from "../../src/effect.js"
import * as Anthropic from "../../src/providers/anthropic.js"
import * as OpenAI from "../../src/providers/openai.js"
import { compileRequest } from "../../src/route/client.js"
import { recordedTests } from "../recorded-test.js"

// Live async tool calls through the package: OpenAI Responses (GPT-6 Luna) and Anthropic Messages (Sonnet 5.5) take
// them, GPT-5.6 and Opus 4.7 don't. The bundled catalog doesn't carry `tools.async` yet, so the async models set it.
const withAsync = (model: LanguageModel) =>
  LanguageModel.update(model, {
    capabilities: { ...model.capabilities, tools: { ...model.capabilities?.tools, async: true } },
  })
const openai = OpenAI.openai({ apiKey: process.env.OPENAI_API_KEY ?? "fixture" })
const anthropic = Anthropic.anthropic({ apiKey: process.env.ANTHROPIC_API_KEY ?? "fixture" })

const providers = [
  {
    name: "OpenAI Responses",
    recorded: recordedTests({
      prefix: "openai-responses-async-tools",
      provider: "openai",
      protocol: "openai-responses",
      requires: ["OPENAI_API_KEY"],
    }),
    model: withAsync(openai.model("gpt-6-luna")),
    ordinary: openai.model("gpt-5.6"),
    native: { reasoningEffort: "low" },
  },
  {
    name: "Anthropic Messages",
    recorded: recordedTests({
      prefix: "anthropic-messages-async-tools",
      provider: "anthropic",
      protocol: "anthropic-messages",
      requires: ["ANTHROPIC_API_KEY"],
      options: { redact: { allowRequestHeaders: ["anthropic-version"] } },
    }),
    model: withAsync(anthropic.model("claude-sonnet-5-5")),
    ordinary: anthropic.model("claude-opus-4-7"),
    native: undefined,
  },
] as const

const system =
  "Start the weather lookup and answer the independent question without waiting for it. Use the weather result " +
  "only once it arrives, and never invent it. While a lookup is running and you have nothing else to do, wait for it."
const prompt = "Check the weather for Paris. Meanwhile, list three essentials for any city trip, one line each."
const RESULT = "Paris: 22°C and clear"

const weather = tool({
  name: "get_weather",
  description: "Read a weather snapshot for a city. Slow: the result arrives later.",
  input: Schema.Struct({ city: Schema.String }),
  async: true,
})

const calls = (message: Message) => Message.toolCalls(message)

// Answer a step's calls: the protocol's `wait` call with news, and the weather call with a running result.
const answer = (step: Message, news: boolean): ReadonlyArray<Message> =>
  calls(step).map((call) =>
    call.name === "wait"
      ? Message.tool({ id: call.id, name: call.name, result: news ? "A result arrived." : "No news yet." })
      : Message.tool({
          id: call.id,
          name: call.name,
          result: "Started job 7. The lookup is still running.",
          resultType: "text",
          running: true,
        }),
  )

const late = (call: ToolCallPart) => Message.tool({ id: call.id, name: call.name, result: RESULT, resultType: "text" })

const bodyOf = (request: LLMRequest) =>
  compileRequest(request).pipe(Effect.map((compiled) => JSON.parse(JSON.stringify(compiled.body))))

describe.each(providers)("async tools recorded: $name", (provider) => {
  const request = (messages: ReadonlyArray<Message>, model: LanguageModel = provider.model) =>
    ai.request({ model, system, messages, tools: [weather], maxTokens: 2048, native: provider.native })

  // Steps 1 and 2: the model calls the async tool, gets a running result, and continues.
  const start = Effect.gen(function* () {
    const first = yield* ai.generate(request([Message.user(prompt)]))
    const call = calls(first.message).find((part) => part.name === "get_weather")
    expect(call).toBeDefined()
    const running = [Message.user(prompt), first.message, ...answer(first.message, false)]
    const second = yield* ai.generate(request(running))
    expect(calls(second.message).every((part) => part.name === "wait")).toBe(true)
    return { call: call!, running, history: [...running, second.message, ...answer(second.message, true)] }
  })

  provider.recorded.effect("continues past a running call and uses its late result", () =>
    Effect.gen(function* () {
      const started = yield* start
      const final = yield* ai.generate(request([...started.history, late(started.call)]))

      expect(Message.text(final.message)).toContain("22")
      expect(final.finish.reason).toBe("stop")
    }),
  )

  provider.recorded.effect("replays a history with a running call", () =>
    Effect.gen(function* () {
      const first = yield* ai.generate(request([Message.user(prompt)]))
      const history = [Message.user(prompt), first.message, ...answer(first.message, false)]
      const replayed = yield* Effect.forEach([1, 2], () => ai.generate(request(history)))
      const body = yield* bodyOf(request(history))

      expect(replayed.map((response) => response.finish.reason)).not.toContain("error")
      if (provider.name === "OpenAI Responses") {
        expect(body.input).toContainEqual(expect.objectContaining({ type: "function_call", async: true }))
        expect(body.input).not.toContainEqual(expect.objectContaining({ type: "function_call_output" }))
        // GPT-6 takes tool updates in place, so the tools go in a leading `additional_tools` item.
        expect(body.input.find((item: { type: string }) => item.type === "additional_tools").tools).toEqual([
          expect.objectContaining({ name: "get_weather", async: true }),
        ])
        return
      }
      expect(body.tools.at(-1)).toEqual({ type: "wait_20261101", name: "wait" })
      expect(body.messages.at(-1).content).toEqual([expect.objectContaining({ status: "running" })])
    }),
  )

  provider.recorded.effect("switches mid-session to a model without async tools", () =>
    Effect.gen(function* () {
      const started = yield* start
      const switched = request([...started.history, late(started.call)], provider.ordinary)
      const final = yield* ai.generate(switched)
      const body = yield* bodyOf(switched)

      expect(Message.text(final.message)).toContain("22")
      expect(JSON.stringify(body)).not.toContain('"async"')
      expect(JSON.stringify(body)).not.toContain('"status":"running"')
      expect(JSON.stringify(body)).not.toContain("wait_20261101")
      if (provider.name === "OpenAI Responses") {
        const index = body.input.findIndex((item: { type: string }) => item.type === "function_call")
        expect(body.input[index + 1]).toEqual({
          type: "function_call_output",
          call_id: started.call.id,
          output: RESULT,
        })
        return
      }
      const results = body.messages.flatMap((message: { content: Array<{ type: string }> }) =>
        Array.isArray(message.content) ? message.content.filter((block) => block.type === "tool_result") : [],
      )
      expect(results.filter((block: { tool_use_id?: string }) => block.tool_use_id === started.call.id)).toEqual([
        expect.objectContaining({ content: RESULT }),
      ])
    }),
  )

  provider.recorded.effect("runs an async and an ordinary tool in ai.loop", () =>
    Effect.gen(function* () {
      const job = yield* Deferred.make<void>()
      const finished = yield* Deferred.make<void>()
      const slow = tool({
        ...weather,
        output: Schema.String,
        execute: () =>
          Deferred.await(job).pipe(Effect.as(RESULT), Effect.ensuring(Deferred.succeed(finished, undefined))),
      })
      const time = tool({
        name: "get_time",
        description: "Read the local time in a city.",
        input: Schema.Struct({ city: Schema.String }),
        output: Schema.String,
        execute: () => Effect.succeed("09:30"),
      })
      // The weather lookup finishes once the loop has sent the step after its running result, so replay is stable.
      let sent = 0
      const events = yield* ai
        .loop({
          model: provider.model,
          system,
          prompt: "What's the weather in Paris, and what time is it there? Start both lookups now.",
          tools: [slow, time],
          maxTokens: 2048,
          native: provider.native,
        })
        .pipe(
          Stream.runCollect,
          AI.withMiddleware((input, next) =>
            Effect.gen(function* () {
              sent += 1
              if (sent === 2) {
                yield* Deferred.succeed(job, undefined)
                yield* Deferred.await(finished)
                yield* Effect.yieldNow
              }
              return yield* next(input)
            }),
          ),
        )
      const list = Array.from(events)
      const results = list.flatMap((event) => (event.type === "tool-result" ? [event] : []))
      const weatherResults = results.filter((event) => event.name === "get_weather")

      // Each weather call gets a running result first and its final result in a later step.
      const ids = [...new Set(weatherResults.map((event) => event.id))]
      expect(ids.length).toBeGreaterThan(0)
      for (const id of ids)
        expect(weatherResults.filter((event) => event.id === id).map((event) => [event.running, event.result])).toEqual(
          [
            [true, expect.anything()],
            [undefined, { type: "text", value: RESULT }],
          ],
        )
      expect(results.some((event) => event.name === "get_time")).toBe(true)
      if (provider.name === "Anthropic Messages")
        expect(results).toContainEqual(
          expect.objectContaining({ name: "wait", result: { type: "text", value: "A result arrived." } }),
        )
      const finish = list.at(-1)
      expect(finish?.type).toBe("finish")
      expect(finish?.type === "finish" ? Message.text(finish.message!) : "").toContain("22")
    }),
  )
})

export type { ToolResultPart }
