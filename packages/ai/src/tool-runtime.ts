import { Effect, Schema } from "effect"
import {
  AIError,
  StreamEvent,
  type ToolCallPart,
  ToolFailure,
  ToolResultValue,
  type ToolResultValue as ToolResultValueType,
} from "./schema/index.js"
import { compiled, executeOf, project, type AnyTool, type ToolExecute } from "./tool.js"

const isToolResultValue = Schema.is(ToolResultValue)

export interface DispatchResult {
  readonly result: ToolResultValueType
  /** The call is still running; its final result comes later. */
  readonly running?: true
  readonly events: ReadonlyArray<StreamEvent>
}

/** The tool a call names, by its path when namespaced. */
export const toolOf = (tools: ReadonlyArray<AnyTool>, call: ToolCallPart) => {
  const name = call.namespace === undefined ? call.name : `${call.namespace}.${call.name}`
  return tools.find((item) => item.name === name)
}

/**
 * Execute one canonical tool call without owning provider IO or continuation. The model gets back an error result for
 * a call it got wrong or a `ToolFailure`; a value that breaks the tool's own `output` schema is a bug in the tool, so
 * it fails with an `AIError` instead.
 */
export const dispatch = (tools: ReadonlyArray<AnyTool>, call: ToolCallPart): Effect.Effect<DispatchResult, AIError> => {
  const name = call.namespace === undefined ? call.name : `${call.namespace}.${call.name}`
  const tool = toolOf(tools, call)
  if (!tool)
    return Effect.succeed(
      result(call, {
        type: "error",
        value: `No tool named "${name}" is currently available. Please use a tool from the available tool list.`,
      }),
    )
  const execute = executeOf(tool)
  if (!execute) return Effect.succeed(result(call, { type: "error", value: `Tool has no execute handler: ${name}` }))

  return decodeAndExecute(tool, execute, call).pipe(
    Effect.map((value) => result(call, value)),
    Effect.catchTag("Tool.Error", (failure) => Effect.succeed(result(call, { type: "error", value: failure.message }))),
  )
}

/** A call the loop answers after a step. With `error` or `result`, it is not run and the model gets that back. */
export interface PendingCall {
  readonly call: ToolCallPart
  readonly error?: string
  readonly result?: ToolResultValueType
}

/** Run a step's tool calls concurrently, with results in call order. */
export const runTools = (tools: ReadonlyArray<AnyTool>, calls: ReadonlyArray<PendingCall>) =>
  Effect.forEach(
    calls,
    (item) => {
      if (item.error !== undefined) return Effect.succeed(result(item.call, { type: "error", value: item.error }))
      if (item.result !== undefined) return Effect.succeed(result(item.call, item.result))
      return dispatch(tools, item.call)
    },
    { concurrency: "unbounded" },
  )

const decodeAndExecute = (tool: AnyTool, execute: ToolExecute<any, any>, call: ToolCallPart) => {
  const codecs = compiled(tool)
  return codecs.decode(call.input).pipe(
    Effect.mapError((error) => new ToolFailure({ message: `Invalid tool input: ${error.message}` })),
    Effect.flatMap((decoded) =>
      execute(decoded, {
        id: call.id,
        name: call.name,
        namespace: call.namespace,
      }).pipe(
        Effect.flatMap((value) =>
          codecs.encode(value).pipe(
            Effect.mapError(
              (error) =>
                new AIError({
                  reason: new AIError.InvalidOutput({
                    message: `Tool ${tool.name} returned a value that doesn't match its output schema: ${error.message}`,
                  }),
                }),
            ),
          ),
        ),
        Effect.map((encoded) =>
          codecs.legacyResult && isToolResultValue(encoded) ? encoded : project(tool, decoded, call.id, encoded),
        ),
      ),
    ),
  )
}

/** Answer a call with `value`, which is not its final result when `running`. */
export const result = (call: ToolCallPart, value: ToolResultValueType, running?: true): DispatchResult => ({
  result: value,
  ...(running ? { running } : {}),
  events: [
    StreamEvent.toolResult({
      id: call.id,
      name: call.name,
      namespace: call.namespace,
      result: value,
      ...(running ? { running } : {}),
      native: call.native,
    }),
  ],
})

export const ToolRuntime = { dispatch } as const
