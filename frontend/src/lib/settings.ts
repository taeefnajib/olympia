// Settings: the AI model providers, the default model (what Oly uses) and a prompt to try a connection.
// Provider keys are saved as connections (lib/connections.ts), so they go to the OS keychain like any secret.

export interface AiProvider {
  key: string
  /** The connector type of this provider's connections, e.g. "llm_anthropic". */
  connector: string
  label: string
  description: string
  needs_key: boolean
  key_url: string
  model_hint: string
}

export interface AiDefault { connection: string; model: string }
/** The saved model answers the LLM nodes reuse (a local SQLite file). */
export interface AnswerCache { entries: number; size_kb: number }
export interface AiTryResult { text: string; model: string; input_tokens: number | null; output_tokens: number | null; seconds: number }

async function call<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  const body = await res.json().catch(() => ({}))
  if (!res.ok) {
    const detail = body?.detail
    throw new Error(typeof detail === 'string' ? detail : detail?.detail ?? `Request failed (${res.status})`)
  }
  return body as T
}

const json = (method: string, data: unknown): RequestInit => ({
  method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(data),
})

export const settingsApi = {
  ai: () => call<AiDefault & { providers: AiProvider[]; answer_cache: AnswerCache }>('/api/settings/ai'),
  clearAnswers: () => call<AnswerCache>('/api/settings/ai/cache', { method: 'DELETE' }),
  setDefault: (value: AiDefault) => call<AiDefault>('/api/settings/ai', json('PUT', value)),
  tryPrompt: (connection: string, prompt: string, model = '') =>
    call<AiTryResult>('/api/settings/ai/try', json('POST', { connection, model, prompt })),
}

/** Connector types that are AI model providers. */
export const isAiConnector = (type: string): boolean => type.startsWith('llm_')

/** A name for a new connection to provider ``key``: the key itself, else key-2, key-3, ... */
export function freeConnectionName(key: string, taken: Iterable<string>): string {
  const used = new Set(taken)
  let name = key
  for (let i = 2; used.has(name); i++) name = `${key}-${i}`
  return name
}
