import { describe, expect, it } from 'vitest'
import { freeConnectionName, isAiConnector } from './settings'

describe('AI settings helpers', () => {
  it('recognises AI model connectors', () => {
    expect(isAiConnector('llm_anthropic')).toBe(true)
    expect(isAiConnector('llm_ollama')).toBe(true)
    expect(isAiConnector('sql')).toBe(false)
    expect(isAiConnector('saas_github')).toBe(false)
  })

  it('names a new connection after its provider without clashing', () => {
    expect(freeConnectionName('anthropic', [])).toBe('anthropic')
    expect(freeConnectionName('anthropic', ['anthropic', 'openai'])).toBe('anthropic-2')
    expect(freeConnectionName('anthropic', ['anthropic', 'anthropic-2'])).toBe('anthropic-3')
  })
})
