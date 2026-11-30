import { describe, expect, it } from 'vitest'
import { DEFAULT_META, lineageOf } from './pipeline'

describe('lineageOf', () => {
  it('defaults to off, sending to the local file', () => {
    expect(lineageOf(DEFAULT_META)).toEqual({ enabled: false, connection: '' })
  })
  it('reads the pipeline setting, keeping defaults for missing fields', () => {
    expect(lineageOf({ ...DEFAULT_META, metadata: { lineage: { enabled: true } } })).toEqual({ enabled: true, connection: '' })
    expect(lineageOf({ ...DEFAULT_META, metadata: { lineage: { enabled: true, connection: 'marquez' } } }).connection).toBe('marquez')
  })
})
