import { useEffect, useMemo, useRef, useState } from 'react'
import { useUiStore } from '../../store/uiStore'
import { useConnectionStore } from '../../store/connectionStore'
import { connectionsApi, type SavedConnection, type TestResult } from '../../lib/connections'
import { settingsApi, isAiConnector, freeConnectionName, type AiDefault, type AiProvider, type AiTryResult, type AnswerCache } from '../../lib/settings'
import { FormField } from './ConnectionsModal'

const input: React.CSSProperties = {
  background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 6, color: 'var(--text)',
  fontSize: 12, padding: '6px 10px', outline: 'none', fontFamily: 'var(--font)', width: '100%',
}
const label: React.CSSProperties = { fontSize: 11, fontWeight: 600, color: 'var(--text-dim)' }
const muted: React.CSSProperties = { fontSize: 11, color: 'var(--text-muted)', lineHeight: 1.6 }
const card: React.CSSProperties = { border: '1px solid var(--border)', borderRadius: 10, padding: 12, background: 'var(--card)' }
const btn = (primary = false): React.CSSProperties => ({
  padding: '6px 12px', borderRadius: 6, fontSize: 12, fontWeight: 500, cursor: 'pointer', fontFamily: 'var(--font)',
  border: primary ? '1px solid transparent' : '1px solid var(--border)',
  background: primary ? 'var(--accent)' : 'var(--card)', color: primary ? 'white' : 'var(--text)',
})

type Draft = { provider: AiProvider; name: string; values: Record<string, unknown>; saved: SavedConnection | null }

/** Settings → AI models: connect providers, pick the default model (Oly's), and try a prompt. */
export function AiModelsSection() {
  const { showToast } = useUiStore()
  const { connectors, connections, loaded, load, save, remove } = useConnectionStore()
  const [providers, setProviders] = useState<AiProvider[]>([])
  const [answers, setAnswers] = useState<AnswerCache | null>(null)
  const [current, setCurrent] = useState<AiDefault>({ connection: '', model: '' })
  const [draft, setDraft] = useState<Draft | null>(null)
  const [test, setTest] = useState<TestResult | null>(null)
  const [models, setModels] = useState<Record<string, string[]>>({})
  const [busy, setBusy] = useState<string | null>(null)
  const formRef = useRef<HTMLDivElement>(null)
  const formKey = draft ? `${draft.provider.key}:${draft.saved?.name ?? 'new'}` : ''
  useEffect(() => { if (formKey) formRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' }) }, [formKey])

  useEffect(() => {
    load().catch(e => showToast(`Couldn't load connections: ${e.message}`, 'error'))
    settingsApi.ai().then(r => { setProviders(r.providers); setCurrent({ connection: r.connection, model: r.model }); setAnswers(r.answer_cache) })
      .catch(e => showToast(`Couldn't load AI settings: ${e.message}`, 'error'))
  }, [load, showToast])

  const aiConnections = useMemo(() => connections.filter(c => isAiConnector(c.type)), [connections])
  const spec = connectors.find(c => c.type === draft?.provider.connector)

  const loadModels = (name: string) => {
    if (models[name]) return
    connectionsApi.resources(name).then(r => setModels(m => ({ ...m, [name]: r.map(x => x.name) }))).catch(() => setModels(m => ({ ...m, [name]: [] })))
  }
  const defaultConnection = current.connection
  useEffect(() => { if (defaultConnection) loadModels(defaultConnection) }, [defaultConnection])  // loadModels skips names already loaded

  const startNew = (p: AiProvider) => {
    const c = connectors.find(x => x.type === p.connector)
    if (!c) return
    const name = freeConnectionName(p.key, connections.map(x => x.name))
    setDraft({ provider: p, name, values: Object.fromEntries(c.config.map(f => [f.id, f.default])), saved: null })
    setTest(null)
  }
  const edit = (conn: SavedConnection) => {
    const p = providers.find(x => x.connector === conn.type)
    const c = connectors.find(x => x.type === conn.type)
    if (!p || !c) return
    const values = Object.fromEntries(c.config.map(f => [f.id, conn.config[f.id] ?? f.default]))
    for (const [f, s] of Object.entries(conn.secrets)) values[f] = s.ref ?? ''  // keychain secrets stay empty = keep
    setDraft({ provider: p, name: conn.name, values, saved: conn })
    setTest(null)
  }

  const runTest = async () => {
    if (!draft) return
    setBusy('test')
    try {
      const res = await connectionsApi.test(draft.provider.connector, draft.values, draft.saved?.name)
      setTest(res)
      const listed = res.details.models
      if (Array.isArray(listed)) setModels(m => ({ ...m, [draft.name]: listed.map(String) }))
    } catch (e) { setTest({ ok: false, message: e instanceof Error ? e.message : String(e), details: {} }) }
    finally { setBusy(null) }
  }
  const runSave = async () => {
    if (!draft) return
    setBusy('save')
    try {
      const saved = await save(draft.name.trim(), draft.provider.connector, draft.values)
      showToast(`Saved ${saved.name}`, 'success')
      if (!current.connection) setCurrent(await settingsApi.setDefault({ connection: saved.name, model: String(saved.config.model ?? '') }))
      edit(saved)
    } catch (e) { showToast(e instanceof Error ? e.message : String(e), 'error') }
    finally { setBusy(null) }
  }
  const runDelete = async () => {
    if (!draft?.saved) return
    try {
      await remove(draft.saved.name)
      if (current.connection === draft.saved.name) setCurrent(await settingsApi.setDefault({ connection: '', model: '' }))
      setDraft(null)
      showToast('Connection deleted', 'success')
    } catch (e) { showToast(e instanceof Error ? e.message : String(e), 'error') }
  }
  const saveDefault = async (next: AiDefault) => {
    setCurrent(next)
    try { setCurrent(await settingsApi.setDefault(next)) } catch (e) { showToast(e instanceof Error ? e.message : String(e), 'error') }
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div style={muted}>
        Connect the language models Olympia can use: the LLM nodes and Oly, the workflow assistant. Keys are stored in your OS keychain,
        never in pipeline files. Data goes to a provider only when a node or Oly uses its connection; Ollama keeps everything on your machine.
      </div>

      <div style={card}>
        <div style={{ ...label, marginBottom: 8 }}>Default model <span style={{ fontWeight: 400, color: 'var(--text-muted)' }}>· Oly uses it; nodes can pick another</span></div>
        {aiConnections.length === 0 ? <div style={muted}>Connect a provider below first.</div> : (
          <div style={{ display: 'flex', gap: 8 }}>
            <select style={{ ...input, cursor: 'pointer', flex: 1 }} value={current.connection}
              onChange={e => { const c = aiConnections.find(x => x.name === e.target.value); saveDefault({ connection: e.target.value, model: String(c?.config.model ?? '') }) }}>
              <option value="">None</option>
              {aiConnections.map(c => <option key={c.name} value={c.name}>{c.name} · {c.label}</option>)}
            </select>
            <input style={{ ...input, flex: 1 }} list="olympia-default-models" placeholder="the connection's default model" value={current.model}
              disabled={!current.connection} onChange={e => setCurrent({ ...current, model: e.target.value })} onBlur={() => saveDefault(current)} />
            <datalist id="olympia-default-models">{(models[current.connection] ?? []).map(m => <option key={m} value={m} />)}</datalist>
          </div>
        )}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 8 }}>
        {providers.map(p => {
          const mine = aiConnections.filter(c => c.type === p.connector)
          return (
            <div key={p.key} style={{ ...card, display: 'flex', flexDirection: 'column', gap: 6, borderColor: draft?.provider.key === p.key ? 'var(--accent)' : 'var(--border)' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                <span style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--text)' }}>{p.label}</span>
                <button style={{ ...btn(), padding: '3px 8px', fontSize: 11 }} onClick={() => startNew(p)}>＋ Connect</button>
              </div>
              <div style={{ ...muted, fontSize: 10.5 }}>{p.description}</div>
              {mine.length > 0 && (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4 }}>
                  {mine.map(c => (
                    <button key={c.name} onClick={() => edit(c)} title="Edit" style={{ ...btn(), padding: '2px 8px', fontSize: 10.5, borderRadius: 99, borderColor: draft?.saved?.name === c.name ? 'var(--accent)' : 'var(--border)' }}>
                      <span style={{ color: 'var(--success)' }}>●</span> {c.name}{c.name === current.connection ? ' · default' : ''}
                    </button>
                  ))}
                </div>
              )}
            </div>
          )
        })}
      </div>
      {loaded && providers.length === 0 && <div style={muted}>Loading providers…</div>}

      {draft && spec && (
        <div ref={formRef} style={{ ...card, display: 'flex', flexDirection: 'column', gap: 12, borderColor: 'var(--accent)' }}>
          <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--text)' }}>{draft.saved ? `Edit ${draft.saved.name}` : `Connect ${draft.provider.label}`}</div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
            <label style={label}>Name</label>
            <input style={input} value={draft.name} disabled={!!draft.saved} onChange={e => setDraft({ ...draft, name: e.target.value })} />
            <div style={{ ...muted, fontSize: 10.5 }}>Nodes and Oly refer to the connection by this name.</div>
          </div>
          {spec.config.map(f => f.id === 'model' ? (
            <div key={f.id} style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              <label style={label}>{f.label}</label>
              <input style={input} list="olympia-draft-models" value={String(draft.values.model ?? '')} placeholder="model id"
                onChange={e => setDraft({ ...draft, values: { ...draft.values, model: e.target.value } })} />
              <datalist id="olympia-draft-models">{(models[draft.name] ?? []).map(m => <option key={m} value={m} />)}</datalist>
              {f.help && <div style={{ ...muted, fontSize: 10.5 }}>{f.help}</div>}
            </div>
          ) : (
            <FormField key={f.id} field={f} value={draft.values[f.id]}
              savedSecret={!!draft.saved?.secrets[f.id]?.set && !draft.saved?.secrets[f.id]?.ref}
              onChange={v => setDraft({ ...draft, values: { ...draft.values, [f.id]: v } })} />
          ))}
          {test && (
            <div style={{ fontSize: 12, padding: '8px 10px', borderRadius: 8, border: '1px solid', borderColor: test.ok ? 'var(--success)' : 'var(--error)', color: test.ok ? 'var(--success)' : 'var(--error)', wordBreak: 'break-word' }}>
              {test.ok ? '✓ ' : '✕ '}{test.message}
            </div>
          )}
          <div style={{ display: 'flex', gap: 8 }}>
            <button style={btn()} disabled={busy !== null} onClick={runTest}>{busy === 'test' ? 'Testing…' : 'Test connection'}</button>
            <button style={btn(true)} disabled={busy !== null || !draft.name.trim()} onClick={runSave}>{busy === 'save' ? 'Saving…' : 'Save'}</button>
            <button style={btn()} onClick={() => setDraft(null)}>Close</button>
            {draft.saved && <button style={{ ...btn(), marginLeft: 'auto', color: 'var(--error)' }} onClick={runDelete}>Delete</button>}
          </div>
        </div>
      )}

      {aiConnections.length > 0 && <TryIt connections={aiConnections} preferred={current.connection} />}

      {answers && (
        <div style={{ ...card, display: 'flex', alignItems: 'center', gap: 10 }}>
          <div style={{ flex: 1 }}>
            <div style={label}>Saved answers</div>
            <div style={{ ...muted, fontSize: 10.5 }}>
              {answers.entries.toLocaleString()} answer{answers.entries === 1 ? '' : 's'} ({answers.size_kb.toLocaleString()} KB) the LLM nodes reuse, so rows they've
              seen cost no tokens. Stored on this machine only; they include your prompts and data.
            </div>
          </div>
          <button style={btn()} disabled={answers.entries === 0} onClick={async () => {
            try { setAnswers(await settingsApi.clearAnswers()); showToast('Saved answers cleared', 'success') }
            catch (e) { showToast(e instanceof Error ? e.message : String(e), 'error') }
          }}>Clear</button>
        </div>
      )}
    </div>
  )
}

function TryIt({ connections, preferred }: { connections: SavedConnection[]; preferred: string }) {
  const [connection, setConnection] = useState(preferred || connections[0]?.name || '')
  const [prompt, setPrompt] = useState('Say hello in five words.')
  const [result, setResult] = useState<AiTryResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  useEffect(() => { if (preferred) setConnection(preferred) }, [preferred])

  const send = async () => {
    setBusy(true); setError(null); setResult(null)
    try { setResult(await settingsApi.tryPrompt(connection, prompt)) }
    catch (e) { setError(e instanceof Error ? e.message : String(e)) }
    finally { setBusy(false) }
  }
  return (
    <div style={{ ...card, display: 'flex', flexDirection: 'column', gap: 8 }}>
      <div style={label}>Try it <span style={{ fontWeight: 400, color: 'var(--text-muted)' }}>· sends this prompt to the provider</span></div>
      <div style={{ display: 'flex', gap: 8 }}>
        <select style={{ ...input, cursor: 'pointer', width: 200 }} value={connection} onChange={e => setConnection(e.target.value)}>
          {connections.map(c => <option key={c.name} value={c.name}>{c.name}</option>)}
        </select>
        <input style={input} value={prompt} onChange={e => setPrompt(e.target.value)} onKeyDown={e => { if (e.key === 'Enter' && !busy) send() }} />
        <button style={btn(true)} disabled={busy || !prompt.trim() || !connection} onClick={send}>{busy ? 'Sending…' : 'Send'}</button>
      </div>
      {result && (
        <div style={{ fontSize: 12, color: 'var(--text)', whiteSpace: 'pre-wrap', lineHeight: 1.6 }}>
          {result.text}
          <div style={{ ...muted, fontSize: 10.5, marginTop: 4 }}>
            {result.model} · {result.seconds} s{result.input_tokens != null ? ` · ${result.input_tokens} in / ${result.output_tokens ?? '?'} out tokens` : ''}
          </div>
        </div>
      )}
      {error && <div style={{ fontSize: 12, color: 'var(--error)', wordBreak: 'break-word' }}>{error}</div>}
    </div>
  )
}
