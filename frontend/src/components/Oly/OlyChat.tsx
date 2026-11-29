import { useEffect, useRef, useState } from 'react'
import { AnimatePresence, motion } from 'framer-motion'
import { Sparkles, X, Undo2, Settings as SettingsIcon } from 'lucide-react'
import { useOlyStore, type OlyMessage } from '../../store/olyStore'
import { nextNodeId, usePipelineStore } from '../../store/pipelineStore'
import { useUiStore } from '../../store/uiStore'
import { applyProposal, olyChat, summarize } from '../../lib/oly'
import { diffSpecs } from '../../lib/diff'
import { nodePorts } from '../../lib/subflow'
import type { PipelineSpec } from '../../types/pipeline'

const SUGGESTIONS = [
  'Build a classifier from data.csv with a train/test split and metrics',
  'Add a scaler before the model',
  'Try LightGBM instead of the random forest',
  'Explain what this workflow does',
]

/** The ✨ button on the canvas: opens Oly. */
export function OlyButton() {
  const setOpen = useOlyStore(s => s.setOpen)
  return (
    <motion.button
      whileHover={{ scale: 1.06 }} whileTap={{ scale: 0.95 }}
      onClick={() => setOpen(true)} aria-label="Ask Oly" title="Oly, the workflow assistant: build or change the workflow by asking"
      style={{
        position: 'absolute', right: 24, bottom: 172, zIndex: 20, width: 52, height: 52, borderRadius: '50%', cursor: 'pointer',
        border: '1px solid var(--border2)', background: 'linear-gradient(135deg, var(--accent), var(--cat-llm))', color: 'white',
        display: 'flex', alignItems: 'center', justifyContent: 'center', boxShadow: '0 6px 24px var(--accent-glow)',
      }}>
      <Sparkles size={22} strokeWidth={1.9} />
    </motion.button>
  )
}

/** The Oly chat, above everything with the app blurred behind it. Each change is applied as one undo step. */
export function OlyChat() {
  const { open, busy, messages, setOpen, setBusy, add, markUndone, clear } = useOlyStore()
  const { setShowSettingsModal } = useUiStore()
  const [text, setText] = useState('')
  const listRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const current = usePipelineStore(s => s.nodes)

  useEffect(() => { if (open) inputRef.current?.focus() }, [open])
  useEffect(() => { listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: 'smooth' }) }, [messages.length, busy])
  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, setOpen])

  const send = async (prompt: string) => {
    const content = prompt.trim()
    if (!content || busy) return
    setText('')
    add({ role: 'user', content })
    setBusy(true)
    const store = usePipelineStore.getState()
    const before = store.toPipelineSpec()
    const history = [...useOlyStore.getState().messages].filter(m => !m.error).map(m => ({ role: m.role, content: m.content }))
    try {
      const res = await olyChat(history, before)
      const meta = `${res.model} · ${(res.input_tokens + res.output_tokens).toLocaleString()} tokens${res.attempts > 1 ? ` · ${res.attempts} tries` : ''}`
      if (!res.workflow) { add({ role: 'assistant', content: res.reply, meta }); return }
      const latest = usePipelineStore.getState()
      const ports = (type: string, config: Record<string, unknown>) => { const p = nodePorts(type, config); return Math.max(p.inputs.length, p.outputs.length) }
      const next = applyProposal(latest.nodes, latest.edges, res.workflow, nextNodeId, ports)
      const after: PipelineSpec = {
        ...before,
        nodes: next.nodes.map(n => ({ id: n.id, type: n.type, position: n.position, config: n.config })),
        edges: next.edges.map(e => ({ id: e.id, source: e.source, target: e.target, source_port: e.sourcePort, target_port: e.targetPort })),
      }
      const changes = summarize(diffSpecs(before, after))
      if (changes.length === 0) { add({ role: 'assistant', content: res.reply, meta, warnings: res.warnings }); return }
      latest.replaceGraph(next.nodes, next.edges)
      add({ role: 'assistant', content: res.reply, meta, changes, warnings: res.warnings, applied: usePipelineStore.getState().nodes })
    } catch (e) {
      const code = (e as Error & { code?: string }).code
      add({ role: 'assistant', content: e instanceof Error ? e.message : String(e), error: true, meta: code === 'OLY_NOT_READY' ? 'settings' : undefined })
    } finally {
      setBusy(false)
    }
  }

  const undo = (index: number) => {
    usePipelineStore.getState().undo()
    markUndone(index)
  }

  return (
    <AnimatePresence>
      {open && (
        <motion.div key="oly" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }} transition={{ duration: 0.15 }}
          onClick={() => setOpen(false)}
          style={{ position: 'fixed', inset: 0, zIndex: 1100, background: 'rgba(0,0,0,0.35)', backdropFilter: 'blur(8px)', WebkitBackdropFilter: 'blur(8px)',
                   display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
          <motion.div role="dialog" aria-label="Oly" initial={{ opacity: 0, y: 14, scale: 0.98 }} animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 10, scale: 0.98 }} transition={{ duration: 0.18 }} onClick={e => e.stopPropagation()}
            style={{ width: 'min(700px, 92vw)', height: 'min(640px, 82vh)', display: 'flex', flexDirection: 'column', background: 'var(--panel)',
                     border: '1px solid var(--border)', borderRadius: 16, boxShadow: 'var(--shadow-lg)', overflow: 'hidden' }}>
            <div style={{ padding: '14px 18px', borderBottom: '1px solid var(--border)', display: 'flex', alignItems: 'center', gap: 10 }}>
              <div style={{ width: 30, height: 30, borderRadius: '50%', background: 'linear-gradient(135deg, var(--accent), var(--cat-llm))', color: 'white', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <Sparkles size={16} />
              </div>
              <div style={{ flex: 1 }}>
                <div style={{ fontSize: 14, fontWeight: 700, color: 'var(--text)' }}>Oly</div>
                <div style={{ fontSize: 10.5, color: 'var(--text-muted)' }}>Builds and changes your workflow. Sees the workflow, never your data.</div>
              </div>
              {messages.length > 0 && <button onClick={clear} disabled={busy} style={ghost}>New chat</button>}
              <button onClick={() => setOpen(false)} aria-label="Close" style={{ ...ghost, padding: 6, lineHeight: 0 }}><X size={16} /></button>
            </div>

            <div ref={listRef} style={{ flex: 1, overflowY: 'auto', padding: 18, display: 'flex', flexDirection: 'column', gap: 12 }}>
              {messages.length === 0 && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <div style={{ fontSize: 13, color: 'var(--text)', lineHeight: 1.6 }}>
                    Hi, I'm Oly. Describe a workflow and I'll build it on the canvas, or ask me to change the one you have.
                    Every change is one step you can undo.
                  </div>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                    {SUGGESTIONS.map(s => <button key={s} onClick={() => send(s)} style={{ ...ghost, borderRadius: 99, fontSize: 11.5 }}>{s}</button>)}
                  </div>
                </div>
              )}
              {messages.map((m, i) => <Bubble key={i} message={m} canUndo={!!m.applied && !m.undone && m.applied === current} onUndo={() => undo(i)}
                onSettings={() => { setOpen(false); setShowSettingsModal(true) }} />)}
              {busy && <div style={{ fontSize: 12, color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: 6 }}><Sparkles size={13} className="status-running" /> Thinking…</div>}
            </div>

            <div style={{ padding: 12, borderTop: '1px solid var(--border)', display: 'flex', gap: 8, alignItems: 'flex-end' }}>
              <textarea ref={inputRef} value={text} rows={2} disabled={busy} placeholder="Ask Oly to build or change the workflow…  (Enter to send, Shift+Enter for a new line)"
                onChange={e => setText(e.target.value)}
                onKeyDown={e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(text) } }}
                style={{ flex: 1, resize: 'none', background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 10, color: 'var(--text)',
                         fontSize: 13, padding: '9px 12px', outline: 'none', fontFamily: 'var(--font)', lineHeight: 1.5 }} />
              <button onClick={() => send(text)} disabled={busy || !text.trim()}
                style={{ padding: '9px 16px', borderRadius: 10, border: 'none', background: 'var(--accent)', color: 'white', fontWeight: 600, fontSize: 13,
                         cursor: busy || !text.trim() ? 'default' : 'pointer', opacity: busy || !text.trim() ? 0.5 : 1, fontFamily: 'var(--font)' }}>Send</button>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  )
}

const ghost: React.CSSProperties = {
  background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 7, color: 'var(--text-dim)', cursor: 'pointer',
  fontSize: 11.5, padding: '5px 10px', fontFamily: 'var(--font)',
}

function Bubble({ message: m, canUndo, onUndo, onSettings }: { message: OlyMessage; canUndo: boolean; onUndo: () => void; onSettings: () => void }) {
  const mine = m.role === 'user'
  return (
    <div style={{ alignSelf: mine ? 'flex-end' : 'flex-start', maxWidth: '86%', display: 'flex', flexDirection: 'column', gap: 6 }}>
      <div style={{
        padding: '9px 13px', borderRadius: 12, fontSize: 13, lineHeight: 1.6, whiteSpace: 'pre-wrap', wordBreak: 'break-word',
        background: mine ? 'var(--accent)' : 'var(--card)', color: mine ? 'white' : m.error ? 'var(--error)' : 'var(--text)',
        border: mine ? 'none' : `1px solid ${m.error ? 'var(--error)' : 'var(--border)'}`,
      }}>
        {m.content}
        {m.error && m.meta === 'settings' && (
          <div style={{ marginTop: 8 }}><button onClick={onSettings} style={{ ...ghost, display: 'inline-flex', alignItems: 'center', gap: 6 }}><SettingsIcon size={13} /> Open Settings → AI models</button></div>
        )}
      </div>
      {m.changes && m.changes.length > 0 && (
        <div style={{ border: '1px solid var(--border)', borderRadius: 10, padding: '8px 12px', background: 'var(--card2)', fontSize: 11.5, color: 'var(--text-dim)', lineHeight: 1.7, opacity: m.undone ? 0.55 : 1 }}>
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 2 }}>
            <span style={{ fontWeight: 600, color: 'var(--text)' }}>{m.undone ? 'Undone' : 'Changed on the canvas'}</span>
            {canUndo && <button onClick={onUndo} style={{ ...ghost, display: 'inline-flex', alignItems: 'center', gap: 5, padding: '3px 8px' }}><Undo2 size={12} /> Undo</button>}
          </div>
          {m.changes.map((c, i) => <div key={i}>• {c}</div>)}
          {m.warnings?.map((w, i) => <div key={`w${i}`} style={{ color: 'var(--warning)' }}>⚠ {w}</div>)}
        </div>
      )}
      {m.meta && m.meta !== 'settings' && <div style={{ fontSize: 10, color: 'var(--text-muted)', alignSelf: mine ? 'flex-end' : 'flex-start' }}>{m.meta}</div>}
    </div>
  )
}
