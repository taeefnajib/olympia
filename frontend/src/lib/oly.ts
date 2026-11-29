// Oly, the workflow assistant: the API client and the pure logic that turns a checked proposal from the backend
// into canvas nodes and edges (as one undo step), and a diff into readable change lines.
import { autoLayout, nodeSize } from './layout'
import { showValue, type PipelineDiff } from './diff'
import type { PipelineEdge, PipelineNode } from '../store/pipelineStore'

export interface OlyProposal {
  nodes: { id: string; type: string; config: Record<string, unknown> }[]
  edges: { source: string; target: string; source_port: number; target_port: number }[]
}

export interface OlyResponse {
  reply: string
  workflow: OlyProposal | null
  warnings: string[]
  model: string
  connection: string
  input_tokens: number
  output_tokens: number
  attempts: number
}

export interface OlyTurn { role: 'user' | 'assistant'; content: string }

export async function olyChat(messages: OlyTurn[], spec: unknown): Promise<OlyResponse> {
  const res = await fetch('/api/oly/chat', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ messages, spec }),
  })
  const body = await res.json().catch(() => ({}))
  if (!res.ok) {
    const detail = body?.detail
    const err = new Error(typeof detail === 'string' ? detail : detail?.detail ?? `Oly couldn't answer (${res.status})`)
    ;(err as Error & { code?: string }).code = detail?.code
    throw err
  }
  return body as OlyResponse
}

const GAP_X = 280
const STEP_Y = 140
const GRID = 20
const snap = (v: number) => Math.round(v / GRID) * GRID

/**
 * The canvas after Oly's change. Existing nodes keep their id, position, run status and execution policy (only
 * their config can change); nodes the proposal leaves out are removed. New nodes get fresh ids (`newId`: ids are
 * client-side and never reused) and a place next to their neighbours that overlaps nothing; only a brand-new
 * workflow (nothing kept) is laid out automatically. Unchanged connections keep their edge ids.
 */
export function applyProposal(
  nodes: PipelineNode[], edges: PipelineEdge[], proposal: OlyProposal,
  newId: () => string, ports: (type: string, config: Record<string, unknown>) => number,
): { nodes: PipelineNode[]; edges: PipelineEdge[]; idMap: Record<string, string> } {
  const existing = new Map(nodes.map(n => [n.id, n]))
  const idMap: Record<string, string> = {}
  for (const p of proposal.nodes) idMap[p.id] = existing.has(p.id) ? p.id : newId()

  const out: PipelineNode[] = proposal.nodes.map(p => {
    const old = existing.get(p.id)
    return old ? { ...old, config: p.config } : { id: idMap[p.id], type: p.type, config: p.config, status: 'idle', position: { x: 0, y: 0 } }
  })
  const oldEdgeIds = new Map(edges.map(e => [`${e.source}:${e.sourcePort}>${e.target}:${e.targetPort}`, e.id]))
  const outEdges: PipelineEdge[] = proposal.edges.map(e => {
    const source = idMap[e.source], target = idMap[e.target]
    const key = `${source}:${e.source_port}>${target}:${e.target_port}`
    return { id: oldEdgeIds.get(key) ?? `e_${source}_${e.source_port}_${target}_${e.target_port}`, source, target, sourcePort: e.source_port, targetPort: e.target_port }
  })

  const fresh = out.filter(n => !existing.has(n.id))
  if (fresh.length === 0) return { nodes: out, edges: outEdges, idMap }
  if (fresh.length === out.length) {  // a new workflow: nothing the user placed, so lay it all out
    const pos = autoLayout(out.map(n => ({ id: n.id, ports: ports(n.type, n.config) })), outEdges)
    return { nodes: out.map(n => ({ ...n, position: pos[n.id] ?? n.position })), edges: outEdges, idMap }
  }

  const placed = new Map(out.filter(n => existing.has(n.id)).map(n => [n.id, n]))
  const size = (n: PipelineNode) => nodeSize(ports(n.type, n.config))
  const overlaps = (n: PipelineNode, x: number, y: number) => [...placed.values()].some(o => {
    const a = size(n), b = size(o)
    return x < o.position.x + b.width + 40 && o.position.x < x + a.width + 40 && y < o.position.y + b.height + 20 && o.position.y < y + a.height + 20
  })
  const right = Math.max(...[...placed.values()].map(n => n.position.x))
  const top = Math.min(...[...placed.values()].map(n => n.position.y))
  // upstream first, so a chain of new nodes flows left to right from its existing neighbour
  const pending = [...fresh]
  while (pending.length) {
    const i = Math.max(0, pending.findIndex(n => outEdges.every(e => e.target !== n.id || placed.has(e.source) || !pending.some(p => p.id === e.source))))
    const n = pending.splice(i, 1)[0]
    const ups = outEdges.filter(e => e.target === n.id && placed.has(e.source)).map(e => placed.get(e.source)!)
    const downs = outEdges.filter(e => e.source === n.id && placed.has(e.target)).map(e => placed.get(e.target)!)
    let x: number, y: number
    if (ups.length) { x = Math.max(...ups.map(u => u.position.x)) + GAP_X; y = ups[0].position.y }
    else if (downs.length) { x = Math.min(...downs.map(d => d.position.x)) - GAP_X; y = downs[0].position.y }
    else { x = right + GAP_X; y = top }
    x = snap(x); y = snap(y)
    for (let k = 0; k < 50 && overlaps(n, x, y); k++) y += STEP_Y
    n.position = { x, y }
    placed.set(n.id, n)
  }
  return { nodes: out, edges: outEdges, idMap }
}

/** A diff as short lines for the chat ("Added Random Forest (n_105)", "Random Forest: Estimators 100 → 300"). */
export function summarize(diff: PipelineDiff): string[] {
  const lines: string[] = []
  for (const n of diff.added) lines.push(`Added ${n.label} (${n.id})`)
  for (const n of diff.removed) lines.push(`Removed ${n.label} (${n.id})`)
  for (const n of diff.changed) {
    lines.push(`${n.label} (${n.id}): ` + n.changes.map(c => `${c.label} ${showValue(c.before)} → ${showValue(c.after)}`).join(', '))
  }
  const connected = diff.edgesAdded.length, disconnected = diff.edgesRemoved.length
  if (connected) lines.push(`${connected} new connection${connected === 1 ? '' : 's'}`)
  if (disconnected) lines.push(`${disconnected} connection${disconnected === 1 ? '' : 's'} removed`)
  return lines
}
