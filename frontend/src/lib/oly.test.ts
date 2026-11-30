import { describe, expect, it } from 'vitest'
import { applyProposal, summarize } from './oly'
import type { PipelineEdge, PipelineNode } from '../store/pipelineStore'
import type { PipelineDiff } from './diff'

const node = (id: string, type: string, x: number, y: number, config: Record<string, unknown> = {}): PipelineNode =>
  ({ id, type, position: { x, y }, config, status: 'success', policy: { timeout_s: 60 } })
const ids = () => { let i = 200; return () => `n_${++i}` }
const ports = () => 2

describe('applyProposal', () => {
  const nodes = [node('n1', 'csv_loader', 60, 80, { path: 'a.csv' }), node('n2', 'imputer', 340, 80, { strategy: 'mean' })]
  const edges: PipelineEdge[] = [{ id: 'e_keep', source: 'n1', target: 'n2', sourcePort: 0, targetPort: 0 }]

  it('keeps existing nodes in place and gives new ones fresh ids beside their neighbours', () => {
    const res = applyProposal(nodes, edges, {
      nodes: [{ id: 'n1', type: 'csv_loader', config: { path: 'a.csv' } }, { id: 'n2', type: 'imputer', config: { strategy: 'median' } },
              { id: 'new1', type: 'scaler', config: {} }, { id: 'new2', type: 'train_test', config: {} }],
      edges: [{ source: 'n1', target: 'n2', source_port: 0, target_port: 0 }, { source: 'n2', target: 'new1', source_port: 0, target_port: 0 },
              { source: 'new1', target: 'new2', source_port: 0, target_port: 0 }],
    }, ids(), ports)
    expect(res.idMap).toEqual({ n1: 'n1', n2: 'n2', new1: 'n_201', new2: 'n_202' })
    const byId = Object.fromEntries(res.nodes.map(n => [n.id, n]))
    expect(byId.n2.position).toEqual({ x: 340, y: 80 })                       // never moved
    expect(byId.n2.config).toEqual({ strategy: 'median' })                   // only config changes
    expect(byId.n2.status).toBe('success'); expect(byId.n2.policy).toEqual({ timeout_s: 60 })
    expect(byId.n_201.position).toEqual({ x: 620, y: 80 })                   // right of its upstream neighbour
    expect(byId.n_202.position).toEqual({ x: 900, y: 80 })                   // the chain flows on
    expect(res.edges[0].id).toBe('e_keep')                                   // unchanged connection keeps its id
    expect(res.edges[2]).toMatchObject({ source: 'n_201', target: 'n_202' })
  })

  it('removes left-out nodes and never stacks a new node on top of another', () => {
    const res = applyProposal(nodes, edges, {
      nodes: [{ id: 'n1', type: 'csv_loader', config: {} }, { id: 'a', type: 'scaler', config: {} }, { id: 'b', type: 'scaler', config: {} }],
      edges: [{ source: 'n1', target: 'a', source_port: 0, target_port: 0 }, { source: 'n1', target: 'b', source_port: 0, target_port: 0 }],
    }, ids(), ports)
    expect(res.nodes.map(n => n.id)).toEqual(['n1', 'n_201', 'n_202'])
    const [a, b] = res.nodes.slice(1).map(n => n.position)
    expect(a.x).toBe(b.x)
    expect(Math.abs(a.y - b.y)).toBeGreaterThanOrEqual(120)                  // siblings stacked, not overlapping
  })

  it('lays out a brand-new workflow automatically', () => {
    const res = applyProposal([], [], {
      nodes: [{ id: 'x', type: 'csv_loader', config: {} }, { id: 'y', type: 'imputer', config: {} }],
      edges: [{ source: 'x', target: 'y', source_port: 0, target_port: 0 }],
    }, ids(), ports)
    const [x, y] = res.nodes
    expect(y.position.x).toBeGreaterThan(x.position.x)
  })
})

describe('summarize', () => {
  it('turns a diff into readable lines', () => {
    const diff: PipelineDiff = {
      added: [{ id: 'n_5', type: 'rf', label: 'Random Forest', changes: [] }], removed: [{ id: 'n3', type: 'scaler', label: 'Scaler', changes: [] }],
      changed: [{ id: 'n2', type: 'imputer', label: 'Missing Value Imputer', changes: [{ field: 'strategy', label: 'Strategy', before: 'mean', after: 'median' }] }],
      moved: [], edgesAdded: [{ key: 'k', source: 'a', target: 'b', sourcePort: 0, targetPort: 0 }], edgesRemoved: [], pipeline: [], empty: false,
    }
    expect(summarize(diff)).toEqual([
      'Added Random Forest (n_5)', 'Removed Scaler (n3)', 'Missing Value Imputer (n2): Strategy mean → median', '1 new connection',
    ])
  })
})
