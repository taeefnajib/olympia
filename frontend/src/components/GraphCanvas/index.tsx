import { useCallback, useEffect, useMemo, useRef } from 'react'
import {
  ReactFlow, Background, Controls, ControlButton, MiniMap,
  type Connection, type Edge, type Node,
  type NodeChange, type EdgeChange,
  useNodesState, useEdgesState, useReactFlow,
  BackgroundVariant,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { nodeTypes } from '../../nodes'
import { nextNodeId, usePipelineStore, type PipelineNode, type PipelineEdge } from '../../store/pipelineStore'
import { useExecutionStore } from '../../store/executionStore'
import { useUiStore } from '../../store/uiStore'
import { NODE_REGISTRY, CATEGORY_META } from '../../registry/nodeRegistry'
import { portsCompatible } from '../../lib/validation'
import { isSubflow, nodePorts, withFreshIds, type SubflowConfig } from '../../lib/subflow'
import { autoLayout } from '../../lib/layout'
import { Group, Network } from 'lucide-react'
import { OlyButton } from '../Oly/OlyChat'

function toRfNode(n: PipelineNode): Node {
  return {
    id: n.id,
    type: isSubflow(n.type) ? 'olympia_subflow' : 'olympia_node',
    position: n.position,
    data: { nodeType: n.type, config: n.config },
  }
}

function toRfEdge(e: PipelineEdge): Edge {
  return {
    id: e.id,
    source: e.source,
    target: e.target,
    sourceHandle: `output-${e.sourcePort}`,
    targetHandle: `input-${e.targetPort}`,
    style: { stroke: 'var(--text-muted)', strokeWidth: 1.5 },
  }
}

export function GraphCanvas() {
  const storeNodes = usePipelineStore(s => s.nodes)
  const storeEdges = usePipelineStore(s => s.edges)
  const moveNode = usePipelineStore(s => s.moveNode)
  const removeNode = usePipelineStore(s => s.removeNode)
  const removeEdge = usePipelineStore(s => s.removeEdge)
  const addEdge = usePipelineStore(s => s.addEdge)
  const addNode = usePipelineStore(s => s.addNode)
  const setSelectedNode = usePipelineStore(s => s.setSelectedNode)
  const setSelectedEdge = usePipelineStore(s => s.setSelectedEdge)
  const selectedEdgeId = usePipelineStore(s => s.selectedEdgeId)

  const fitViewGeneration = usePipelineStore(s => s.fitViewGeneration)
  const execStatus = useExecutionStore(s => s.status)
  const showToast = useUiStore(s => s.showToast)
  const { screenToFlowPosition, fitView } = useReactFlow()
  const applyLayout = usePipelineStore(s => s.applyLayout)
  const groupNodes = usePipelineStore(s => s.groupNodes)
  const diffMarks = useUiStore(s => s.diffMarks)
  const setDiffMarks = useUiStore(s => s.setDiffMarks)
  const tidyToast = useUiStore(s => s.showToast)
  // Tidy layout: an explicit, undoable command (auto-layout never moves nodes on its own).
  const tidy = useCallback(() => {
    const { nodes, edges } = usePipelineStore.getState()
    if (nodes.length === 0) return
    const ports = (n: PipelineNode) => { const p = nodePorts(n.type, n.config); return Math.max(p.inputs.length, p.outputs.length, 1) + (isSubflow(n.type) ? 1 : 0) }
    applyLayout(autoLayout(nodes.map(n => ({ id: n.id, ports: ports(n) })), edges))
    tidyToast('Arranged the nodes. Ctrl+Z to undo', 'info')
  }, [applyLayout, tidyToast])

  // Group the canvas selection (Shift-click or drag a box) into one subflow node.
  const groupSelected = useCallback(() => {
    const ids = rfNodesRef.current.filter(n => n.selected).map(n => n.id)
    const error = groupNodes(ids)
    if (error) tidyToast(error, 'warn')
    else tidyToast(`Grouped ${ids.length} nodes into a subflow. Ctrl+Z to undo`, 'info')
  }, [groupNodes, tidyToast])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = e.target as HTMLElement
      if (el.closest('input, textarea, select, [contenteditable="true"], .cm-editor')) return
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'g') { e.preventDefault(); groupSelected() }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [groupSelected])

  const [rfNodes, setRfNodes, onNodesChangeBase] = useNodesState<Node>(storeNodes.map(toRfNode))
  const rfNodesRef = useRef(rfNodes)  // the canvas selection lives in React Flow's state
  rfNodesRef.current = rfNodes
  const [rfEdges, setRfEdges, onEdgesChangeBase] = useEdgesState<Edge>(storeEdges.map(toRfEdge))

  const lastSyncedNodes = useRef<PipelineNode[]>(storeNodes)
  const lastSyncedEdges = useRef<PipelineEdge[]>(storeEdges)

  useEffect(() => {
    if (storeNodes === lastSyncedNodes.current) return
    const prev = lastSyncedNodes.current
    lastSyncedNodes.current = storeNodes

    const prevMap = new Map(prev.map(n => [n.id, n]))
    const currIds = new Set(storeNodes.map(n => n.id))
    const added = storeNodes.filter(n => !prevMap.has(n.id))
    const anyRemoved = prev.some(n => !currIds.has(n.id))
    const anyChanged = storeNodes.some(n => {
      const p = prevMap.get(n.id)
      return p && (p.type !== n.type || p.config !== n.config)
    })

    if (!anyRemoved && !anyChanged && added.length > 0) {
      // Pure addition: append only the new nodes so React Flow doesn't treat
      // the whole set as re-initialized (which would re-trigger fitView and
      // shift the viewport, causing subsequent drops to land at wrong positions).
      setRfNodes(existing => [...existing, ...added.map(toRfNode)])
      return
    }

    if (anyRemoved || anyChanged || added.length > 0) {
      setRfNodes(storeNodes.map(toRfNode))
      return
    }

    // Positions changed in the store (Tidy layout, undo/redo): move just those nodes. After an ordinary drag the
    // canvas already shows the stored position, so nothing changes.
    const target = new Map(storeNodes.map(n => [n.id, n.position]))
    setRfNodes(existing => {
      let moved = false
      const next = existing.map(n => {
        const p = target.get(n.id)
        if (p && (p.x !== n.position.x || p.y !== n.position.y)) { moved = true; return { ...n, position: p } }
        return n
      })
      return moved ? next : existing
    })
  }, [storeNodes, setRfNodes])

  useEffect(() => {
    if (storeEdges === lastSyncedEdges.current) return
    const prev = lastSyncedEdges.current
    lastSyncedEdges.current = storeEdges

    const idsChanged =
      storeEdges.length !== prev.length ||
      storeEdges.some((e, i) => e.id !== prev[i]?.id)
    if (idsChanged) {
      setRfEdges(storeEdges.map(toRfEdge))
    }
  }, [storeEdges, setRfEdges])

  // Fit the viewport to all nodes after a pipeline load (not after individual drops).
  // Using a small delay so nodes have time to render with measured dimensions before
  // fitView calculates bounds.
  useEffect(() => {
    if (fitViewGeneration === 0) return
    const timer = setTimeout(() => fitView({ padding: 0.2 }), 100)
    return () => clearTimeout(timer)
  }, [fitViewGeneration, fitView])

  // Handle React Flow's internal change events
  const onNodesChange = useCallback((changes: NodeChange[]) => {
    onNodesChangeBase(changes)
    for (const c of changes) {
      // Persist position only on drag end (not during the drag)
      if (c.type === 'position' && c.position && c.dragging === false) {
        moveNode(c.id, c.position)
      } else if (c.type === 'remove') {
        removeNode(c.id)
      }
    }
  }, [onNodesChangeBase, moveNode, removeNode])

  const onEdgesChange = useCallback((changes: EdgeChange[]) => {
    onEdgesChangeBase(changes)
    for (const c of changes) {
      if (c.type === 'remove') removeEdge(c.id)
    }
  }, [onEdgesChangeBase, removeEdge])

  const onConnect = useCallback((conn: Connection) => {
    if (!conn.source || !conn.target) return
    const srcNode = storeNodes.find(n => n.id === conn.source)
    const tgtNode = storeNodes.find(n => n.id === conn.target)
    if (!srcNode || !tgtNode) return

    const srcPortIdx = conn.sourceHandle ? parseInt(conn.sourceHandle.replace('output-', ''), 10) : 0
    const tgtPortIdx = conn.targetHandle ? parseInt(conn.targetHandle.replace('input-', ''), 10) : 0

    const srcPort = nodePorts(srcNode.type, srcNode.config).outputs[srcPortIdx]
    const tgtPort = nodePorts(tgtNode.type, tgtNode.config).inputs[tgtPortIdx]
    if (!srcPort || !tgtPort || !portsCompatible(srcPort.type, tgtPort.type)) {
      showToast(`Incompatible ports: "${srcPort?.type}" → "${tgtPort?.type}"`, 'error')
      return
    }

    addEdge({
      id: `e_${Date.now()}`,
      source: conn.source,
      target: conn.target,
      sourcePort: srcPortIdx,
      targetPort: tgtPortIdx,
    })
  }, [storeNodes, addEdge, showToast])

  const onDrop = useCallback((e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault()
    const saved = e.dataTransfer.getData('application/olympia-subflow')
    if (saved) {  // a subflow from the library: fresh inner ids, so ungrouping it never collides
      const pos = screenToFlowPosition({ x: e.clientX, y: e.clientY }, { snapToGrid: false })
      const config = withFreshIds(JSON.parse(saved) as SubflowConfig, nextNodeId)
      addNode('subflow', { x: Math.round(pos.x / 20) * 20, y: Math.round(pos.y / 20) * 20 }, config as unknown as Record<string, unknown>)
      return
    }
    const type = e.dataTransfer.getData('application/olympia-node')
    if (!type) return
    // screenToFlowPosition converts absolute client coords → flow coords,
    // accounting for the current zoom level and pan offset.
    // snapToGrid: false so we do the snap ourselves below.
    const pos = screenToFlowPosition({ x: e.clientX, y: e.clientY }, { snapToGrid: false })
    addNode(type, {
      x: Math.round(pos.x / 20) * 20,
      y: Math.round(pos.y / 20) * 20,
    })
  }, [addNode, screenToFlowPosition])

  const onNodeClick = useCallback((_: React.MouseEvent, node: Node) => {
    setSelectedNode(node.id)
  }, [setSelectedNode])

  const onEdgeClick = useCallback((_: React.MouseEvent, edge: Edge) => {
    setSelectedEdge(edge.id)
  }, [setSelectedEdge])

  const onPaneClick = useCallback(() => {
    setSelectedNode(null)
    setSelectedEdge(null)
  }, [setSelectedNode, setSelectedEdge])

  const nodeColor = useCallback((node: Node) => {
    if (isSubflow(node.data?.nodeType as string)) return 'var(--cat-subflow)'
    const spec = NODE_REGISTRY[node.data?.nodeType as string]
    if (!spec) return '#888'
    return CATEGORY_META[spec.category]?.color ?? '#888'
  }, [])

  const displayedEdges = useMemo(
    () => rfEdges.map(e => ({
      ...e,
      animated: execStatus === 'running',
      style: {
        stroke: e.id === selectedEdgeId ? 'var(--accent)' : 'var(--text-muted)',
        strokeWidth: e.id === selectedEdgeId ? 2.5 : 1.5,
      },
    })),
    [rfEdges, execStatus, selectedEdgeId],
  )

  return (
    <div style={{ flex: 1, height: '100%', minWidth: 0, position: 'relative' }} className="canvas-grid-dark">
      {diffMarks && <DiffBanner marks={diffMarks} onClear={() => setDiffMarks(null)} />}
      <ReactFlow
        nodes={rfNodes}
        edges={displayedEdges}
        nodeTypes={nodeTypes}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        onNodeClick={onNodeClick}
        onEdgeClick={onEdgeClick}
        onPaneClick={onPaneClick}
        onDrop={onDrop}
        onDragOver={e => e.preventDefault()}
        deleteKeyCode={null}
        connectOnClick={false}
        snapToGrid
        snapGrid={[20, 20]}
        defaultEdgeOptions={{ animated: false, style: { stroke: 'var(--text-muted)', strokeWidth: 1.5 } }}
        style={{ background: 'transparent' }}
      >
        <Background variant={BackgroundVariant.Dots} gap={20} size={1.5} color="var(--border)" />
        <Controls>
          <ControlButton onClick={tidy} title="Tidy layout: arrange nodes left to right (Ctrl+Z undoes it)" aria-label="Tidy layout">
            <Network size={14} />
          </ControlButton>
          <ControlButton onClick={groupSelected} title="Group the selected nodes into a subflow (Ctrl+G)" aria-label="Group into subflow">
            <Group size={14} />
          </ControlButton>
        </Controls>
        <MiniMap
          nodeColor={nodeColor}
          style={{ background: 'var(--panel)', border: '1px solid var(--border)', borderRadius: 8 }}
        />
      </ReactFlow>
      <OlyButton />
    </div>
  )
}


/** Shown while a comparison is marked on the canvas: what it's against, the counts, and Clear. */
function DiffBanner({ marks, onClear }: { marks: { against: string; marks: Record<string, 'added' | 'changed'>; removed: number }; onClear: () => void }) {
  const values = Object.values(marks.marks)
  const added = values.filter(v => v === 'added').length, changed = values.length - added
  return (
    <div role="status" style={{ position: 'absolute', top: 12, left: '50%', transform: 'translateX(-50%)', zIndex: 5, display: 'flex', alignItems: 'center', gap: 10,
                                background: 'var(--card2)', border: '1px solid var(--border2)', borderRadius: 99, padding: '5px 6px 5px 14px', boxShadow: 'var(--shadow)', fontSize: 12, color: 'var(--text)' }}>
      <span>Changes since <strong>{marks.against}</strong>: {added} new · {changed} changed{marks.removed ? ` · ${marks.removed} removed (see Compare)` : ''}</span>
      <button onClick={onClear} style={{ fontSize: 11, padding: '3px 10px', borderRadius: 99, border: '1px solid var(--border)', background: 'var(--card)', color: 'var(--text)', cursor: 'pointer' }}>Clear</button>
    </div>
  )
}
