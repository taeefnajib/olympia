import { create } from 'zustand'

/** One message in the Oly chat. Assistant messages can carry what changed on the canvas. */
export interface OlyMessage {
  role: 'user' | 'assistant'
  content: string
  /** Lines describing the change Oly applied (empty for answers that changed nothing). */
  changes?: string[]
  warnings?: string[]
  /** Model, tokens and attempts, shown small under the answer. */
  meta?: string
  error?: boolean
  /** The canvas's node array right after this change (by identity): Undo is offered while nothing else has changed it. */
  applied?: object
  undone?: boolean
}

interface OlyState {
  open: boolean
  busy: boolean
  messages: OlyMessage[]
  setOpen: (open: boolean) => void
  setBusy: (busy: boolean) => void
  add: (message: OlyMessage) => void
  markUndone: (index: number) => void
  clear: () => void
}

/** The Oly chat (independent of the other stores: the chat component applies changes to the pipeline). */
export const useOlyStore = create<OlyState>(set => ({
  open: false,
  busy: false,
  messages: [],
  setOpen: open => set({ open }),
  setBusy: busy => set({ busy }),
  add: message => set(s => ({ messages: [...s.messages, message] })),
  markUndone: index => set(s => ({ messages: s.messages.map((m, i) => i === index ? { ...m, undone: true } : m) })),
  clear: () => set({ messages: [] }),
}))
