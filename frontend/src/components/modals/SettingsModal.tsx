import { useState } from 'react'
import { useUiStore } from '../../store/uiStore'
import { AiModelsSection } from './AiModelsSection'

type Section = 'ai' | 'general'
const SECTIONS: { id: Section; label: string }[] = [{ id: 'ai', label: 'AI models' }, { id: 'general', label: 'General' }]

/** Settings (TopBar gear): AI model providers and the default model; the theme. */
export function SettingsModal() {
  const { setShowSettingsModal, theme, setTheme } = useUiStore()
  const [section, setSection] = useState<Section>('ai')

  return (
    <div style={{ position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.6)', backdropFilter: 'blur(4px)', zIndex: 1000, display: 'flex', alignItems: 'center', justifyContent: 'center' }} onClick={() => setShowSettingsModal(false)}>
      <div role="dialog" aria-label="Settings" style={{ background: 'var(--panel)', border: '1px solid var(--border)', borderRadius: 14, width: 860, height: 620, maxHeight: '92vh', display: 'flex', flexDirection: 'column', boxShadow: 'var(--shadow-lg)', animation: 'fadeIn 0.18s ease' }} onClick={e => e.stopPropagation()}>
        <div style={{ padding: '16px 20px', borderBottom: '1px solid var(--border)', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
          <div style={{ fontSize: 14, fontWeight: 700, color: 'var(--text)' }}>Settings</div>
          <button onClick={() => setShowSettingsModal(false)} aria-label="Close" style={{ background: 'none', border: 'none', color: 'var(--text-muted)', cursor: 'pointer', fontSize: 18 }}>×</button>
        </div>
        <div style={{ flex: 1, display: 'flex', minHeight: 0 }}>
          <div style={{ width: 170, borderRight: '1px solid var(--border)', padding: 10, display: 'flex', flexDirection: 'column', gap: 4 }}>
            {SECTIONS.map(s => (
              <button key={s.id} onClick={() => setSection(s.id)} style={{
                textAlign: 'left', padding: '7px 10px', borderRadius: 7, fontSize: 12.5, cursor: 'pointer', fontFamily: 'var(--font)',
                border: '1px solid', borderColor: section === s.id ? 'var(--border)' : 'transparent',
                background: section === s.id ? 'var(--card)' : 'transparent', color: section === s.id ? 'var(--text)' : 'var(--text-dim)',
                fontWeight: section === s.id ? 600 : 500,
              }}>{s.label}</button>
            ))}
          </div>
          <div style={{ flex: 1, padding: 18, overflowY: 'auto' }}>
            {section === 'ai' ? <AiModelsSection /> : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxWidth: 320 }}>
                <label style={{ fontSize: 11, fontWeight: 600, color: 'var(--text-dim)' }}>Theme</label>
                <select value={theme} onChange={e => setTheme(e.target.value as typeof theme)} style={{ background: 'var(--card)', border: '1px solid var(--border)', borderRadius: 6, color: 'var(--text)', fontSize: 12, padding: '6px 10px', fontFamily: 'var(--font)', cursor: 'pointer' }}>
                  <option value="system">Same as the system</option>
                  <option value="light">Light</option>
                  <option value="dark">Dark</option>
                </select>
                <div style={{ fontSize: 11, color: 'var(--text-muted)', lineHeight: 1.6, marginTop: 6 }}>Olympia sends no telemetry.</div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  )
}
