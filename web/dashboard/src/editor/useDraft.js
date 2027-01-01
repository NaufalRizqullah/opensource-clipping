import { useCallback, useEffect, useRef, useState } from 'react'
import { useBlocker } from 'react-router-dom'
import { request } from './http'

export default function useDraft(base, initial, unapplied = false) {
  const [draft, set] = useState(initial.draft)
  const [status, setStatus] = useState('Tersimpan')
  const [error, setError] = useState(null)
  const state = useRef({past: [], future: [], version: initial.version, current: draft, saved: draft}).current
  const apply = next => {
    state.current = next
    if (next === state.saved) setError(null)
    set(next)
    setStatus(next === state.saved ? 'Tersimpan' : 'Belum disimpan')
  }
  function edit(next, key) {
    if (!key || state.key !== key || Date.now() - state.at > 550) {
      state.past.push(state.current)
      if (state.past.length > 100) state.past.shift()
    }
    state.key = key
    state.at = Date.now()
    state.future.length = 0
    apply(next)
  }
  function step(from, to) {
    if (!from.length) return
    state.key = null
    to.push(state.current)
    apply(from.pop())
  }

  // Serialize writes, including a flush requested during an existing save.
  const flush = useCallback(async () => {
    if (state.pending) await state.pending
    if (state.current === state.saved) return state.version
    if (state.pending) return flush()
    const snapshot = state.current
    if (snapshot.words.some(w => !w.text.trim())) {
      const invalid = new Error('Isi kata yang kosong atau gunakan tombol hapus kata.')
      setError(invalid)
      throw invalid
    }
    setStatus('Menyimpan…')
    state.pending = request(base + '/draft', {version:state.version, draft:snapshot}, {method:'PUT'})
      .then(data => {
        state.version = data.version
        state.saved = snapshot
        setError(null)
        setStatus(state.current === snapshot ? 'Tersimpan' : 'Belum disimpan')
        return data.version
      }).catch(err => {
        setError(err)
        setStatus('Belum disimpan')
        throw err
      }).finally(() => { state.pending = null })
    return state.pending
  }, [base, state])

  useEffect(() => {
    if (error?.status === 409) return
    const timer = setTimeout(() => flush().catch(() => {}), 750)
    return () => clearTimeout(timer)
  }, [draft, flush, error?.status === 409])
  const dirty = () => unapplied || state.current !== state.saved || !!state.pending
  useBlocker(() => dirty() && !window.confirm('Keluar dan tinggalkan perubahan yang belum tersimpan?'))
  useEffect(() => {
    const warn = event => { if (dirty()) {event.preventDefault(); event.returnValue = ''} }
    window.addEventListener('beforeunload', warn)
    return () => window.removeEventListener('beforeunload', warn)
  }, [state, unapplied])

  async function restore(id) {
    const version = await flush()
    const data = await request(base + '/versions/' + id + '/restore', {version})
    state.version = data.version
    state.saved = data.draft
    edit(data.draft)
    setError(null)
  }
  return {draft, edit, status, error, flush, restore, canUndo: !!state.past.length, canRedo: !!state.future.length,
    undo: () => step(state.past,state.future), redo: () => step(state.future,state.past)}
}
