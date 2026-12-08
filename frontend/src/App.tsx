import { useEffect, useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import './App.css'

type Role = { id: string; label: string }

type Citation = {
  id: string
  doc_title: string
  para: number
  text: string
}

type AskResponse = {
  answer: string
  abstained: boolean
  citations: Citation[]
  reason: string
}

type Message = {
  id: number
  kind: 'question' | 'answer'
  text: string
  response?: AskResponse
}

function App() {
  const [roles, setRoles] = useState<Role[]>([])
  const [role, setRole] = useState('')
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    fetch('/api/roles')
      .then((response) => {
        if (!response.ok) throw new Error('Could not load roles')
        return response.json()
      })
      .then((data: Role[]) => {
        setRoles(data)
        if (data.length) setRole(data[0].id)
      })
      .catch((err: Error) => setError(err.message))
  }, [])

  const roleLabel = useMemo(
    () => roles.find((item) => item.id === role)?.label ?? 'Your role',
    [role, roles],
  )

  async function submitQuestion(event: FormEvent) {
    event.preventDefault()
    const text = question.trim()
    if (!text || !role || loading) return

    setLoading(true)
    setError('')
    setMessages((current) => [
      ...current,
      { id: Date.now(), kind: 'question', text },
    ])
    setQuestion('')

    try {
      const response = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ role, question: text }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail ?? 'The request failed')
      setMessages((current) => [
        ...current,
        { id: Date.now() + 1, kind: 'answer', text: data.answer, response: data },
      ])
    } catch (err) {
      setError(err instanceof Error ? err.message : 'The request failed')
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">S</span>
          <span>Scope</span>
        </div>
        <label className="role-picker">
          <span>Simulate role</span>
          <select value={role} onChange={(event) => setRole(event.target.value)}>
            {roles.map((item) => (
              <option key={item.id} value={item.id}>{item.label}</option>
            ))}
          </select>
        </label>
      </header>

      <section className="workspace">
        <div className="intro">
          <p className="eyebrow">Permission-aware knowledge</p>
          <h1>Ask Scope</h1>
          <p>Simulating {roleLabel}: results use this role’s document access.</p>
          <p className="demo-notice">Demo only — the selected role is not authenticated.</p>
        </div>

        <div className="conversation" aria-live="polite">
          {messages.length === 0 && (
            <div className="empty-state">
              <div className="empty-icon" aria-hidden="true">?</div>
              <p>Ask a question about company policies or engineering practices.</p>
            </div>
          )}
          {messages.map((message) => (
            <article key={message.id} className={`message ${message.kind}`}>
              {message.kind === 'question' ? (
                <p>{message.text}</p>
              ) : (
                <>
                  <p>{message.text}</p>
                  {message.response?.citations.length ? (
                    <div className="citations">
                      <span>Sources</span>
                      {message.response.citations.map((citation) => (
                        <details key={citation.id}>
                          <summary>{citation.doc_title} · section {citation.para}</summary>
                          <p>{citation.text}</p>
                        </details>
                      ))}
                    </div>
                  ) : null}
                  {message.response?.abstained && (
                    <span className="abstained">No verified answer available</span>
                  )}
                </>
              )}
            </article>
          ))}
          {loading && (
            <div className="thinking"><span /><span /><span /> Searching accessible documents</div>
          )}
        </div>

        {error && <div className="error" role="alert">{error}</div>}

        <form className="question-form" onSubmit={submitQuestion}>
          <label htmlFor="question">Your question</label>
          <div className="input-row">
            <input
              id="question"
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              placeholder="What policy applies to my team?"
              maxLength={500}
              disabled={loading || !role}
            />
            <button type="submit" disabled={loading || !role || !question.trim()}>
              Ask
            </button>
          </div>
        </form>
      </section>
    </main>
  )
}

export default App
