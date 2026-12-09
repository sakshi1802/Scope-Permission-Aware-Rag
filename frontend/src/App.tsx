import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import './App.css'

type DemoUser = {
  name: string
  email: string
  role_label: string
}

type User = DemoUser & {
  role: string
}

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
  answeredAs?: string
}

type Session = {
  token: string
  user: User
}

function App() {
  const [demoUsers, setDemoUsers] = useState<DemoUser[]>([])
  const [selectedEmail, setSelectedEmail] = useState('')
  const [session, setSession] = useState<Session | null>(null)
  const [question, setQuestion] = useState('')
  const [messages, setMessages] = useState<Message[]>([])
  const [loading, setLoading] = useState(false)
  const [loginLoading, setLoginLoading] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const requestGeneration = useRef(0)

  useEffect(() => {
    fetch('/api/roles')
      .then(async (response) => {
        if (!response.ok) throw new Error('Could not load demo users')
        return response.json() as Promise<DemoUser[]>
      })
      .then((users) => {
        setDemoUsers(users)
        if (users.length) setSelectedEmail(users[0].email)
      })
      .catch((err: Error) => setError(err.message))
  }, [])

  async function submitLogin(event: FormEvent) {
    event.preventDefault()
    if (!selectedEmail || loginLoading) return

    setLoginLoading(true)
    setError('')
    setNotice('')
    try {
      const response = await fetch('/api/login', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ email: selectedEmail }),
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail ?? 'Could not sign in')
      setSession({ token: data.token, user: data.user })
      setMessages([])
      setQuestion('')
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not sign in')
    } finally {
      setLoginLoading(false)
    }
  }

  function switchUser(message = '') {
    requestGeneration.current += 1
    setSession(null)
    setMessages([])
    setQuestion('')
    setError('')
    setNotice(message)
    setLoading(false)
  }

  async function submitQuestion(event: FormEvent) {
    event.preventDefault()
    const text = question.trim()
    if (!text || !session || loading) return

    const generation = requestGeneration.current
    const activeSession = session
    setLoading(true)
    setError('')
    setNotice('')
    setMessages((current) => [
      ...current,
      { id: Date.now(), kind: 'question', text },
    ])
    setQuestion('')

    try {
      const response = await fetch('/api/ask', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${activeSession.token}`,
        },
        body: JSON.stringify({ question: text }),
      })
      const data = await response.json()
      if (generation !== requestGeneration.current) return
      if (response.status === 401) {
        switchUser('Your session expired. Please sign in again.')
        return
      }
      if (!response.ok) throw new Error(data.detail ?? 'The request failed')
      setMessages((current) => [
        ...current,
        {
          id: Date.now() + 1,
          kind: 'answer',
          text: data.answer,
          response: data,
          answeredAs: activeSession.user.role_label,
        },
      ])
    } catch (err) {
      if (generation === requestGeneration.current) {
        setError(err instanceof Error ? err.message : 'The request failed')
      }
    } finally {
      if (generation === requestGeneration.current) setLoading(false)
    }
  }

  if (!session) {
    return (
      <main className="app-shell">
        <section className="login-card">
          <div className="brand login-brand">
            <span className="brand-mark" aria-hidden="true">S</span>
            <span>Scope</span>
          </div>
          <p className="eyebrow">Permission-aware knowledge</p>
          <h1>Sign in to Scope</h1>
          <p className="login-description">
            Choose a fictional demo identity to explore role-scoped answers.
          </p>
          {notice && <div className="notice" role="status">{notice}</div>}
          {error && <div className="error" role="alert">{error}</div>}
          <form className="question-form" onSubmit={submitLogin}>
            <label htmlFor="demo-user">Demo user</label>
            <select
              id="demo-user"
              value={selectedEmail}
              onChange={(event) => setSelectedEmail(event.target.value)}
              disabled={!demoUsers.length || loginLoading}
            >
              {demoUsers.map((user) => (
                <option key={user.email} value={user.email}>
                  {user.name} · {user.role_label}
                </option>
              ))}
            </select>
            <button type="submit" disabled={!selectedEmail || loginLoading}>
              {loginLoading ? 'Signing in…' : 'Sign in'}
            </button>
          </form>
          <p className="demo-notice">
            Demo only — identity is simulated with demo users, not authenticated through SSO.
          </p>
        </section>
      </main>
    )
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">S</span>
          <span>Scope</span>
        </div>
        <div className="session-controls">
          <span>
            Signed in as <strong>{session.user.name}</strong> ({session.user.role_label})
          </span>
          <button type="button" className="switch-user" onClick={() => switchUser()}>
            Switch user
          </button>
        </div>
      </header>

      <section className="workspace">
        <div className="intro">
          <p className="eyebrow">Permission-aware knowledge</p>
          <h1>Ask Scope</h1>
          <p>Answers use documents available to {session.user.role_label}.</p>
          <p className="demo-notice">
            Demo only — identity is simulated with demo users, not authenticated through SSO.
          </p>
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
                  {message.answeredAs && (
                    <span className="answered-as">Answered as {message.answeredAs}</span>
                  )}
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
              disabled={loading}
            />
            <button type="submit" disabled={loading || !question.trim()}>
              {loading ? 'Asking…' : 'Ask'}
            </button>
          </div>
        </form>
      </section>
    </main>
  )
}

export default App
