import { type ReactNode, useCallback, useEffect, useRef, useState } from 'react'
import { SESSION_REQUIRED_EVENT } from './api'

interface SessionStatus {
  enabled: boolean
  verified: boolean
  siteKey?: string
}

interface Turnstile {
  render(container: HTMLElement, options: {
    sitekey: string
    action: string
    size: 'flexible'
    retry: 'never'
    'refresh-expired': 'never'
    'refresh-timeout': 'never'
    callback: (token: string) => void
    'error-callback': () => void
    'expired-callback': () => void
    'timeout-callback': () => void
  }): string
  remove(widgetId: string): void
}

const cloudflare = window as Window & { turnstile?: Turnstile }
const UNAVAILABLE = 'Проверка Cloudflare сейчас недоступна. Попробуйте ещё раз.'
let widgetScript: Promise<Turnstile> | undefined

function loadWidget(): Promise<Turnstile> {
  if (cloudflare.turnstile) return Promise.resolve(cloudflare.turnstile)
  if (!widgetScript) {
    widgetScript = new Promise<Turnstile>((resolve, reject) => {
      const script = document.createElement('script')
      script.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit'
      script.async = true
      const fail = () => {
        window.clearTimeout(timeout)
        script.remove()
        reject(new Error(UNAVAILABLE))
      }
      const timeout = window.setTimeout(fail, 12_000)
      script.onerror = fail
      script.onload = () => {
        window.clearTimeout(timeout)
        if (cloudflare.turnstile) resolve(cloudflare.turnstile)
        else fail()
      }
      document.head.append(script)
    }).catch((error) => {
      widgetScript = undefined
      throw error
    })
  }
  return widgetScript
}

async function getStatus(signal?: AbortSignal): Promise<SessionStatus> {
  const response = await fetch('/api/turnstile/status', { cache: 'no-store', signal })
  if (!response.ok) throw new Error('Не удалось проверить доступ к чату. Попробуйте ещё раз.')
  return (await response.json()) as SessionStatus
}

function Challenge({ siteKey, onVerified }: { siteKey: string; onVerified: () => void }) {
  const container = useRef<HTMLDivElement>(null)
  const [attempt, setAttempt] = useState(0)
  const [error, setError] = useState('')
  const [checking, setChecking] = useState(false)

  useEffect(() => {
    const controller = new AbortController()
    let widget: Turnstile | undefined
    let widgetId: string | undefined
    let submitted = false
    let failed = false

    const fail = (message: string) => {
      if (controller.signal.aborted || failed) return
      failed = true
      setError(message)
      setChecking(false)
    }

    const verify = async (token: string) => {
      if (controller.signal.aborted || submitted || failed) return
      submitted = true
      setChecking(true)
      try {
        const response = await fetch('/api/turnstile/verify', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ token }),
          signal: controller.signal,
        })
        if (!response.ok) {
          fail(response.status >= 500 ? UNAVAILABLE : 'Проверка отклонена или устарела. Попробуйте ещё раз.')
          return
        }
        const status = await getStatus(controller.signal)
        if (!status.verified) {
          fail('Не удалось сохранить сессию. Разрешите cookies для сайта и попробуйте ещё раз.')
          return
        }
        if (!controller.signal.aborted && !failed) onVerified()
      } catch {
        fail(UNAVAILABLE)
      }
    }

    void loadWidget().then((instance) => {
      if (controller.signal.aborted || !container.current) return
      widget = instance
      const expire = () => {
        if (!submitted) fail('Время проверки истекло. Попробуйте ещё раз.')
      }
      widgetId = widget.render(container.current, {
        sitekey: siteKey,
        action: 'chat',
        size: 'flexible',
        retry: 'never',
        'refresh-expired': 'never',
        'refresh-timeout': 'never',
        callback: (token) => { void verify(token) },
        'error-callback': () => { if (!submitted) fail(UNAVAILABLE) },
        'expired-callback': expire,
        'timeout-callback': expire,
      })
    }).catch(() => fail(UNAVAILABLE))

    return () => {
      controller.abort()
      if (widgetId !== undefined) widget?.remove(widgetId)
    }
  }, [siteKey, onVerified, attempt])

  return (
    <>
      <div ref={container} hidden={Boolean(error)} />
      {checking && <p role="status">Проверяем доступ…</p>}
      {error && (
        <>
          <p role="alert">{error}</p>
          <button type="button" onClick={() => { setError(''); setAttempt(attempt + 1) }}>
            Повторить проверку
          </button>
        </>
      )}
    </>
  )
}

export default function TurnstileGate({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<SessionStatus | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)

  const refresh = useCallback(() => {
    setStatus(null)
    setError('')
    setAttempt((previous) => previous + 1)
  }, [])

  const unlock = useCallback(() => setStatus({ enabled: true, verified: true }), [])

  useEffect(() => {
    window.addEventListener(SESSION_REQUIRED_EVENT, refresh)
    return () => window.removeEventListener(SESSION_REQUIRED_EVENT, refresh)
  }, [refresh])

  useEffect(() => {
    const controller = new AbortController()
    void getStatus(controller.signal)
      .then((value) => { if (!controller.signal.aborted) setStatus(value) })
      .catch(() => {
        if (!controller.signal.aborted) setError('Не удалось проверить доступ к чату. Попробуйте ещё раз.')
      })
    return () => controller.abort()
  }, [attempt])

  if (status?.verified) return <>{children}</>

  return (
    <main className="turnstile-gate">
      <section className="turnstile-panel" aria-labelledby="turnstile-title">
        <h1 id="turnstile-title">Доступ к чату</h1>
        {error ? (
          <>
            <p role="alert">{error}</p>
            <button type="button" onClick={refresh}>Повторить проверку</button>
          </>
        ) : status?.siteKey ? (
          <Challenge siteKey={status.siteKey} onVerified={unlock} />
        ) : (
          <p role="status">Проверяем доступ…</p>
        )}
      </section>
    </main>
  )
}
