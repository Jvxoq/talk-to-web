import { useCallback, useEffect, useRef, useState } from 'react'
import {
  appendMessage,
  getConversation,
  type ConversationOut,
  type MessageCreate,
  type MessageOut,
} from '../../../lib/conversation'
import { ApiError, isAbort } from '../../../lib/http'
import { sendFeedback, streamChat } from '../api'
import { failureMessage } from '../failure'
import type { Message, Model, ToolActivity } from '../types'

const GENERIC_FAILURE = failureMessage('internal')

/**
 * A stored turn is one prompt/response row; the transcript renders it as the
 * two bubbles the user originally saw. Ids are derived from the row so they
 * stay stable across re-renders, the way `crypto.randomUUID` ones do live.
 */
function toMessages(turns: MessageOut[]): Message[] {
  return turns.flatMap((turn): Message[] => [
    { id: `${turn.id}-user`, role: 'user', content: turn.prompt_content },
    {
      id: `${turn.id}-assistant`,
      role: 'assistant',
      content: turn.response_content,
      error: turn.is_success === false,
    },
  ])
}

/**
  * Owns the transcript and the in-flight stream for one, externally-chosen
  * conversation.
  *
  * `conversationId` is a prop: `useConversations` owns which id is active,
  * and switching it is a normal prop change. The effect below reloads the
  * transcript and cuts off any stream still running against the old thread.
  *
  * The assistant's turn is appended empty and filled in place as deltas land,
  * so no second piece of state has to stay in sync with `messages`.
  *
  * Turns are mirrored to the server as they complete, best-effort: what is on
  * screen stays authoritative for this page-life.
  *
  * `preloaded` is a transcript `useConversations` already fetched, which saves
  * a whole round trip on first load. Consumed once: switching away and back
  * refetches, because by then it is a stale snapshot.
  *
  * `isLoading` covers that reload and nothing else — not the send, which
  * `isStreaming` already reports. It exists so the transcript can hold a
  * skeleton through the gap instead of flashing the welcome state at a
  * conversation that already has history.
  */
export function useChat(model: Model, conversationId: number, preloaded?: ConversationOut | null) {
  const [messages, setMessages] = useState<Message[]>([])
  const [isStreaming, setIsStreaming] = useState(false)
  // Which conversation id is still being fetched, or null once it has landed.
  // Keyed by id rather than a bare boolean, so a slow reply belonging to the
  // conversation the user just left cannot clear the flag on the one now on
  // screen.
  //
  // `messages` cannot answer "is the transcript still loading?" on its own: an
  // empty array is also a brand new conversation and a history that failed to
  // load, and all three would otherwise render the same welcome state.
  const [loadingId, setLoadingId] = useState<number | null>(conversationId)
  // An absolute deadline, not a duration: see `useCountdown`. Null when there
  // is no wait, which is the ordinary state. Not reset on a conversation
  // switch - the budget it tracks is per account, not per thread.
  const [cooldownUntil, setCooldownUntil] = useState<number | null>(null)
  // What the user typed when a send was refused, handed back to the composer so
  // a limit they did not know about does not cost them their sentence.
  const [restoreText, setRestoreText] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const cooldownRef = useRef<number | null>(null)
  // Kept in a ref so the effect below can read the current preload without
  // taking it as a dependency: a new object identity from the parent must not
  // re-run a transcript load that has already happened.
  const preloadedRef = useRef(preloaded)
  preloadedRef.current = preloaded
  // Which conversation ids have already had their preload spent.
  const consumedRef = useRef<Set<number>>(new Set())
  // The id this effect last started loading. StrictMode reruns it once after
  // mount, and without this guard the rerun would find `consumedRef` marked
  // and fall through to a duplicate `getConversation`. Storing the id, not a
  // boolean, keeps a genuine switch back free to refetch.
  const loadStartedForRef = useRef<number | null>(null)
  // Bumped once per real load. The id alone cannot tell two loads of the same
  // thread apart: after A -> B -> A, the first A fetch can land last and would
  // overwrite the newer one, wiping a message sent since.
  const loadSeqRef = useRef(0)

  useEffect(() => {
    // Checked first, before any state reset: StrictMode's immediate
    // mount-cleanup-remount would otherwise clear `messages` here and then
    // bail out below without ever repopulating it.
    if (loadStartedForRef.current === conversationId) return
    loadStartedForRef.current = conversationId
    const seq = ++loadSeqRef.current

    // A reply mid-flight belongs to the thread the user is leaving, not the
    // one they are about to see - cut it off rather than let it keep filling
    // a bubble that is no longer on screen.
    abortRef.current?.abort()
    abortRef.current = null
    setIsStreaming(false)
    setMessages([])
    // After the StrictMode guard above: setting it earlier would let the
    // throwaway remount re-raise the flag for a load that is already running,
    // with nothing left to clear it.
    setLoadingId(conversationId)

    const ready = preloadedRef.current
    if (ready && ready.id === conversationId && !consumedRef.current.has(conversationId)) {
      consumedRef.current.add(conversationId)
      setMessages(toMessages(ready.messages))
      setLoadingId(null)
      return
    }

    getConversation(conversationId)
      .then((conversation) => {
        // Guarded by the load counter, not a closure flag: StrictMode's
        // remount bails on the guard above without starting a load, so a
        // cancelled closure here would strand the only fetch this run made.
        // Any later load, even of this same thread, has moved the counter on.
        if (loadSeqRef.current === seq) {
          setMessages(toMessages(conversation.messages))
        }
      })
      .catch(() => {
        // Swallowed: a history that failed to load still leaves a usable,
        // empty composer, which beats blocking the switch entirely.
      })
      .finally(() => {
        // The skeleton has to clear even when StrictMode's remount has already
        // stranded this fetch, or the log would sit on it forever. The
        // counter keeps a late arrival from clearing a newer load's flag.
        if (loadSeqRef.current === seq) setLoadingId(null)
      })
  }, [conversationId])

  const persist = useCallback(
    async (message: MessageCreate) => {
      try {
        await appendMessage(conversationId, message)
      } catch {
        // Deliberately swallowed: a failed write is invisible to the user, and
        // surfacing it would break up a conversation that otherwise worked.
      }
    },
    [conversationId],
  )

  const failLastMessage = useCallback((content: string) => {
    setMessages((prev) => {
      const next = [...prev]
      const last = next[next.length - 1]
      next[next.length - 1] = { ...last, content, error: true }
      return next
    })
  }, [])

  /**
   * Chips are keyed by tool name, one running slot each: a `start` for a name
   * already present resets that slot rather than piling on a second chip, so
   * a tool called twice in one turn just re-runs its own chip in place. An
   * `ok`/`failed` updates the matching slot's status and, when the finished
   * frame carried any, its sources.
   */
  const updateToolActivity = useCallback((activity: ToolActivity) => {
    setMessages((prev) => {
      const next = [...prev]
      const last = next[next.length - 1]
      const tools = last.tools ? [...last.tools] : []
      const index = tools.findIndex((t) => t.name === activity.name)

      if (index === -1) {
        tools.push(activity)
      } else if (activity.status === 'start') {
        tools[index] = activity
      } else {
        tools[index] = { ...tools[index], status: activity.status, sources: activity.sources }
      }

      next[next.length - 1] = { ...last, tools }
      return next
    })
  }, [])

  const send = useCallback(
    async (text: string) => {
      if (!text || abortRef.current) return

      // Checked here as well as on the disabled button: the request is certain
      // to be refused while the wait is live, and firing it anyway would show
      // the user a second failure for a limit they are already waiting out.
      if (cooldownRef.current !== null && cooldownRef.current > Date.now()) {
        setRestoreText(text)
        return
      }

      const controller = new AbortController()
      abortRef.current = controller

      setMessages((prev) => [
        ...prev,
        { id: crypto.randomUUID(), role: 'user', content: text },
        { id: crypto.randomUUID(), role: 'assistant', content: '' },
      ])
      setIsStreaming(true)

      // Assembled alongside the state updates so the completed turn can be
      // persisted without reading it back out of a stale closure.
      let assembled = ''

      try {
        for await (const event of streamChat({
          model,
          userInput: text,
          conversationId,
          signal: controller.signal,
        })) {
          if (event.type === 'error') {
            const detail = failureMessage(event.code)
            failLastMessage(detail)
            void persist({
              prompt_content: text,
              response_content: detail,
              is_success: false,
            })
            return
          }
          if (event.type === 'tool') {
            updateToolActivity(event.activity)
            continue
          }
          if (event.type === 'summarizing') {
            // One slot per turn, overwritten: a reply can condense more than
            // once (once on entry, once after a tool lap), and the user needs
            // to see what is happening now, not a growing list of what did.
            setMessages((prev) => {
              const next = [...prev]
              const last = next[next.length - 1]
              next[next.length - 1] = { ...last, summarizing: event.summarizing }
              return next
            })
            continue
          }
          if (event.type === 'usage') {
            setMessages((prev) => {
              const next = [...prev]
              const last = next[next.length - 1]
              next[next.length - 1] = { ...last, usage: event.usage }
              return next
            })
            continue
          }
          assembled += event.text
          setMessages((prev) => {
            const next = [...prev]
            const last = next[next.length - 1]
            next[next.length - 1] = { ...last, content: last.content + event.text }
            return next
          })
        }

        void persist({
          prompt_content: text,
          response_content: assembled,
          is_success: true,
        })
      } catch (error) {
        // An abort is the user leaving, not a failure - nothing to record.
        if (isAbort(error)) return

        // A rate limit is the one failure that is temporary, expected, and has
        // an answer, so it says so in the user's own words rather than through
        // GENERIC_FAILURE. "Something went wrong, please try again" would be
        // both wrong - nothing went wrong - and the worst possible advice.
        const limited = error instanceof ApiError && error.status === 429
        const detail = limited ? (error as ApiError).message : GENERIC_FAILURE

        if (limited) {
          const seconds = (error as ApiError).retryAfterSeconds ?? 60
          const until = Date.now() + seconds * 1000
          cooldownRef.current = until
          setCooldownUntil(until)
          setRestoreText(text)
        }

        failLastMessage(detail)
        void persist({
          prompt_content: text,
          response_content: detail,
          is_success: false,
          status_code: error instanceof ApiError ? error.status : undefined,
        })
      } finally {
        abortRef.current = null
        setIsStreaming(false)
      }
    },
    [conversationId, failLastMessage, model, persist, updateToolActivity],
  )

  // Never leave a stream running against an unmounted component.
  useEffect(() => () => abortRef.current?.abort(), [])

  const clearRestoreText = useCallback(() => setRestoreText(null), [])

  /**
   * One thumbs up/down on a completed assistant turn.
   *
   * Optimistic: the mark lands immediately, and a failed POST rolls it back
   * silently — a lost vote must not interrupt the chat.
   */
  const rate = useCallback(
    (messageId: string, score: 1 | 0) => {
      setMessages((prev) =>
        prev.map((message) => (message.id === messageId ? { ...message, feedback: score } : message)),
      )
      void sendFeedback(conversationId, score).catch(() => {
        // Silent: a lost vote must not interrupt the chat; just roll the mark back.
        setMessages((prev) =>
          prev.map((message) => (message.id === messageId ? { ...message, feedback: undefined } : message)),
        )
      })
    },
    [conversationId],
  )

  // Derived rather than held as its own boolean: it has to follow
  // `conversationId`, which arrives as a prop and can change after mount.
  const isLoading = loadingId === conversationId

  return { messages, isLoading, isStreaming, send, cooldownUntil, restoreText, clearRestoreText, rate }
}
