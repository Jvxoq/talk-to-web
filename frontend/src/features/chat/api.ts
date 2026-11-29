import { ApiError } from '../../lib/http'
import { authorizedFetch } from '../../lib/session'
import { parseFailure } from './failure'
import { parseSummarizing } from './summarizing'
import { parseUsage } from './usage'
import type {
  DocumentStatus,
  FailureCode,
  Model,
  Summarizing,
  ToolActivity,
  UploadedFile,
  Usage,
} from './types'

const API_URL = import.meta.env.VITE_API_URL ?? '/generate/text/'
const UPLOAD_URL = import.meta.env.VITE_UPLOAD_URL ?? '/upload/file/'
const DOCUMENTS_URL = import.meta.env.VITE_DOCUMENTS_URL ?? '/documents/'
const MODELS_URL = import.meta.env.VITE_MODELS_URL ?? '/models/'
const CONVERSATIONS_URL = import.meta.env.VITE_CONVERSATIONS_URL ?? '/conversations/'
const FEEDBACK_URL = import.meta.env.VITE_FEEDBACK_URL ?? '/feedback/'

/** One parsed frame off the SSE stream. */
export type StreamEvent =
  | { type: 'delta'; text: string }
  | { type: 'tool'; activity: ToolActivity }
  | { type: 'summarizing'; summarizing: Summarizing }
  | { type: 'usage'; usage: Usage }
  | { type: 'error'; code: FailureCode }

interface StreamRequest {
  model: Model
  userInput: string
  /** `null` until the conversation has been created server-side. */
  conversationId: number | null
  signal?: AbortSignal
}

/** The JSON body of one `data:` frame. Exactly one key is set per frame. */
interface StreamFrame {
  delta?: string
  tool?: ToolActivity
  /** Raw and unnarrowed here — `parseSummarizing` does the boundary check below. */
  summarizing?: unknown
  /** Raw and unnarrowed here — `parseUsage` does the boundary check below. */
  usage?: unknown
  done?: boolean
  /** Raw and unnarrowed here — `parseFailure` does the boundary check below. */
  error?: unknown
}

/**
 * The backend's account of a failure: its own sentence, and — on a 429 — the
 * number of seconds it wants us to wait.
 *
 * The wait is read from the body rather than the `Retry-After` header because a
 * browser cannot see that header unless the server exposes it, and this app is
 * not always same-origin with its API. Narrowed here, at the boundary, then
 * trusted downstream.
 */
async function failureOf(
  response: Response,
  fallback = 'Request failed',
): Promise<{ detail: string; retryAfterSeconds?: number }> {
  const body: unknown = await response.json().catch(() => null)
  const record = typeof body === 'object' && body !== null ? (body as Record<string, unknown>) : {}

  const detail =
    typeof record.detail === 'string'
      ? record.detail
      : `${fallback} with status ${response.status}`
  const retry = record.retry_after_seconds

  return {
    detail,
    retryAfterSeconds: typeof retry === 'number' && retry > 0 ? retry : undefined,
  }
}

/**
 * Opens the chat stream and yields one event per SSE frame.
 *
 * Frames carry a JSON object rather than bare text, because a token can contain
 * the newlines that markdown structure is made of and a raw newline would end
 * the frame early. Failures are reported in-band as `{ error: { code } }` — so an error
 * can arrive after a 200, and the happy path alone isn't enough to know it
 * worked.
 */
export async function* streamChat({
  model,
  userInput,
  conversationId,
  signal,
}: StreamRequest): AsyncGenerator<StreamEvent> {
  const response = await authorizedFetch(API_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      user_input: userInput,
      temperature: 0,
      conversation_id: conversationId,
    }),
    signal,
  })

  if (!response.ok || !response.body) {
    // The body is read for its `detail`, not discarded: a refusal that arrives
    // before the stream opens - a spent rate-limit budget is the one that
    // actually happens - carries the only sentence that tells the user how long
    // to wait. "Request failed with status 429" tells them nothing.
    const failure = await failureOf(response)
    throw new ApiError(response.status, failure.detail, failure.retryAfterSeconds)
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) return

      buffer += decoder.decode(value, { stream: true })
      const frames = buffer.split('\n\n')
      buffer = frames.pop() ?? ''

      for (const frame of frames) {
        if (!frame.startsWith('data: ')) continue

        let parsed: StreamFrame
        try {
          parsed = JSON.parse(frame.slice('data: '.length)) as StreamFrame
        } catch {
          // A frame we can't read is one token's worth of text; dropping it
          // beats tearing down a stream that is otherwise fine.
          continue
        }

        // Order matters: error and done are terminal, tool must land before
        // delta so a frame carrying both `tool` and no `delta` doesn't fall
        // through silently. Unknown frames keep falling through harmlessly.
        if (parsed.error !== undefined) {
          yield { type: 'error', code: parseFailure(parsed.error) }
          return
        }
        if (parsed.done) return
        if (parsed.tool !== undefined) {
          yield { type: 'tool', activity: parsed.tool }
        }
        if (parsed.summarizing !== undefined) {
          const summarizing = parseSummarizing(parsed.summarizing)
          if (summarizing) yield { type: 'summarizing', summarizing }
        }
        if (parsed.usage !== undefined) {
          // A frame this build doesn't yet know the shape of is dropped, the
          // same way an unparsable frame is dropped above — not a reason to
          // tear down an otherwise-working stream.
          const usage = parseUsage(parsed.usage)
          if (usage) yield { type: 'usage', usage }
        }
        if (parsed.delta) yield { type: 'delta', text: parsed.delta }
      }
    }
  } finally {
    // Releasing the lock lets an aborted fetch tear the body down cleanly.
    reader.releaseLock()
  }
}

export async function uploadPdf(
  file: File,
  conversationId: number,
  signal?: AbortSignal,
): Promise<UploadedFile> {
  const formData = new FormData()
  formData.append('file', file)
  // The thread the file is attached to. A document belongs to one conversation
  // and is only searchable from that one, so there is no upload without it.
  formData.append('conversation_id', String(conversationId))

  const response = await authorizedFetch(UPLOAD_URL, {
    method: 'POST',
    body: formData,
    signal,
  })

  if (!response.ok) {
    const failure = await failureOf(response, 'Upload failed')
    throw new ApiError(response.status, failure.detail, failure.retryAfterSeconds)
  }

  const body: unknown = await response.json()
  // `file_path` is not read: nothing below the boundary ever uses it. The chip
  // renders the name and deletes by the id, and the response's only load-bearing
  // field is `document_id`, narrowed below.
  if (typeof body !== 'object' || body === null) {
    throw new ApiError(0, 'Upload: expected an object')
  }
  const id = (body as Record<string, unknown>).document_id
  if (typeof id !== 'number') {
    throw new ApiError(0, 'Upload: missing "document_id"')
  }
  // Stored, not yet searchable: indexing runs after this response is sent.
  return { name: file.name, id, status: 'indexing' }
}

/**
 * The document attached to one conversation, or `null` when the thread has
 * none.
 *
 * Read when a thread opens. The attachment outlives the tab that uploaded it -
 * a document belongs to the conversation, not to the session - so the chip
 * beside the composer has to reflect what the server still holds. A chip that
 * only remembered this session's uploads would hide a file the model can
 * still be asked about, and leave nothing to press to remove it.
 */
export async function getAttachedDocument(conversationId: number): Promise<UploadedFile | null> {
  const base = CONVERSATIONS_URL.endsWith('/') ? CONVERSATIONS_URL : `${CONVERSATIONS_URL}/`
  const response = await authorizedFetch(`${base}${conversationId}/document`)

  if (!response.ok) {
    throw new ApiError(response.status, `Could not load the attachment for conversation ${conversationId}`)
  }

  const body: unknown = await response.json()
  // `null` is the server's "this thread owns no document" - a normal state,
  // distinct from a failure, which the `!response.ok` branch above already is.
  if (body === null) return null

  // Narrowed at the boundary like every other response, then trusted: the chip
  // renders the name and deletes by the id, and that is all it ever needs.
  if (typeof body !== 'object') {
    throw new ApiError(0, 'Document: expected an object')
  }
  const record = body as Record<string, unknown>
  const id = record.id
  const name = record.name
  if (typeof id !== 'number' || typeof name !== 'string') {
    throw new ApiError(0, 'Document: missing "id" or "name"')
  }
  return { id, name, status: statusOf(record.status) }
}

const DOCUMENT_STATUSES: readonly DocumentStatus[] = ['indexing', 'ready', 'failed']

// A server older than the status field sends none. It treated every row as
// searchable, so "ready" is what that absence meant.
function statusOf(value: unknown): DocumentStatus {
  if (value === undefined) return 'ready'
  const status = DOCUMENT_STATUSES.find((known) => known === value)
  if (status === undefined) {
    throw new ApiError(0, `Document: unknown status ${JSON.stringify(value)}`)
  }
  return status
}

/**
 * Detaches a document: its passages, its stored file and its row all go.
 *
 * A POST rather than a DELETE for the same reason conversation deletion is one:
 * this app's CORS policy allows GET, POST and OPTIONS across origins, nothing
 * else. A 404 means it is already gone, which is the outcome the caller wanted.
 */
export async function deleteDocument(documentId: number): Promise<void> {
  const base = DOCUMENTS_URL.endsWith('/') ? DOCUMENTS_URL : `${DOCUMENTS_URL}/`
  const response = await authorizedFetch(`${base}${documentId}/delete`, { method: 'POST' })

  if (!response.ok && response.status !== 404) {
    throw new ApiError(response.status, `Could not remove document ${documentId}`)
  }
}

/**
 * Records one thumbs up (1) / down (0) on a completed assistant turn.
 *
 * 204 No Content on success; nothing reads the body. The caller needs the
 * rejection to roll back its optimistic mark.
 */
export async function sendFeedback(
  conversationId: number,
  score: 1 | 0,
  signal?: AbortSignal,
): Promise<void> {
  const response = await authorizedFetch(FEEDBACK_URL, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ conversation_id: conversationId, score }),
    signal,
  })

  if (!response.ok) {
    throw new ApiError(response.status, 'Could not record feedback')
  }
}

export interface ModelsResponse {
  models: string[]
  default: string
}

/** Narrows an untrusted `/models/` response to the two fields we read. */
function parseModelsResponse(raw: unknown): ModelsResponse {
  if (typeof raw !== 'object' || raw === null) {
    throw new ApiError(0, 'Models: expected an object')
  }
  const record = raw as Record<string, unknown>

  if (!Array.isArray(record.models) || !record.models.every((m) => typeof m === 'string')) {
    throw new ApiError(0, 'Models: missing "models"')
  }
  if (typeof record.default !== 'string') {
    throw new ApiError(0, 'Models: missing "default"')
  }

  return { models: record.models, default: record.default }
}

export async function fetchModels(signal?: AbortSignal): Promise<ModelsResponse> {
  const response = await authorizedFetch(MODELS_URL, { signal })

  if (!response.ok) {
    throw new ApiError(response.status, `Request failed with status ${response.status}`)
  }

  return parseModelsResponse(await response.json())
}
