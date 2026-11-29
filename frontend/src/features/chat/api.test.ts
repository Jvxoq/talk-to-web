import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ApiError } from '../../lib/http'
import { getAttachedDocument, sendFeedback } from './api'

// The hook tests above `useFileUpload` cover what the hook does with these
// results; this file covers the boundary itself - what the wire's shapes are
// narrowed into, and what is refused.
vi.mock('../../lib/session', () => ({
  authorizedFetch: vi.fn(),
}))

import { authorizedFetch } from '../../lib/session'

const mockedFetch = vi.mocked(authorizedFetch)

function ok(body: unknown): Response {
  return new Response(JSON.stringify(body), { status: 200 })
}

beforeEach(() => {
  vi.clearAllMocks()
})

describe('getAttachedDocument', () => {
  it('reads the document the server names, narrowed to what the chip needs', async () => {
    mockedFetch.mockResolvedValue(
      ok({
        id: 3,
        name: 'a.pdf',
        chunks_indexed: 12,
        created_at: '2026-08-06T00:00:00Z',
        status: 'indexing',
      }),
    )

    const attached = await getAttachedDocument(1)

    expect(mockedFetch).toHaveBeenCalledWith('/conversations/1/document')
    expect(attached).toEqual({ id: 3, name: 'a.pdf', status: 'indexing' })
  })

  it('reads a missing status as ready', async () => {
    // A backend older than the field treated every row as searchable.
    mockedFetch.mockResolvedValue(ok({ id: 3, name: 'a.pdf' }))

    expect(await getAttachedDocument(1)).toEqual({ id: 3, name: 'a.pdf', status: 'ready' })
  })

  it('refuses a status it does not know', async () => {
    mockedFetch.mockResolvedValue(ok({ id: 3, name: 'a.pdf', status: 'queued' }))

    await expect(getAttachedDocument(1)).rejects.toThrow('Document: unknown status "queued"')
  })

  it('reads a null body as no attachment', async () => {
    mockedFetch.mockResolvedValue(ok(null))

    expect(await getAttachedDocument(1)).toBeNull()
  })

  it('refuses a body without the fields the chip needs', async () => {
    mockedFetch.mockResolvedValue(ok({ name: 'a.pdf' }))

    await expect(getAttachedDocument(1)).rejects.toThrow('missing "id"')
  })

  it('raises the server status for a failure, so callers can read it', async () => {
    mockedFetch.mockResolvedValue(new Response('{"detail":"nope"}', { status: 404 }))

    const error = await getAttachedDocument(1).then(
      () => null,
      (err: unknown) => err,
    )

    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBe(404)
  })
})
describe('sendFeedback', () => {
  it('posts conversation id and score, swallowing nothing on success', async () => {
    // 204 No Content; success means resolving, not reading any body.
    mockedFetch.mockResolvedValue(new Response(null, { status: 204 }))

    await sendFeedback(7, 1)

    expect(mockedFetch).toHaveBeenCalledTimes(1)
    const [url, init] = mockedFetch.mock.calls[0] ?? []
    expect(url).toBe('/feedback/')
    expect(init?.method).toBe('POST')
    expect(init?.headers).toEqual({ 'Content-Type': 'application/json' })
    expect(JSON.parse(String(init?.body))).toEqual({ conversation_id: 7, score: 1 })
  })

  it('posts score 0 for thumbs down', async () => {
    mockedFetch.mockResolvedValue(new Response(null, { status: 204 }))

    await sendFeedback(7, 0)

    const [, init] = mockedFetch.mock.calls[0] ?? []
    expect(JSON.parse(String(init?.body))).toEqual({ conversation_id: 7, score: 0 })
  })

  it('forwards an abort signal', async () => {
    mockedFetch.mockResolvedValue(new Response(null, { status: 204 }))
    const controller = new AbortController()

    await sendFeedback(7, 1, controller.signal)

    const [, init] = mockedFetch.mock.calls[0] ?? []
    expect(init?.signal).toBe(controller.signal)
  })

  it('throws ApiError with the server status when not ok', async () => {
    mockedFetch.mockResolvedValue(new Response(null, { status: 404 }))

    const error = await sendFeedback(7, 1).then(
      () => null,
      (err: unknown) => err,
    )

    expect(error).toBeInstanceOf(ApiError)
    expect((error as ApiError).status).toBe(404)
    expect((error as ApiError).message).toBe('Could not record feedback')
  })
})
