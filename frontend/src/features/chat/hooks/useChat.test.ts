// @vitest-environment jsdom
// The hook owns React state, so it runs in jsdom via this per-file pragma.

import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { getConversation, type ConversationOut } from '../../../lib/conversation'
import { sendFeedback } from '../api'
import { useChat } from './useChat'

vi.mock('../../../lib/conversation', () => ({
  getConversation: vi.fn(),
  appendMessage: vi.fn(),
}))

vi.mock('../api', () => ({ streamChat: vi.fn(), sendFeedback: vi.fn() }))

const mockedGet = vi.mocked(getConversation)
const mockedSendFeedback = vi.mocked(sendFeedback)

function conversation(id: number, prompt: string): ConversationOut {
  return {
    id,
    title: `Chat ${id}`,
    model_type: 'test',
    messages: [{ id: id * 10, prompt_content: prompt, response_content: 'ok' }],
  }
}

/** A fetch the test resolves by hand, so it can choose the landing order. */
function deferred() {
  let resolve!: (value: ConversationOut) => void
  const promise = new Promise<ConversationOut>((r) => {
    resolve = r
  })
  return { promise, resolve }
}

afterEach(() => {
  vi.clearAllMocks()
})

describe('useChat history load', () => {
  it('ignores an older load of the same thread that lands after a newer one', async () => {
    const firstA = deferred()
    const b = deferred()
    const secondA = deferred()
    mockedGet
      .mockReturnValueOnce(firstA.promise)
      .mockReturnValueOnce(b.promise)
      .mockReturnValueOnce(secondA.promise)

    const { result, rerender } = renderHook((id: number) => useChat('test', id), {
      initialProps: 1,
    })
    rerender(2)
    rerender(1)

    await act(async () => {
      secondA.resolve(conversation(1, 'newer'))
      await secondA.promise
    })
    expect(result.current.messages[0]?.content).toBe('newer')
    expect(result.current.isLoading).toBe(false)

    await act(async () => {
      firstA.resolve(conversation(1, 'older'))
      b.resolve(conversation(2, 'other'))
      await Promise.all([firstA.promise, b.promise])
    })
    expect(result.current.messages[0]?.content).toBe('newer')
    expect(result.current.isLoading).toBe(false)
  })
})

describe('useChat rate', () => {
  /** Renders the hook on a one-turn thread and waits for history to land. */
  async function renderLoaded() {
    mockedGet.mockResolvedValue(conversation(1, 'hi'))
    const hook = renderHook(() => useChat('test', 1))
    await act(async () => {
      await Promise.resolve()
    })
    return hook
  }

  it('rating a message sets feedback and reports it to the server', async () => {
    mockedSendFeedback.mockResolvedValue(undefined)
    const { result } = await renderLoaded()

    await act(async () => {
      result.current.rate('10-assistant', 1)
      await Promise.resolve()
    })

    expect(result.current.messages.find((m) => m.id === '10-assistant')?.feedback).toBe(1)
    expect(mockedSendFeedback).toHaveBeenCalledWith(1, 1)
  })

  it('a failed POST clears the feedback back, silently', async () => {
    mockedSendFeedback.mockRejectedValue(new Error('nope'))
    const { result } = await renderLoaded()

    await act(async () => {
      result.current.rate('10-assistant', 0)
      await Promise.resolve()
    })

    expect(result.current.messages.find((m) => m.id === '10-assistant')?.feedback).toBeUndefined()
    expect(mockedSendFeedback).toHaveBeenCalledWith(1, 0)
  })
})
