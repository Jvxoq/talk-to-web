// @vitest-environment jsdom
// Component test: the feedback pair's rendering rules and click wiring.

import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { Message } from '../types'
import { MessageBubble } from './MessageBubble'

function assistant(overrides: Partial<Message> = {}): Message {
  return { id: 'a1', role: 'assistant', content: 'Hello there', ...overrides }
}

// vitest runs without globals, so RTL's auto-cleanup never registers.
afterEach(cleanup)

function renderBubble(message: Message, pending = false, onFeedback = vi.fn()) {
  render(<MessageBubble message={message} pending={pending} onFeedback={onFeedback} />)
  return onFeedback
}

describe('MessageBubble feedback', () => {
  it('renders thumbs up/down on a completed assistant answer', () => {
    renderBubble(assistant())

    const up = screen.getByRole('button', { name: 'Rate this answer up' })
    const down = screen.getByRole('button', { name: 'Rate this answer down' })
    expect(up.getAttribute('aria-pressed')).toBe('false')
    expect(down.getAttribute('aria-pressed')).toBe('false')
    expect((up as HTMLButtonElement).disabled).toBe(false)
    expect((down as HTMLButtonElement).disabled).toBe(false)
  })

  it('click calls onFeedback with the message id and the right score', () => {
    const onFeedback = renderBubble(assistant({ id: 'msg-9' }))

    fireEvent.click(screen.getByRole('button', { name: 'Rate this answer up' }))
    expect(onFeedback).toHaveBeenCalledWith('msg-9', 1)

    fireEvent.click(screen.getByRole('button', { name: 'Rate this answer down' }))
    expect(onFeedback).toHaveBeenCalledWith('msg-9', 0)
  })

  it('once rated, both buttons are disabled and the chosen one is active', () => {
    renderBubble(assistant({ feedback: 1 }))

    const up = screen.getByRole('button', { name: 'Rate this answer up' })
    const down = screen.getByRole('button', { name: 'Rate this answer down' })
    expect((up as HTMLButtonElement).disabled).toBe(true)
    expect((down as HTMLButtonElement).disabled).toBe(true)
    expect(up.className).toContain('is-active')
    expect(down.className).not.toContain('is-active')
    expect(up.getAttribute('aria-pressed')).toBe('true')
    expect(down.getAttribute('aria-pressed')).toBe('false')
  })

  it('marks thumbs down active when feedback is 0', () => {
    renderBubble(assistant({ feedback: 0 }))

    const up = screen.getByRole('button', { name: 'Rate this answer up' })
    const down = screen.getByRole('button', { name: 'Rate this answer down' })
    expect(down.className).toContain('is-active')
    expect(up.className).not.toContain('is-active')
    expect(down.getAttribute('aria-pressed')).toBe('true')
  })

  it('does not fire onFeedback on a disabled (already rated) button', () => {
    const onFeedback = renderBubble(assistant({ feedback: 1 }))

    fireEvent.click(screen.getByRole('button', { name: 'Rate this answer down' }))

    expect(onFeedback).not.toHaveBeenCalled()
  })

  it('is absent on user turns', () => {
    renderBubble({ id: 'u1', role: 'user', content: 'hi' })

    expect(screen.queryByRole('button', { name: /Rate this answer/ })).toBeNull()
  })

  it('is absent on error turns', () => {
    renderBubble(assistant({ error: true }))

    expect(screen.queryByRole('button', { name: /Rate this answer/ })).toBeNull()
  })

  it('is absent while pending', () => {
    renderBubble(assistant(), true)

    expect(screen.queryByRole('button', { name: /Rate this answer/ })).toBeNull()
  })

  it('is absent on an empty answer', () => {
    renderBubble(assistant({ content: '' }))

    expect(screen.queryByRole('button', { name: /Rate this answer/ })).toBeNull()
  })
})
