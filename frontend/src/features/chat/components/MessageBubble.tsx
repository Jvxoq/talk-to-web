import { memo } from 'react'
import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { ExternalLink, ThumbsDown, ThumbsUp } from 'lucide-react'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import { springs } from '../../../lib/motion'
import { normalizeStreamingMarkdown } from '../markdown'
import { summarizingText } from '../summarizing'
import type { Message, Source, ToolActivity } from '../types'
import { formatDuration, formatTokens } from '../usage'
import { TypingDots } from './TypingDots'

interface MessageBubbleProps {
  message: Message
  /** The assistant turn is still filling in — render the thinking state. */
  pending: boolean
  /** One thumbs up/down on a completed assistant turn. One vote per turn. */
  onFeedback: (messageId: string, score: 1 | 0) => void
}

/** `search_web` -> `Search web`. Used to build a label when there's no `summary`. */
function toolLabel(name: string): string {
  return name
    .split('_')
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ')
}

/**
 * The chip's text carries the state, not just its color — a screen reader (or
 * a colorblind reader) gets "failed" or "done" from the words alone.
 */
function toolChipText(tool: ToolActivity): string {
  switch (tool.status) {
    case 'start':
      return tool.summary ?? `${toolLabel(tool.name)}…`
    case 'ok':
      return `${toolLabel(tool.name)} done`
    case 'failed':
      return `${toolLabel(tool.name)} failed`
  }
}

/**
 * Every source behind this turn's tool calls, deduplicated across tools and
 * across repeat calls to the same one.
 *
 * Keyed by URL when there is one, by label otherwise - two different
 * documents can share no other identity, but two web results never share a
 * URL.
 */
function collectSources(tools: ToolActivity[] | undefined): Source[] {
  if (!tools) return []
  const seen = new Map<string, Source>()
  for (const tool of tools) {
    for (const source of tool.sources ?? []) {
      seen.set(source.url ?? source.label, source)
    }
  }
  return [...seen.values()]
}

// Hoisted so the Motion prop is a stable reference across streaming renders.
const PRESS_SCALE = { scale: 0.96 }

// Memoised because every delta re-renders the whole transcript, and reparsing
// the markdown of settled turns on each token is the expensive part of that.
// `tools` fits this untouched: useChat only ever replaces `message` with a
// fresh object (never mutates it in place), so the default shallow prop
// comparison still short-circuits every render that didn't touch this turn.
export const MessageBubble = memo(function MessageBubble({
  message,
  pending,
  onFeedback,
}: MessageBubbleProps) {
  const reduce = useReducedMotion()
  const isUser = message.role === 'user'
  const renderMarkdown = message.role === 'assistant' && !message.error
  const markdownSource = pending
    ? normalizeStreamingMarkdown(message.content)
    : message.content
  const sources = message.role === 'assistant' ? collectSources(message.tools) : []
  const summarizing = message.role === 'assistant' ? message.summarizing : undefined
  const hasChips = summarizing !== undefined || (message.tools?.length ?? 0) > 0
  // Only a finished, successful, non-empty answer can be rated; nothing to
  // judge before the reply exists.
  const canRate = !isUser && !message.error && !pending && message.content.length > 0
  // One vote per turn: once `feedback` is set both controls lock.
  const rated = message.feedback !== undefined

  return (
    // Fade up out of nothing — the soft-arrival entrance, y only.
    <motion.div
      className={`message ${message.role}`}
      initial={{ opacity: 0, y: reduce ? 0 : 12 }}
      animate={{ opacity: 1, y: 0 }}
      transition={springs.card}
    >
      <span className="message-role">{isUser ? 'You' : 'Assistant'}</span>
      {hasChips && (
        // Polite, and separate from the transcript's own (deliberately
        // unannounced) log region — tool chips change a handful of times per
        // turn, not once per token, so announcing them doesn't spam.
        <div className="tool-chips" aria-live="polite">
          <AnimatePresence initial={false}>
            {/* First in the row, because it happens before any tool call this
                turn makes and reads as the reason the reply has not started. */}
            {summarizing && (
              <motion.span
                key="summarizing"
                className={`tool-chip is-${summarizing.status === 'start' ? 'start' : 'ok'}`}
                initial={{ opacity: 0, y: reduce ? 0 : 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: reduce ? 0 : -6 }}
                transition={springs.card}
              >
                {summarizingText(summarizing)}
              </motion.span>
            )}
            {(message.tools ?? []).map((tool) => (
              <motion.span
                key={tool.name}
                className={`tool-chip is-${tool.status}`}
                initial={{ opacity: 0, y: reduce ? 0 : 6 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0, y: reduce ? 0 : -6 }}
                transition={springs.card}
              >
                {toolChipText(tool)}
              </motion.span>
            ))}
          </AnimatePresence>
        </div>
      )}
      {/* Announced once when it lands: the transcript is a `role="log"`, which
          a screen reader reads politely and may not surface at all mid-stream,
          and a refusal is the one turn the user has to act on. */}
      <div
        className={`bubble${message.error ? ' error' : ''}`}
        role={message.error ? 'alert' : undefined}
      >
        {message.content ? (
          renderMarkdown ? (
            <div className="markdown">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>{markdownSource}</ReactMarkdown>
            </div>
          ) : (
            message.content
          )
        ) : pending ? (
          <TypingDots />
        ) : null}
      </div>
      {sources.length > 0 && (
        // A RAG answer with no visible source doesn't read as RAG - this is
        // what turns "the model said so" into "here is what it read."
        <ul className="source-list" aria-label="Sources">
          {sources.map((source) => (
            <li key={source.url ?? source.label}>
              {source.url ? (
                <a
                  className="source-chip"
                  href={source.url}
                  target="_blank"
                  rel="noreferrer"
                  title={source.label}
                >
                  <span className="source-chip-label">{source.label}</span>
                  <ExternalLink strokeWidth={1.5} aria-hidden="true" />
                </a>
              ) : (
                <span className="source-chip" title={source.label}>
                  <span className="source-chip-label">{source.label}</span>
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
      {message.usage && !pending && (
        // Quiet, dev-facing detail — plain text, not a chip with a border like
        // tool/source chips, so it reads as a footnote rather than a headline.
        <span className="usage-note" title={message.usage.model}>
          {message.usage.model} · {formatTokens(message.usage)} ·{' '}
          {formatDuration(message.usage)}
        </span>
      )}
      {canRate && (
        // Quiet, footnote-level pair. `aria-pressed` carries the state, not
        // just the accent color.
        <div className="feedback-actions">
          <motion.button
            type="button"
            className={`feedback-button${message.feedback === 1 ? ' is-active' : ''}`}
            aria-label="Rate this answer up"
            aria-pressed={message.feedback === 1}
            disabled={rated}
            onClick={() => onFeedback(message.id, 1)}
            transition={springs.press}
            whileTap={reduce || rated ? undefined : PRESS_SCALE}
          >
            <ThumbsUp size={14} strokeWidth={1.5} aria-hidden="true" />
          </motion.button>
          <motion.button
            type="button"
            className={`feedback-button${message.feedback === 0 ? ' is-active' : ''}`}
            aria-label="Rate this answer down"
            aria-pressed={message.feedback === 0}
            disabled={rated}
            onClick={() => onFeedback(message.id, 0)}
            transition={springs.press}
            whileTap={reduce || rated ? undefined : PRESS_SCALE}
          >
            <ThumbsDown size={14} strokeWidth={1.5} aria-hidden="true" />
          </motion.button>
        </div>
      )}
    </motion.div>
  )
})
