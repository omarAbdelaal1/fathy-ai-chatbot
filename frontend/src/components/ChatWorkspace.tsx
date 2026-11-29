import React, { useEffect, useRef, useState } from 'react';
import { MessageItem } from './MessageItem';
import { Message, ContextMetadata } from '../types';
import { MessageSquare, Scissors, ArrowDown } from 'lucide-react';

interface ChatWorkspaceProps {
  messages: Message[];
  pendingUserMessage: Message | null;
  streamingText: string;
  isGenerating: boolean;
  context: ContextMetadata | null;
  onSampleClick: (text: string) => void;
}

export const ChatWorkspace: React.FC<ChatWorkspaceProps> = ({
  messages,
  pendingUserMessage,
  streamingText,
  isGenerating,
  context,
  onSampleClick,
}) => {
  const scrollRef = useRef<HTMLDivElement>(null);
  const isNearBottomRef = useRef(true);
  const [showJumpToLatest, setShowJumpToLatest] = useState(false);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    if (el.clientHeight === 0) {
      isNearBottomRef.current = true;
      setShowJumpToLatest(false);
      return;
    }
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    const nearBottom = distance < 96;
    isNearBottomRef.current = nearBottom;
    setShowJumpToLatest(!nearBottom);
  };

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    if (isNearBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [messages, pendingUserMessage, streamingText, isGenerating]);

  const jumpToLatest = () => {
    const el = scrollRef.current;
    if (!el) return;
    isNearBottomRef.current = true;
    el.scrollTop = el.scrollHeight;
    setShowJumpToLatest(false);
  };

  const pairsPruned = context?.pairs_pruned_on_request || 0;
  const isEmpty = messages.length === 0 && !pendingUserMessage && !isGenerating;

  return (
    <div className="chat-workspace-shell">
      <main
        className="chat-workspace"
        ref={scrollRef}
        onScroll={handleScroll}
        role="log"
        aria-live="polite"
      >
        {pairsPruned > 0 && (
          <div className="pruning-toast" role="status">
            <Scissors size={14} aria-hidden="true" />
            <span>
              Context budget reached: <strong>{pairsPruned}</strong> oldest complete conversation turn
              {pairsPruned > 1 ? 's were' : ' was'} pruned via FIFO.
            </span>
          </div>
        )}

        {isEmpty ? (
          <div className="empty-state">
            <div className="empty-icon" aria-hidden="true">
              <MessageSquare size={28} />
            </div>
            <h2>Chat with Fathy</h2>
            <p>
              Stateful conversations with real-time streaming responses and sliding FIFO context management.
            </p>
            <ul>
              <li>
                <strong>Step 1 (State Initialization):</strong> Tell Fathy your name.
              </li>
              <li>
                <strong>Step 2 (Context Distraction):</strong> Ask for a short poem or table.
              </li>
              <li>
                <strong>Step 3 (State Extraction):</strong> Ask &quot;What is my name?&quot; to verify recall.
              </li>
            </ul>
            <div className="starter-chips">
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onSampleClick('My name is Vipin.')}
              >
                &quot;My name is Vipin.&quot;
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onSampleClick('Write a short poem about tech.')}
              >
                &quot;Write a short poem about tech.&quot;
              </button>
              <button
                type="button"
                className="btn-secondary"
                onClick={() => onSampleClick('What is my name?')}
              >
                &quot;What is my name?&quot;
              </button>
            </div>
          </div>
        ) : (
          <>
            {messages.map((msg, index) => (
              <MessageItem key={`${msg.timestamp}-${index}`} message={msg} />
            ))}
            {pendingUserMessage && (
              <MessageItem
                key={`pending-user-${pendingUserMessage.timestamp}`}
                message={pendingUserMessage}
              />
            )}
          </>
        )}

        {isGenerating && streamingText ? (
          <MessageItem
            key="streaming-fathy"
            message={{
              role: 'assistant',
              content: streamingText,
              timestamp: new Date().toISOString(),
            }}
            isStreaming
          />
        ) : (
          isGenerating && (
            <div className="message-row assistant" aria-busy="true">
              <div className="message-header">
                <span>Fathy</span> • <span>Thinking</span>
              </div>
              <div className="message-bubble thinking-bubble">
                <div className="typing-dots" aria-hidden="true">
                  <span />
                  <span />
                  <span />
                </div>
                <span className="thinking-label">Fathy is thinking...</span>
              </div>
            </div>
          )
        )}
      </main>

      {showJumpToLatest && (
        <button
          type="button"
          className="scroll-bottom-btn"
          onClick={jumpToLatest}
          aria-label="Jump to latest message"
        >
          <ArrowDown size={15} aria-hidden="true" />
          <span>Latest</span>
        </button>
      )}
    </div>
  );
};
