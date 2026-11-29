import React, { useRef, useEffect, useState } from 'react';
import { Send, Square } from 'lucide-react';

interface MessageComposerProps {
  draft: string;
  setDraft: (val: string) => void;
  onSend: (content: string) => void;
  onStop: () => void;
  isGenerating: boolean;
  maxChars?: number;
}

export const MessageComposer: React.FC<MessageComposerProps> = ({
  draft,
  setDraft,
  onSend,
  onStop,
  isGenerating,
  maxChars = 4000,
}) => {
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const [isComposing, setIsComposing] = useState(false);

  useEffect(() => {
    if (!isGenerating && textareaRef.current) {
      textareaRef.current.focus();
    }
  }, [isGenerating]);

  // Smoothly auto-resize composer height up to CSS max-height
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [draft]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    // IME safety: avoid sending while IME composition is active
    if (isComposing || e.nativeEvent.isComposing) return;

    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      if (!isGenerating) {
        handleSubmit();
      }
    }
  };

  const handleSubmit = () => {
    const trimmed = draft.trim();
    if (trimmed && !isGenerating && draft.length <= maxChars) {
      onSend(trimmed);
    }
  };

  const remainingChars = maxChars - draft.length;
  const isOverLimit = remainingChars < 0;

  return (
    <div className="composer-container" role="region" aria-label="Message Composer">
      <div className="composer-box">
        <textarea
          ref={textareaRef}
          className="composer-textarea"
          placeholder="Message Fathy... (Shift+Enter for newline)"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onKeyDown={handleKeyDown}
          onCompositionStart={() => setIsComposing(true)}
          onCompositionEnd={() => setIsComposing(false)}
          rows={2}
          aria-label="Message Input"
        />
        {isGenerating ? (
          <button
            type="button"
            className="btn-stop"
            onClick={onStop}
            aria-label="Stop generating"
          >
            <Square size={15} aria-hidden="true" />
          </button>
        ) : (
          <button
            type="button"
            className="btn-primary"
            onClick={handleSubmit}
            disabled={!draft.trim() || isOverLimit}
            aria-label="Send message"
          >
            <Send size={16} aria-hidden="true" />
          </button>
        )}
      </div>
      <div className="composer-footer">
        <span>Enter to send, Shift+Enter for newline</span>
        <span style={{ color: isOverLimit ? '#f87171' : 'inherit' }}>
          {draft.length} / {maxChars}
        </span>
      </div>
    </div>
  );
};
