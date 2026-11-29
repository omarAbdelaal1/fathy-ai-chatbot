import React from 'react';
import { PlusCircle, AlertTriangle, RotateCcw, X, MessageSquare } from 'lucide-react';
import { useChatSession } from './hooks/useChatSession';
import { ChatWorkspace } from './components/ChatWorkspace';
import { MessageComposer } from './components/MessageComposer';
import { ContextPanel } from './components/ContextPanel';

export const App: React.FC = () => {
  const {
    messages,
    pendingUserMessage,
    streamingText,
    context,
    storageBackend,
    sessionIdleMinutes,
    draft,
    setDraft,
    isGenerating,
    error,
    clearError,
    sendMessage,
    stopGenerating,
    retryLast,
    startNewChat,
  } = useChatSession();

  const canRetry = Boolean(error && !isGenerating && draft.trim() && error.code !== 'INVALID_INPUT');

  return (
    <div className="app-container">
      <header className="app-header">
        <div className="app-title-group">
          <div className="brand-row">
            <span className="brand-badge" aria-hidden="true">
              <MessageSquare size={16} />
            </span>
            <div>
              <h1>Fathy</h1>
              <p>
                Stateful AI Assistant • Live Streaming &amp;{' '}
                {storageBackend === 'postgres' ? 'PostgreSQL JSONB Context' : 'In-Memory Context'}
              </p>
            </div>
          </div>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="btn-secondary"
            onClick={startNewChat}
            aria-label="Start new chat session"
          >
            <PlusCircle size={15} aria-hidden="true" />
            <span>New chat</span>
          </button>
        </div>
      </header>

      <ContextPanel
        context={context}
        storageBackend={storageBackend}
        sessionIdleMinutes={sessionIdleMinutes}
      />

      {error && (
        <div className="error-banner" role="alert">
          <div className="error-header">
            <span className="error-title">
              <AlertTriangle size={16} aria-hidden="true" />
              {error.code}
            </span>
            <div className="error-actions">
              {canRetry && (
                <button
                  type="button"
                  className="btn-retry"
                  onClick={retryLast}
                  aria-label="Retry"
                >
                  <RotateCcw size={13} aria-hidden="true" />
                  <span>Retry</span>
                </button>
              )}
              <button
                type="button"
                className="btn-dismiss"
                onClick={clearError}
                aria-label="Dismiss error"
              >
                <X size={16} aria-hidden="true" />
              </button>
            </div>
          </div>
          <p>{error.message}</p>
        </div>
      )}

      <ChatWorkspace
        messages={messages}
        pendingUserMessage={pendingUserMessage}
        streamingText={streamingText}
        isGenerating={isGenerating}
        context={context}
        onSampleClick={(sample) => setDraft(sample)}
      />

      <MessageComposer
        draft={draft}
        setDraft={setDraft}
        onSend={sendMessage}
        onStop={stopGenerating}
        isGenerating={isGenerating}
        maxChars={4000}
      />
    </div>
  );
};

export default App;
