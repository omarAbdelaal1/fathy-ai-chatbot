import React, { useState } from 'react';
import { ChevronDown, ChevronUp, Database, Info } from 'lucide-react';
import { ContextMetadata, StorageBackend } from '../types';

interface ContextPanelProps {
  context: ContextMetadata | null;
  storageBackend?: StorageBackend;
  sessionIdleMinutes?: number;
}

export const ContextPanel: React.FC<ContextPanelProps> = ({
  context,
  storageBackend = 'memory',
  sessionIdleMinutes = 30,
}) => {
  const [isOpen, setIsOpen] = useState(false);

  if (!context) return null;

  const isPostgres = storageBackend === 'postgres';
  const idleText =
    sessionIdleMinutes === 0
      ? 'Idle expiry disabled (retained until explicitly deleted).'
      : `Expires after ${sessionIdleMinutes} minutes of inactivity.`;

  return (
    <section className="context-panel" aria-label="Session Memory Context Panel">
      <button
        type="button"
        className="context-toggle-btn"
        onClick={() => setIsOpen((prev) => !prev)}
        aria-expanded={isOpen}
      >
        <span style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap', textAlign: 'left' }}>
          <Database size={14} aria-hidden="true" />
          <strong>Session Memory &amp; Context Budget</strong>
          <span>
            ({context.last_successful_prompt_tokens} / {context.configured_input_budget} tokens |{' '}
            {context.retained_complete_turns} turns retained)
          </span>
        </span>
        {isOpen ? <ChevronUp size={16} aria-hidden="true" /> : <ChevronDown size={16} aria-hidden="true" />}
      </button>

      {isOpen && (
        <div className="context-body">
          <div className="metric-card">
            <div className="metric-title">Last-Request Prompt Tokens</div>
            <div className="metric-value">{context.last_successful_prompt_tokens}</div>
            <div className="metric-note">
              Includes system instruction, retained history, and current user message (excludes generated reply).
            </div>
          </div>

          <div className="metric-card">
            <div className="metric-title">Input Budget Setting</div>
            <div className="metric-value">{context.configured_input_budget.toLocaleString()}</div>
            <div className="metric-note">Application ceiling for candidate prompt context.</div>
          </div>

          <div className="metric-card">
            <div className="metric-title">Max Output Ceiling</div>
            <div className="metric-value">{context.configured_max_output_tokens}</div>
            <div className="metric-note">Combined budget for internal reasoning + visible reply.</div>
          </div>

          <div className="metric-card">
            <div className="metric-title">Retained Turns / Pruned</div>
            <div className="metric-value">
              {context.retained_complete_turns} {context.retained_complete_turns === 1 ? 'turn' : 'turns'}
              {context.pairs_pruned_on_request > 0 && (
                <span style={{ color: '#facc15', fontSize: '0.85rem', marginLeft: '0.4rem' }}>
                  ({context.pairs_pruned_on_request}{' '}
                  {context.pairs_pruned_on_request === 1 ? 'pair' : 'pairs'} pruned)
                </span>
              )}
            </div>
            <div className="metric-note">
              Strict FIFO whole-pair pruning drops oldest pairs when budget is exceeded and can forget earlier facts.
            </div>
          </div>

          {context.finish_reason && (
            <div className="metric-card">
              <div className="metric-title">Provider Finish Reason</div>
              <div className="metric-value" style={{ fontSize: '0.95rem' }}>
                {context.finish_reason}
              </div>
              <div className="metric-note">
                Status reported by response completion metadata.
              </div>
            </div>
          )}

          <div className="metric-card">
            <div className="metric-title">Assistant</div>
            <div className="metric-value" style={{ fontSize: '0.95rem' }}>
              Fathy • {isPostgres ? 'PostgreSQL (JSONB)' : 'In-Memory RAM'}
            </div>
            <div className="metric-note">
              {isPostgres
                ? 'Active FIFO window cached in RAM fast path and persisted to PostgreSQL JSONB.'
                : 'Live SSE streaming conversation in server RAM.'}
            </div>
          </div>

          <div className="metric-card" style={{ gridColumn: '1 / -1' }}>
            <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'flex-start' }}>
              <Info size={16} style={{ color: '#60a5fa', flexShrink: 0, marginTop: '2px' }} aria-hidden="true" />
              <p style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
                {isPostgres ? (
                  <>
                    <strong>PostgreSQL (JSONB) Persistence:</strong> The active FIFO-retained window persists per{' '}
                    <code>session_id</code> so reloads resume automatically. {idleText}
                  </>
                ) : (
                  <>
                    <strong>Volatile RAM History:</strong> Conversation memory lives exclusively in backend RAM (no
                    database) and disappears on server restart. {idleText}
                  </>
                )}
              </p>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
