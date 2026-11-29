import { useState, useEffect, useRef, useCallback } from 'react';
import { api, ApiClientError } from '../api/client';
import { Message, ContextMetadata, StorageBackend } from '../types';

const SESSION_STORAGE_KEY = 'fathy_session_id';
const DRAFT_STORAGE_KEY = 'fathy_draft';

function readUrlSessionId(): string | null {
  try {
    const params = new URLSearchParams(window.location.search);
    const value = params.get('session_id')?.trim();
    return value || null;
  } catch {
    return null;
  }
}

function syncUrlSessionId(id: string | null): void {
  try {
    const url = new URL(window.location.href);
    if (id) {
      url.searchParams.set('session_id', id);
    } else {
      url.searchParams.delete('session_id');
    }
    const nextPath = `${url.pathname}${url.search}${url.hash}`;
    const currentPath = `${window.location.pathname}${window.location.search}${window.location.hash}`;
    if (nextPath !== currentPath) {
      window.history.replaceState(null, '', nextPath);
    }
  } catch {
    // Ignore history restrictions in non-browser contexts
  }
}

export interface ChatError {
  code: string;
  message: string;
  details?: Record<string, unknown> | null;
}

export function useChatSession() {
  const initialStoredId = readUrlSessionId() || sessionStorage.getItem(SESSION_STORAGE_KEY);
  const [sessionId, setSessionId] = useState<string | null>(initialStoredId);
  const activeSessionIdRef = useRef<string | null>(initialStoredId);

  const [messages, setMessages] = useState<Message[]>([]);
  const [pendingUserMessage, setPendingUserMessage] = useState<Message | null>(null);
  const pendingUserRef = useRef<Message | null>(null);
  const [streamingText, setStreamingText] = useState<string>('');
  const [context, setContext] = useState<ContextMetadata | null>(null);
  const [storageBackend, setStorageBackend] = useState<StorageBackend>('memory');
  const storageBackendRef = useRef<StorageBackend>('memory');
  const [sessionIdleMinutes, setSessionIdleMinutes] = useState<number>(30);
  const [draft, setDraftState] = useState<string>(() => {
    return sessionStorage.getItem(DRAFT_STORAGE_KEY) || '';
  });
  const draftRef = useRef<string>(draft);
  const [isGenerating, setIsGenerating] = useState(false);
  const [error, setError] = useState<ChatError | null>(null);

  // Generation counter prevents stale deltas, responses, or delayed errors from updating UI after "New chat"
  const generationRef = useRef<number>(0);
  const abortControllerRef = useRef<AbortController | null>(null);
  const initInFlightRef = useRef<Promise<void> | null>(null);

  const applyStorageInfo = useCallback(
    (backend?: StorageBackend | null, idleMinutes?: number | null) => {
      if (backend === 'memory' || backend === 'postgres') {
        storageBackendRef.current = backend;
        setStorageBackend(backend);
      }
      if (typeof idleMinutes === 'number' && idleMinutes >= 0) {
        setSessionIdleMinutes(idleMinutes);
      }
    },
    []
  );

  const updateActiveSessionId = useCallback((id: string | null) => {
    activeSessionIdRef.current = id;
    setSessionId(id);
    if (id) {
      sessionStorage.setItem(SESSION_STORAGE_KEY, id);
    } else {
      sessionStorage.removeItem(SESSION_STORAGE_KEY);
    }
    syncUrlSessionId(id);
  }, []);

  const setDraft = useCallback((text: string) => {
    draftRef.current = text;
    setDraftState(text);
    if (text) {
      sessionStorage.setItem(DRAFT_STORAGE_KEY, text);
    } else {
      sessionStorage.removeItem(DRAFT_STORAGE_KEY);
    }
  }, []);

  const setPendingTurn = useCallback((msg: Message | null) => {
    pendingUserRef.current = msg;
    setPendingUserMessage(msg);
  }, []);

  // Initialize or restore session via ?session_id= or sessionStorage (deduplicated across StrictMode)
  const initSession = useCallback(async () => {
    if (initInFlightRef.current) {
      return initInFlightRef.current;
    }
    const capturedGen = generationRef.current;
    const run = (async () => {
      const existingId = readUrlSessionId() || sessionStorage.getItem(SESSION_STORAGE_KEY);

      if (existingId) {
        try {
          const snapshot = await api.getSession(existingId);
          if (generationRef.current !== capturedGen) return;
          applyStorageInfo(snapshot.storage_backend, snapshot.session_idle_minutes);
          updateActiveSessionId(snapshot.session_id);
          setMessages(snapshot.messages);
          setContext(snapshot.context);
          return;
        } catch (err: unknown) {
          if (generationRef.current !== capturedGen) return;
          updateActiveSessionId(null);
          if (
            err instanceof ApiClientError &&
            (err.code === 'SESSION_NOT_FOUND' || err.code === 'SESSION_EXPIRED')
          ) {
            setError({
              code: err.code,
              message: 'Your previous session could not be restored or has expired. Started a fresh session.',
            });
          }
        }
      }

      try {
        const res = await api.createSession();
        if (generationRef.current !== capturedGen) return;
        applyStorageInfo(res.storage_backend, res.session_idle_minutes);
        updateActiveSessionId(res.session_id);
        setMessages([]);
        setContext(null);
      } catch (err: unknown) {
        if (generationRef.current !== capturedGen) return;
        const msg = err instanceof Error ? err.message : 'Failed to initialize session';
        setError({ code: 'INIT_FAILED', message: msg });
      }
    })();

    initInFlightRef.current = run;
    try {
      await run;
    } finally {
      if (initInFlightRef.current === run) {
        initInFlightRef.current = null;
      }
    }
  }, [applyStorageInfo, updateActiveSessionId]);

  useEffect(() => {
    initSession();
  }, [initSession]);

  // "New chat" handler — preserves unsent/in-flight prompt while invalidating prior session and generation
  const startNewChat = useCallback(async () => {
    generationRef.current += 1;
    const capturedGen = generationRef.current;

    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }

    const inFlightPrompt = pendingUserRef.current?.content;
    if (!draftRef.current.trim() && inFlightPrompt) {
      setDraft(inFlightPrompt);
    }

    const oldId = activeSessionIdRef.current;
    updateActiveSessionId(null);
    setPendingTurn(null);
    setStreamingText('');
    setIsGenerating(false);
    setError(null);
    setMessages([]);
    setContext(null);

    if (oldId) {
      api.deleteSession(oldId).catch(() => {});
    }

    try {
      const res = await api.createSession();
      if (generationRef.current !== capturedGen) return;
      applyStorageInfo(res.storage_backend, res.session_idle_minutes);
      updateActiveSessionId(res.session_id);
    } catch (err: unknown) {
      if (generationRef.current !== capturedGen) return;
      const msg = err instanceof Error ? err.message : 'Failed to create new chat session';
      setError({ code: 'NEW_CHAT_FAILED', message: msg });
    }
  }, [applyStorageInfo, updateActiveSessionId, setDraft, setPendingTurn]);

  const stopGenerating = useCallback(() => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
    }
  }, []);

  // Send message handler — displays optimistic user bubble and streams deltas, rolling back cleanly on failure/abort
  const sendMessage = useCallback(
    async (rawContent: string) => {
      const content = rawContent.trim();
      if (!content) return;

      const capturedGen = generationRef.current;
      let activeSessionId = activeSessionIdRef.current;

      if (!activeSessionId) {
        try {
          const fresh = await api.createSession();
          if (generationRef.current !== capturedGen) return;
          activeSessionId = fresh.session_id;
          updateActiveSessionId(fresh.session_id);
        } catch (err: unknown) {
          if (generationRef.current !== capturedGen) return;
          const msg = err instanceof Error ? err.message : 'Session initialization failed';
          setError({ code: 'SESSION_INIT_ERROR', message: msg });
          return;
        }
      }

      const capturedSessionId = activeSessionId;
      const requestId =
        typeof crypto !== 'undefined' && crypto.randomUUID
          ? crypto.randomUUID()
          : `req-${Date.now()}-${Math.random().toString(36).slice(2)}`;

      const controller = new AbortController();
      abortControllerRef.current = controller;

      // Keep prompt backed up in sessionStorage while displaying it optimistically in the conversation
      draftRef.current = '';
      setDraftState('');
      sessionStorage.setItem(DRAFT_STORAGE_KEY, content);

      setPendingTurn({
        role: 'user',
        content,
        timestamp: new Date().toISOString(),
      });
      setStreamingText('');
      setIsGenerating(true);
      setError(null);

      try {
        const response = await api.sendMessageStream(capturedSessionId, requestId, content, {
          signal: controller.signal,
          onDelta: (delta: string) => {
            if (generationRef.current !== capturedGen || activeSessionIdRef.current !== capturedSessionId) {
              return;
            }
            setStreamingText((prev) => prev + delta);
          },
        });

        if (generationRef.current !== capturedGen || activeSessionIdRef.current !== capturedSessionId) {
          return;
        }

        setPendingTurn(null);
        setStreamingText('');
        setMessages((prev) => [...prev, response.user_message, response.model_message]);
        setContext(response.context);
        setDraft(''); // Clear backup draft only on transactional commit
      } catch (err: unknown) {
        if (generationRef.current !== capturedGen || activeSessionIdRef.current !== capturedSessionId) {
          return;
        }

        // Atomic UI rollback: remove pending optimistic turn & restore prompt to composer draft
        setPendingTurn(null);
        setStreamingText('');
        setDraft(content);

        if (err instanceof ApiClientError) {
          if (err.code === 'SESSION_NOT_FOUND' || err.code === 'SESSION_EXPIRED') {
            setMessages([]);
            setContext(null);
            const storeLabel =
              storageBackendRef.current === 'postgres'
                ? 'persistent PostgreSQL session'
                : 'volatile in-memory history';
            setError({
              code: err.code,
              message: `Your ${storeLabel} expired or was cleared. A fresh session has been created, and your draft was restored.`,
            });
            try {
              const newSession = await api.createSession();
              if (generationRef.current === capturedGen) {
                applyStorageInfo(newSession.storage_backend, newSession.session_idle_minutes);
                updateActiveSessionId(newSession.session_id);
              }
            } catch {
              if (generationRef.current === capturedGen) {
                updateActiveSessionId(null);
              }
            }
          } else if (err.code === 'TOKEN_BUDGET_EXHAUSTED') {
            setError({
              code: 'TOKEN_BUDGET_EXHAUSTED',
              message:
                'Fathy reached the output token limit while reasoning before completing a response. ' +
                'Increase the output token budget on the server or try a shorter prompt.',
              details: err.details,
            });
          } else if (err.code === 'PROVIDER_UNAVAILABLE') {
            setError({
              code: 'PROVIDER_UNAVAILABLE',
              message:
                'Fathy is temporarily unavailable due to high demand (503). Your draft has been kept—please retry in a moment.',
              details: err.details,
            });
          } else {
            setError({
              code: err.code,
              message: err.message,
              details: err.details,
            });
          }
        } else if (err instanceof Error && err.name === 'AbortError') {
          setError(null);
        } else if (err instanceof Error) {
          setError({
            code: 'NETWORK_ERROR',
            message: err.message || 'Network request failed. Your draft has been kept for retry.',
          });
        }
      } finally {
        if (generationRef.current === capturedGen && activeSessionIdRef.current === capturedSessionId) {
          setIsGenerating(false);
          if (abortControllerRef.current === controller) {
            abortControllerRef.current = null;
          }
        }
      }
    },
    [setDraft, setPendingTurn, updateActiveSessionId]
  );

  const retryLast = useCallback(() => {
    const candidate = draftRef.current.trim();
    if (candidate && !isGenerating) {
      sendMessage(candidate);
    }
  }, [isGenerating, sendMessage]);

  const clearError = useCallback(() => setError(null), []);

  return {
    sessionId,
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
  };
}
