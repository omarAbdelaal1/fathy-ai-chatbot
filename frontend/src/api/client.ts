import {
  CreateSessionResponse,
  SessionSnapshot,
  SendMessageResponse,
  ApiErrorEnvelope,
  ApiErrorDetail,
} from '../types';

export class ApiClientError extends Error {
  code: string;
  status: number;
  details?: Record<string, unknown> | null;

  constructor(status: number, errorDetail: ApiErrorDetail) {
    super(errorDetail.message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = errorDetail.code;
    this.details = errorDetail.details;
  }
}

const ERROR_CODE_STATUS: Record<string, number> = {
  INVALID_INPUT: 400,
  CONTEXT_OVERFLOW: 400,
  SAFETY_BLOCKED: 400,
  SESSION_NOT_FOUND: 404,
  SESSION_EXPIRED: 409,
  REQUEST_ID_CONFLICT: 409,
  TOKEN_BUDGET_EXHAUSTED: 422,
  RATE_LIMIT_EXCEEDED: 429,
  PROVIDER_UNAVAILABLE: 503,
  SESSION_CAPACITY_EXCEEDED: 503,
  TIMEOUT: 504,
};

async function parseErrorDetail(res: Response): Promise<ApiErrorDetail> {
  try {
    const data = (await res.json()) as ApiErrorEnvelope;
    return (
      data.error || {
        code: `HTTP_${res.status}`,
        message: res.statusText || 'An unexpected server error occurred.',
      }
    );
  } catch {
    return {
      code: `HTTP_${res.status}`,
      message: res.statusText || 'Failed to parse server error response.',
    };
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    throw new ApiClientError(res.status, await parseErrorDetail(res));
  }
  return (await res.json()) as T;
}

export interface StreamCallbacks {
  onDelta?: (text: string) => void;
  signal?: AbortSignal;
}

export const api = {
  async createSession(): Promise<CreateSessionResponse> {
    const res = await fetch('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
    });
    return handleResponse<CreateSessionResponse>(res);
  },

  async getSession(sessionId: string): Promise<SessionSnapshot> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'GET',
    });
    return handleResponse<SessionSnapshot>(res);
  },

  async deleteSession(sessionId: string): Promise<void> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    });
    if (!res.ok && res.status !== 404) {
      await handleResponse(res);
    }
  },

  async sendMessage(
    sessionId: string,
    requestId: string,
    content: string,
    signal?: AbortSignal
  ): Promise<SendMessageResponse> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/messages`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        request_id: requestId,
        content: content,
      }),
      signal,
    });
    return handleResponse<SendMessageResponse>(res);
  },

  async sendMessageStream(
    sessionId: string,
    requestId: string,
    content: string,
    callbacks: StreamCallbacks = {}
  ): Promise<SendMessageResponse> {
    const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}/messages/stream`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify({
        request_id: requestId,
        content,
      }),
      signal: callbacks.signal,
    });

    if (!res.ok) {
      throw new ApiClientError(res.status, await parseErrorDetail(res));
    }

    const contentType = res.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
      return (await res.json()) as SendMessageResponse;
    }

    if (!res.body) {
      throw new Error('Streaming response body is unavailable.');
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder('utf-8');
    let buffer = '';
    let finalResponse: SendMessageResponse | null = null;

    const handleBlock = (rawBlock: string) => {
      if (!rawBlock.trim()) return;
      let eventName = 'message';
      const dataLines: string[] = [];

      for (const line of rawBlock.split('\n')) {
        if (line.startsWith('event:')) {
          eventName = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataLines.push(line.slice(5).trimStart());
        }
      }

      if (dataLines.length === 0) return;
      const rawData = dataLines.join('\n');

      if (eventName === 'delta') {
        const parsed = JSON.parse(rawData) as { text?: string };
        if (parsed.text) {
          callbacks.onDelta?.(parsed.text);
        }
      } else if (eventName === 'done') {
        finalResponse = JSON.parse(rawData) as SendMessageResponse;
      } else if (eventName === 'error') {
        const envelope = JSON.parse(rawData) as ApiErrorEnvelope;
        const detail = envelope.error || {
          code: 'STREAM_ERROR',
          message: 'Streaming request failed.',
        };
        const status = ERROR_CODE_STATUS[detail.code] ?? 502;
        throw new ApiClientError(status, detail);
      }
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (value) {
          buffer = (buffer + decoder.decode(value, { stream: !done })).replace(/\r\n/g, '\n');
          let splitIdx = buffer.indexOf('\n\n');
          while (splitIdx !== -1) {
            const block = buffer.slice(0, splitIdx);
            buffer = buffer.slice(splitIdx + 2);
            handleBlock(block);
            splitIdx = buffer.indexOf('\n\n');
          }
        }
        if (done) {
          buffer = (buffer + decoder.decode()).replace(/\r\n/g, '\n');
          if (buffer.trim()) {
            handleBlock(buffer);
          }
          break;
        }
      }
    } finally {
      reader.releaseLock();
    }

    if (!finalResponse) {
      throw new Error('Connection ended before receiving completed response. Your draft has been kept.');
    }

    return finalResponse;
  },
};
