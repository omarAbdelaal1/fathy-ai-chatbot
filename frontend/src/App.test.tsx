import { describe, it, expect, vi, beforeEach } from 'vitest';
import { render, screen, fireEvent, waitFor, act } from '@testing-library/react';
import App from './App';
import { api, ApiClientError } from './api/client';
import type { SendMessageResponse, SessionSnapshot } from './types';

function createDeferred<T>() {
  let resolve!: (val: T) => void;
  let reject!: (err: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function makeTurnResponse(
  userText: string,
  modelText: string,
  overrides?: Partial<SendMessageResponse['context']>
): SendMessageResponse {
  const now = new Date().toISOString();
  return {
    user_message: { role: 'user', content: userText, timestamp: now },
    model_message: { role: 'assistant', content: modelText, timestamp: now },
    context: {
      configured_input_budget: 16000,
      configured_max_output_tokens: 512,
      last_successful_prompt_tokens: 42,
      retained_complete_turns: 1,
      pairs_pruned_on_request: 0,
      finish_reason: 'STOP',
      ...overrides,
    },
  };
}

describe('Fathy Chatbot UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    sessionStorage.clear();
    window.history.replaceState(null, '', '/');
  });

  it('streams SSE deltas live with optimistic user bubble, Fathy branding, and updates context panel', async () => {
    vi.spyOn(api, 'createSession').mockResolvedValue({
      session_id: 'sess-1',
      created_at: new Date().toISOString(),
    });

    const pendingStream = createDeferred<SendMessageResponse>();
    let capturedOnDelta: ((delta: string) => void) | undefined;

    vi.spyOn(api, 'sendMessageStream').mockImplementation((_sid, _rid, _content, opts) => {
      capturedOnDelta = opts?.onDelta;
      return pendingStream.promise;
    });

    render(<App />);
    await waitFor(() => expect(api.createSession).toHaveBeenCalledTimes(1));

    // Complete Fathy branding — zero "Gemini" text rendered anywhere
    expect(screen.getByRole('heading', { level: 1, name: 'Fathy' })).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/gemini/i);

    const input = screen.getByLabelText('Message Input') as HTMLTextAreaElement;
    fireEvent.change(input, { target: { value: 'My name is Vipin.' } });
    fireEvent.click(screen.getByLabelText('Send message'));

    // Optimistic user bubble renders immediately, composer clears, Stop button appears
    expect(screen.getByText('My name is Vipin.')).toBeInTheDocument();
    expect(input.value).toBe('');
    expect(screen.getByLabelText('Stop generating')).toBeInTheDocument();
    expect(screen.getByText(/Fathy is thinking/i)).toBeInTheDocument();

    // Emit incremental SSE chunks
    await act(async () => {
      capturedOnDelta?.('Hello ');
    });
    expect(screen.getByText('Hello')).toBeInTheDocument();

    await act(async () => {
      capturedOnDelta?.('Vipin!');
    });
    expect(screen.getByText('Hello Vipin!')).toBeInTheDocument();

    // Commit completion event
    await act(async () => {
      pendingStream.resolve(makeTurnResponse('My name is Vipin.', 'Hello Vipin!', { pairs_pruned_on_request: 1 }));
    });

    await waitFor(() => expect(screen.getByLabelText('Send message')).toBeInTheDocument());
    expect(input.value).toBe('');
    expect(screen.getByRole('status')).toHaveTextContent(/1 oldest complete conversation turn was pruned/i);

    // Expand Context panel — zero Gemini labels inside metrics either
    fireEvent.click(screen.getByRole('button', { name: /Session Memory & Context Budget/i }));
    expect(screen.getByText('Last-Request Prompt Tokens')).toBeInTheDocument();
    expect(screen.getByText('42')).toBeInTheDocument();
    expect(screen.getByText('Assistant')).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/gemini/i);
  });

  it('stops streaming cleanly on Stop generating click, rolls back partial reply, and restores draft', async () => {
    vi.spyOn(api, 'createSession').mockResolvedValue({
      session_id: 'sess-stop',
      created_at: new Date().toISOString(),
    });

    let capturedOnDelta: ((d: string) => void) | undefined;
    vi.spyOn(api, 'sendMessageStream').mockImplementation((_sid, _rid, _content, opts) => {
      capturedOnDelta = opts?.onDelta;
      return new Promise<SendMessageResponse>((_resolve, reject) => {
        opts?.signal?.addEventListener('abort', () => {
          reject(new DOMException('The operation was aborted.', 'AbortError'));
        });
      });
    });

    render(<App />);
    await waitFor(() => expect(api.createSession).toHaveBeenCalled());

    const input = screen.getByLabelText('Message Input') as HTMLTextAreaElement;
    fireEvent.change(input, { target: { value: 'Unfinished draft' } });
    fireEvent.click(screen.getByLabelText('Send message'));

    await act(async () => {
      capturedOnDelta?.('Partial streamed chunk');
    });
    expect(screen.getByText('Partial streamed chunk')).toBeInTheDocument();

    fireEvent.click(screen.getByLabelText('Stop generating'));

    await waitFor(() => expect(screen.getByLabelText('Send message')).toBeInTheDocument());
    expect(screen.queryByText('Partial streamed chunk')).not.toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(input.value).toBe('Unfinished draft');
    expect(sessionStorage.getItem('fathy_draft')).toBe('Unfinished draft');
  });

  it('restores draft on error (503 / 422) and supports one-click Retry', async () => {
    vi.spyOn(api, 'createSession').mockResolvedValue({
      session_id: 'sess-err',
      created_at: new Date().toISOString(),
    });
    vi.spyOn(api, 'sendMessageStream')
      .mockRejectedValueOnce(
        new ApiClientError(503, { code: 'PROVIDER_UNAVAILABLE', message: 'High demand' })
      )
      .mockResolvedValueOnce(makeTurnResponse('Retry me', 'Recovered after retry!'));

    render(<App />);
    await waitFor(() => expect(api.createSession).toHaveBeenCalled());

    const input = screen.getByLabelText('Message Input') as HTMLTextAreaElement;
    fireEvent.change(input, { target: { value: 'Retry me' } });
    fireEvent.click(screen.getByLabelText('Send message'));

    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('PROVIDER_UNAVAILABLE'));
    expect(screen.getByRole('alert')).toHaveTextContent(/Fathy is temporarily unavailable/i);
    expect(document.body.textContent).not.toMatch(/gemini/i);
    expect(input.value).toBe('Retry me');
    expect(sessionStorage.getItem('fathy_draft')).toBe('Retry me');

    fireEvent.click(screen.getByRole('button', { name: /Retry/i }));
    await waitFor(() => expect(screen.getByText('Recovered after retry!')).toBeInTheDocument());
    expect(input.value).toBe('');
  });

  it('recovers from expired session (404), explains volatile memory loss, and preserves draft', async () => {
    sessionStorage.setItem('fathy_session_id', 'expired-sess');
    const snapshot: SessionSnapshot = {
      session_id: 'expired-sess',
      messages: [{ role: 'user', content: 'Old', timestamp: new Date().toISOString() }],
      context: {
        configured_input_budget: 16000,
        configured_max_output_tokens: 512,
        last_successful_prompt_tokens: 10,
        retained_complete_turns: 1,
        pairs_pruned_on_request: 0,
      },
    };
    vi.spyOn(api, 'getSession').mockResolvedValueOnce(snapshot);
    vi.spyOn(api, 'sendMessageStream').mockRejectedValueOnce(
      new ApiClientError(404, { code: 'SESSION_NOT_FOUND', message: 'Expired' })
    );
    vi.spyOn(api, 'createSession').mockResolvedValueOnce({
      session_id: 'fresh-sess',
      created_at: new Date().toISOString(),
    });

    render(<App />);
    await waitFor(() => expect(screen.getByText('Old')).toBeInTheDocument());

    const input = screen.getByLabelText('Message Input') as HTMLTextAreaElement;
    fireEvent.change(input, { target: { value: 'Keep this draft' } });
    fireEvent.click(screen.getByLabelText('Send message'));

    await waitFor(() => expect(api.createSession).toHaveBeenCalledTimes(1));
    expect(screen.getByRole('alert')).toHaveTextContent(/volatile in-memory history expired/i);
    expect(screen.queryByText('Old')).not.toBeInTheDocument();
    expect(input.value).toBe('Keep this draft');
    expect(sessionStorage.getItem('fathy_session_id')).toBe('fresh-sess');
  });

  it('discards stale deltas, stale responses, and stale errors after New chat while preserving draft', async () => {
    vi.spyOn(api, 'createSession')
      .mockResolvedValueOnce({ session_id: 'sess-a', created_at: new Date().toISOString() })
      .mockResolvedValueOnce({ session_id: 'sess-b', created_at: new Date().toISOString() })
      .mockResolvedValueOnce({ session_id: 'sess-c', created_at: new Date().toISOString() });
    vi.spyOn(api, 'deleteSession').mockResolvedValue(undefined);

    const staleSuccess = createDeferred<SendMessageResponse>();
    const staleFailure = createDeferred<SendMessageResponse>();
    let staleOnDelta: ((d: string) => void) | undefined;

    vi.spyOn(api, 'sendMessageStream')
      .mockImplementationOnce((_s, _r, _c, opts) => {
        staleOnDelta = opts?.onDelta;
        return staleSuccess.promise;
      })
      .mockReturnValueOnce(staleFailure.promise);

    render(<App />);
    await waitFor(() => expect(api.createSession).toHaveBeenCalledTimes(1));

    const input = screen.getByLabelText('Message Input') as HTMLTextAreaElement;
    fireEvent.change(input, { target: { value: 'Draft 1' } });
    fireEvent.click(screen.getByLabelText('Send message'));

    fireEvent.click(screen.getByLabelText('Start new chat session'));
    await waitFor(() => expect(api.createSession).toHaveBeenCalledTimes(2));
    expect(input.value).toBe('Draft 1');

    // Late deltas and late response from sess-a must NOT leak into sess-b
    await act(async () => {
      staleOnDelta?.('Stale chunk');
      staleSuccess.resolve(makeTurnResponse('Draft 1', 'Stale response from sess-a'));
    });
    expect(screen.queryByText(/Stale chunk/i)).not.toBeInTheDocument();
    expect(screen.queryByText('Stale response from sess-a')).not.toBeInTheDocument();

    // Start second send and click New chat BEFORE staleFailure rejects
    fireEvent.click(screen.getByLabelText('Send message'));
    fireEvent.click(screen.getByLabelText('Start new chat session'));
    await waitFor(() => expect(api.createSession).toHaveBeenCalledTimes(3));

    await act(async () => {
      staleFailure.reject(new ApiClientError(503, { code: 'PROVIDER_UNAVAILABLE', message: 'Stale 503' }));
    });
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('renders GFM tables, language-labeled code blocks, safe links, full-reply Copy, and zero raw HTML', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.assign(navigator, { clipboard: { writeText } });

    vi.spyOn(api, 'createSession').mockResolvedValue({
      session_id: 'sess-md',
      created_at: new Date().toISOString(),
    });
    const fullReply =
      'Safe text <script>window.__xss=true</script> [Docs](https://example.com)\n\n' +
      '| Key | Value |\n| --- | --- |\n| Name | Fathy |\n\n```python\nprint("hi")\n```';

    vi.spyOn(api, 'sendMessageStream').mockResolvedValueOnce(makeTurnResponse('Show markdown', fullReply));

    render(<App />);
    await waitFor(() => expect(api.createSession).toHaveBeenCalled());

    const input = screen.getByLabelText('Message Input');
    fireEvent.change(input, { target: { value: 'Show markdown' } });
    fireEvent.click(screen.getByLabelText('Send message'));

    await waitFor(() => expect(screen.getByText(/Safe text/i)).toBeInTheDocument());
    expect(document.querySelector('script')).toBeNull();
    expect(screen.getByRole('table')).toBeInTheDocument();
    expect(screen.getByText('python')).toBeInTheDocument();

    const link = screen.getByRole('link', { name: 'Docs' });
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', expect.stringContaining('noopener'));

    const copyCodeBtn = screen.getByLabelText('Copy code block');
    fireEvent.click(copyCodeBtn);
    await waitFor(() => expect(copyCodeBtn).toHaveTextContent('Copied'));
    expect(writeText).toHaveBeenCalledWith('print("hi")');

    const copyReplyBtn = screen.getByLabelText('Copy response');
    fireEvent.click(copyReplyBtn);
    await waitFor(() => expect(copyReplyBtn).toHaveTextContent('Copied'));
    expect(writeText).toHaveBeenCalledWith(fullReply);
  });

  it('respects IME composition and Shift+Enter vs Enter', async () => {
    vi.spyOn(api, 'createSession').mockResolvedValue({
      session_id: 'sess-ime',
      created_at: new Date().toISOString(),
    });
    const sendSpy = vi.spyOn(api, 'sendMessageStream').mockResolvedValue(
      makeTurnResponse('Hello', 'World')
    );

    render(<App />);
    await waitFor(() => expect(api.createSession).toHaveBeenCalled());

    const input = screen.getByLabelText('Message Input');
    fireEvent.change(input, { target: { value: 'Hello' } });

    fireEvent.keyDown(input, { key: 'Enter', shiftKey: true });
    expect(sendSpy).not.toHaveBeenCalled();

    fireEvent.compositionStart(input);
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: false });
    expect(sendSpy).not.toHaveBeenCalled();

    fireEvent.compositionEnd(input);
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: false });
    await waitFor(() => expect(sendSpy).toHaveBeenCalledTimes(1));
  });

  it('parses chunked SSE byte streams including CRLF boundaries split across chunks', async () => {
    const encoder = new TextEncoder();
    const donePayload = makeTurnResponse('Hi', 'Hello Fathy!');
    const stream = new ReadableStream<Uint8Array>({
      start(controller) {
        // Intentionally split \r\n\r\n across chunk boundaries
        controller.enqueue(encoder.encode('event: delta\r\ndata: {"text":"Hello "}\r'));
        controller.enqueue(encoder.encode('\n\r\nevent: delta\r\ndata: {"text":"Fathy!"}\r\n\r\n'));
        controller.enqueue(encoder.encode(`event: done\r\ndata: ${JSON.stringify(donePayload)}\r\n\r\n`));
        controller.close();
      },
    });

    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(
      new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream' },
      })
    );

    const deltas: string[] = [];
    const res = await api.sendMessageStream('sess-sse', 'req-sse', 'Hi', {
      onDelta: (d) => deltas.push(d),
    });

    expect(fetchSpy).toHaveBeenCalledTimes(1);
    expect(deltas).toEqual(['Hello ', 'Fathy!']);
    expect(res.model_message.content).toBe('Hello Fathy!');
  });

  it('restores persistent session via ?session_id= URL on reload and displays postgres metadata', async () => {
    window.history.replaceState(null, '', '/?session_id=pg-restore-123');
    const now = new Date().toISOString();
    const pgSnapshot: SessionSnapshot = {
      session_id: 'pg-restore-123',
      messages: [
        { role: 'user', content: 'My name is Vipin.', timestamp: now },
        { role: 'assistant', content: 'Hello Vipin, stored in Postgres!', timestamp: now },
      ],
      context: {
        configured_input_budget: 16000,
        configured_max_output_tokens: 512,
        last_successful_prompt_tokens: 28,
        retained_complete_turns: 1,
        pairs_pruned_on_request: 0,
        finish_reason: 'STOP',
      },
      storage_backend: 'postgres',
      session_idle_minutes: 45,
    };
    const getSpy = vi.spyOn(api, 'getSession').mockResolvedValueOnce(pgSnapshot);
    const createSpy = vi.spyOn(api, 'createSession');

    render(<App />);
    await waitFor(() => expect(getSpy).toHaveBeenCalledWith('pg-restore-123'));
    expect(createSpy).not.toHaveBeenCalled();
    expect(screen.getByText('Hello Vipin, stored in Postgres!')).toBeInTheDocument();
    expect(sessionStorage.getItem('fathy_session_id')).toBe('pg-restore-123');
    expect(window.location.search).toContain('session_id=pg-restore-123');

    fireEvent.click(screen.getByRole('button', { name: /Session Memory & Context Budget/i }));
    expect(screen.getByText('Fathy • PostgreSQL (JSONB)')).toBeInTheDocument();
    expect(screen.getByText(/45 minutes/i)).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/gemini/i);
  });
});
