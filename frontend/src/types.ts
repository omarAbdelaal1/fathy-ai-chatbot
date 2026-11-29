export type Role = 'user' | 'assistant';

export type StorageBackend = 'memory' | 'postgres';

export interface Message {
  role: Role;
  content: string;
  timestamp: string;
}

export interface ContextMetadata {
  configured_input_budget: number;
  configured_max_output_tokens: number;
  last_successful_prompt_tokens: number;
  retained_complete_turns: number;
  pairs_pruned_on_request: number;
  finish_reason?: string | null;
  model_used?: string | null;
}

export interface SessionSnapshot {
  session_id: string;
  messages: Message[];
  context: ContextMetadata;
  storage_backend?: StorageBackend | null;
  session_idle_minutes?: number | null;
}

export interface CreateSessionResponse {
  session_id: string;
  created_at: string;
  storage_backend?: StorageBackend | null;
  session_idle_minutes?: number | null;
}

export interface SendMessageResponse {
  user_message: Message;
  model_message: Message;
  context: ContextMetadata;
}

export interface ApiErrorDetail {
  code: string;
  message: string;
  details?: Record<string, unknown> | null;
}

export interface ApiErrorEnvelope {
  error: ApiErrorDetail;
}
