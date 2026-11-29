import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { Copy, Check } from 'lucide-react';
import { Message } from '../types';

interface MessageItemProps {
  message: Message;
  isStreaming?: boolean;
}

interface CodeBlockProps {
  className?: string;
  children: React.ReactNode;
  codeText: string;
}

const CodeBlock: React.FC<CodeBlockProps> = ({ className, children, codeText }) => {
  const [copied, setCopied] = useState(false);
  const langMatch = /language-([\w-]+)/.exec(className || '');
  const languageLabel = langMatch ? langMatch[1] : 'code';

  const handleCopy = async () => {
    try {
      await navigator.clipboard?.writeText(codeText);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="code-block-wrapper">
      <div className="code-header">
        <span className="code-lang">{languageLabel}</span>
        <button
          type="button"
          className="copy-btn"
          onClick={handleCopy}
          aria-label="Copy code block"
        >
          {copied ? (
            <>
              <Check size={12} aria-hidden="true" /> Copied
            </>
          ) : (
            <>
              <Copy size={12} aria-hidden="true" /> Copy
            </>
          )}
        </button>
      </div>
      <pre>
        <code className={className}>{children}</code>
      </pre>
    </div>
  );
};

export const MessageItem: React.FC<MessageItemProps> = ({ message, isStreaming = false }) => {
  const isUser = message.role === 'user';
  const [copiedReply, setCopiedReply] = useState(false);

  const handleCopyReply = async () => {
    try {
      await navigator.clipboard?.writeText(message.content);
      setCopiedReply(true);
      setTimeout(() => setCopiedReply(false), 2000);
    } catch {
      setCopiedReply(false);
    }
  };

  return (
    <div className={`message-row ${message.role}`}>
      <div className="message-header">
        <span className="sender-label">{isUser ? 'You' : 'Fathy'}</span>
        <span aria-hidden="true"> • </span>
        {isStreaming ? (
          <span className="streaming-badge">Responding</span>
        ) : (
          <time dateTime={message.timestamp}>
            {new Date(message.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
          </time>
        )}
        {!isUser && !isStreaming && message.content && (
          <button
            type="button"
            className="message-copy-btn"
            onClick={handleCopyReply}
            aria-label="Copy response"
          >
            {copiedReply ? (
              <>
                <Check size={12} aria-hidden="true" /> Copied
              </>
            ) : (
              <>
                <Copy size={12} aria-hidden="true" /> Copy
              </>
            )}
          </button>
        )}
      </div>
      <div className="message-bubble" role="article" aria-label={`${message.role} message`}>
        <ReactMarkdown
          skipHtml={true}
          remarkPlugins={[remarkGfm]}
          components={{
            a({ href, children, ...props }) {
              return (
                <a href={href} target="_blank" rel="noopener noreferrer" {...props}>
                  {children}
                </a>
              );
            },
            table({ children, ...props }) {
              return (
                <div className="markdown-table-wrap">
                  <table {...props}>{children}</table>
                </div>
              );
            },
            code({ className, children, ...props }) {
              const codeString = String(children).replace(/\n$/, '');
              const isBlock = Boolean(className) || codeString.includes('\n');

              if (!isBlock) {
                return (
                  <code className={className} {...props}>
                    {children}
                  </code>
                );
              }

              return (
                <CodeBlock className={className} codeText={codeString}>
                  {children}
                </CodeBlock>
              );
            },
          }}
        >
          {message.content}
        </ReactMarkdown>
        {isStreaming && <span className="streaming-cursor" aria-hidden="true" />}
      </div>
    </div>
  );
};
