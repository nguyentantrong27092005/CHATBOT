/**
 * SLM (Small Language Model) Service
 * Connects to local SLM server for patient conversation
 * Uses finetuned LLaMA 3.2 1B model
 */

const SLM_API_URL = 'http://localhost:8002';

export interface SLMChatMessage {
  role: 'user' | 'assistant';
  content: string;
}

export interface SLMChatRequest {
  sessionId: string;
  case: string;
  standard: string;
  messages: SLMChatMessage[];
  stream?: boolean;
}

export interface SLMHealthResponse {
  status: string;
  model: string;
  device: string;
  ready: boolean;
}

class SLMService {
  private baseUrl: string;

  constructor() {
    this.baseUrl = SLM_API_URL;
  }

  /**
   * Check if SLM server is available and ready
   */
  async checkHealth(): Promise<SLMHealthResponse> {
    try {
      const response = await fetch(`${this.baseUrl}/health`);
      if (!response.ok) throw new Error('SLM server not available');
      return await response.json();
    } catch (error) {
      console.error('[SLM] Health check failed:', error);
      throw error;
    }
  }

  /**
   * Chat with SLM using streaming
   * 
   * @param sessionId - Current session ID
   * @param case - Patient case description
   * @param standard - Standard medical answer
   * @param messages - Chat history
   * @param onChunk - Callback for each streamed token
   * @returns Promise that resolves when streaming is complete
   */
  async chatStream(
    sessionId: string,
    case_text: string,
    standard: string,
    messages: SLMChatMessage[],
    onChunk: (token: string) => void
  ): Promise<void> {
    try {
      console.log('[SLM] Starting chat stream...');
      console.log('[SLM] Session:', sessionId);
      console.log('[SLM] Messages:', messages.length);

      const response = await fetch(`${this.baseUrl}/api/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          sessionId,
          case: case_text,
          standard,
          messages,
          stream: true,
        }),
      });

      if (!response.ok) {
        throw new Error(`SLM API error: ${response.status} ${response.statusText}`);
      }

      // Read streaming response
      const reader = response.body?.getReader();
      if (!reader) {
        throw new Error('No response body reader available');
      }

      const decoder = new TextDecoder();
      let buffer = '';

      while (true) {
        const { done, value } = await reader.read();
        
        if (done) {
          console.log('[SLM] Stream completed');
          break;
        }

        // Decode chunk
        buffer += decoder.decode(value, { stream: true });
        
        // Process SSE messages
        const lines = buffer.split('\n');
        buffer = lines.pop() || ''; // Keep incomplete line in buffer

        for (const line of lines) {
          if (line.startsWith('data: ')) {
            const data = line.slice(6);
            try {
              const parsed = JSON.parse(data);
              
              if (parsed.error) {
                console.error('[SLM] Stream error:', parsed.error);
                throw new Error(parsed.error);
              }
              
              if (parsed.done) {
                console.log('[SLM] Stream done signal received');
                break;
              }
              
              if (parsed.token) {
                onChunk(parsed.token);
              }
            } catch (parseError) {
              console.warn('[SLM] Failed to parse SSE data:', data);
            }
          }
        }
      }
    } catch (error) {
      console.error('[SLM] Chat stream error:', error);
      throw error;
    }
  }

  /**
   * Chat with SLM (non-streaming)
   * Fallback if streaming fails
   */
  async chat(
    sessionId: string,
    case_text: string,
    standard: string,
    messages: SLMChatMessage[]
  ): Promise<string> {
    try {
      console.log('[SLM] Starting chat (non-streaming)...');

      const response = await fetch(`${this.baseUrl}/api/chat`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({
          sessionId,
          case: case_text,
          standard,
          messages,
          stream: false,
        }),
      });

      if (!response.ok) {
        throw new Error(`SLM API error: ${response.status} ${response.statusText}`);
      }

      const data = await response.json();
      
      if (!data.success) {
        throw new Error('SLM chat failed');
      }

      return data.response;
    } catch (error) {
      console.error('[SLM] Chat error:', error);
      throw error;
    }
  }
}

export const slmService = new SLMService();
