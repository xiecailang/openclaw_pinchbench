#!/usr/bin/env node
/**
 * vLLM Usage Proxy
 *
 * Sits between OpenClaw and vLLM, captures per-request usage data.
 * For streaming requests: captures usage from the final SSE chunk.
 * For non-streaming: captures usage from the response body.
 *
 * Output: JSONL file with one entry per request, including:
 *   - timestamp, model, prompt_tokens, completion_tokens, total_tokens
 *   - stream mode, request duration
 *
 * Usage:
 *   node usage_proxy.js [--port 8001] [--target 8000] [--output usage.jsonl]
 */

const http = require('http');
const fs = require('fs');
const path = require('path');

const args = process.argv.slice(2);
const PORT = parseInt(args[args.indexOf('--port') + 1]) || 8001;
const TARGET_PORT = parseInt(args[args.indexOf('--target') + 1]) || 8000;
const OUTPUT = args[args.indexOf('--output') + 1] || '/home/nvidia/my_project/pinchbench-test/results/usage_proxy.jsonl';

// Ensure output directory exists
fs.mkdirSync(path.dirname(OUTPUT), { recursive: true });

const logStream = fs.createWriteStream(OUTPUT, { flags: 'a' });

function log(entry) {
  const line = JSON.stringify(entry);
  logStream.write(line + '\n');
  console.log(`[usage] ${entry.model?.slice(-20)} prompt=${entry.prompt_tokens} completion=${entry.completion_tokens} total=${entry.total_tokens} stream=${entry.stream} ${entry.duration_ms}ms`);
}

const server = http.createServer((req, res) => {
  let body = '';
  req.on('data', chunk => body += chunk);
  req.on('end', () => {
    const startTime = Date.now();

    // Parse request
    let reqInfo = {};
    if (req.method === 'POST' && body) {
      try {
        const parsed = JSON.parse(body);
        reqInfo = {
          model: parsed.model,
          stream: !!parsed.stream,
          has_tools: !!(parsed.tools && parsed.tools.length > 0),
          num_messages: parsed.messages?.length,
        };
      } catch (e) {}
    }

    // Forward to vLLM
    const options = {
      hostname: '127.0.0.1',
      port: TARGET_PORT,
      path: req.url,
      method: req.method,
      headers: { ...req.headers, host: `127.0.0.1:${TARGET_PORT}` },
    };

    const proxyReq = http.request(options, (proxyRes) => {
      const contentType = proxyRes.headers['content-type'] || '';
      const isStreaming = contentType.includes('text/event-stream');

      if (!isStreaming) {
        // Non-streaming: capture usage from response body
        let respBody = '';
        proxyRes.on('data', chunk => respBody += chunk);
        proxyRes.on('end', () => {
          try {
            const parsed = JSON.parse(respBody);
            if (parsed.usage) {
              const totalDuration = Date.now() - startTime;
              // For non-streaming, first chunk IS the response, so TTFT ≈ total, decode ≈ 0
              log({
                timestamp: new Date().toISOString(),
                epoch_ms: startTime,
                duration_ms: totalDuration,
                ttft_ms: totalDuration,
                decode_ms: 0,
                ...reqInfo,
                prompt_tokens: parsed.usage.prompt_tokens || 0,
                completion_tokens: parsed.usage.completion_tokens || 0,
                total_tokens: parsed.usage.total_tokens || 0,
                cached_tokens: parsed.usage.prompt_tokens_details?.cached_tokens || 0,
                stream: false,
              });
            }
          } catch (e) {}
          res.writeHead(proxyRes.statusCode, proxyRes.headers);
          res.end(respBody);
        });
      } else {
        // Streaming: capture usage from the last SSE chunk + timing metrics
        res.writeHead(proxyRes.statusCode, proxyRes.headers);

        let capturedUsage = null;
        let chunks = 0;
        let firstChunkTime = null;
        let lastChunkTime = null;

        proxyRes.on('data', (chunk) => {
          const text = chunk.toString();
          chunks++;

          // Track timing
          const now = Date.now();
          if (firstChunkTime === null) {
            firstChunkTime = now;
          }
          lastChunkTime = now;

          // Parse SSE lines looking for usage
          const lines = text.split('\n');
          for (const line of lines) {
            if (!line.startsWith('data: ') || line === 'data: [DONE]') continue;
            try {
              const data = JSON.parse(line.slice(6));
              if (data.usage) {
                capturedUsage = data.usage;
              }
            } catch (e) {}
          }

          res.write(chunk);
        });

        proxyRes.on('end', () => {
          if (capturedUsage) {
            const totalDuration = Date.now() - startTime;
            const ttftMs = firstChunkTime ? firstChunkTime - startTime : 0;
            const decodeMs = lastChunkTime && firstChunkTime ? lastChunkTime - firstChunkTime : 0;
            log({
              timestamp: new Date().toISOString(),
              epoch_ms: startTime,
              duration_ms: totalDuration,
              ttft_ms: ttftMs,
              decode_ms: decodeMs,
              ...reqInfo,
              prompt_tokens: capturedUsage.prompt_tokens || 0,
              completion_tokens: capturedUsage.completion_tokens || 0,
              total_tokens: capturedUsage.total_tokens || 0,
              cached_tokens: capturedUsage.prompt_tokens_details?.cached_tokens || 0,
              stream: true,
              stream_chunks: chunks,
            });
          }
          res.end();
        });
      }
    });

    proxyReq.on('error', (e) => {
      console.error('Proxy error:', e.message);
      res.writeHead(502);
      res.end('Bad Gateway');
    });

    if (body) proxyReq.write(body);
    proxyReq.end();
  });
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`Usage proxy: http://127.0.0.1:${PORT} -> http://127.0.0.1:${TARGET_PORT}`);
  console.log(`Output: ${OUTPUT}`);
});
