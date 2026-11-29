/**
 * consultLogger.js — Specialized logging for the consultation engine.
 *
 * Three separate log files:
 *   logs/consultation.log  — per-session summary events
 *   logs/reasoning.log     — per-round question selection, stop conditions, contradictions
 *   logs/fusion.log        — raw evidence weight applications and probability deltas
 *
 * All loggers use the same winston format as the main logger.
 * The main logger (logger.js) is untouched and continues to write to combined.log.
 */

import winston from 'winston';
import path    from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname  = path.dirname(__filename);

// Logs go into server/logs/ (same directory as the main logger)
const LOG_DIR = path.join(__dirname, '../../logs');

const { combine, timestamp, printf } = winston.format;

const lineFormat = printf(({ level, message, timestamp: ts }) => {
  const msg = typeof message === 'object' ? JSON.stringify(message) : String(message ?? '');
  return `${ts} [${level.toUpperCase()}]: ${msg}`;
});

const baseFormat = combine(
  timestamp({ format: 'YYYY-MM-DD HH:mm:ss' }),
  lineFormat
);

// ── Consultation logger (session-level events) ─────────────────
const consultationLogger = winston.createLogger({
  level: 'info',
  format: baseFormat,
  transports: [
    new winston.transports.File({
      filename: path.join(LOG_DIR, 'consultation.log'),
      maxsize: 10 * 1024 * 1024,  // 10 MB
      maxFiles: 5,
    }),
  ],
});

// ── Reasoning logger (round-level events: question selection, stop, contradiction) ─────
const reasoningLogger = winston.createLogger({
  level: 'debug',
  format: baseFormat,
  transports: [
    new winston.transports.File({
      filename: path.join(LOG_DIR, 'reasoning.log'),
      maxsize: 10 * 1024 * 1024,
      maxFiles: 5,
    }),
  ],
});

// ── Fusion logger (evidence weight application, probability deltas) ────────────
const fusionLogger = winston.createLogger({
  level: 'debug',
  format: baseFormat,
  transports: [
    new winston.transports.File({
      filename: path.join(LOG_DIR, 'fusion.log'),
      maxsize: 20 * 1024 * 1024,
      maxFiles: 5,
    }),
  ],
});

// ── Unified interface ──────────────────────────────────────────
const consultLogger = {
  /** Log a session-level event (start, complete, error) */
  session: (msg)    => consultationLogger.info(msg),

  /** Log a reasoning event (question selection, stop condition, contradiction) */
  reasoning: (msg)  => reasoningLogger.debug(msg),

  /** Log a fusion event (evidence application, probability delta) */
  fusion: (msg)     => fusionLogger.debug(msg),
};

export default consultLogger;
