import winston from 'winston';

const { combine, timestamp, printf, colorize, errors } = winston.format;

/**
 * Custom log format that redacts sensitive fields so they never leak.
 */
const safeFormat = printf(({ level, message, timestamp: ts, stack }) => {
  let line = '';
  if (stack) {
    line = stack;
  } else if (typeof message === 'object') {
    try {
      line = JSON.stringify(message);
    } catch {
      line = String(message);
    }
  } else {
    line = String(message || '');
  }

  // Strip anything that looks like a token, password, or secret value
  const redacted = line
    .replace(/(Bearer\s+)[^\s]+/gi, '$1[REDACTED]')
    .replace(/(password|secret|api_key|apikey|token)\s*[:=]\s*\S+/gi, '$1=[REDACTED]');
  return `${ts} [${level}]: ${redacted}`;
});

const logger = winston.createLogger({
  level: process.env.NODE_ENV === 'production' ? 'info' : 'debug',
  format: combine(
    errors({ stack: true }),
    timestamp({ format: 'YYYY-MM-DD HH:mm:ss' }),
    safeFormat
  ),
  transports: [
    new winston.transports.Console({
      format: combine(
        colorize(),
        timestamp({ format: 'YYYY-MM-DD HH:mm:ss' }),
        safeFormat
      ),
    }),
    new winston.transports.File({ filename: 'logs/error.log', level: 'error' }),
    new winston.transports.File({ filename: 'logs/combined.log' }),
  ],
  exceptionHandlers: [
    new winston.transports.File({ filename: 'logs/exceptions.log' }),
  ],
});

export default logger;
