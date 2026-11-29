import 'dotenv/config';
import express from 'express';
import cors from 'cors';
import helmet from 'helmet';
import passport from 'passport';

import connectDB from './config/db.js';
import configurePassport from './config/passport.js';
import { authenticate } from './middleware/auth.js';
import { apiLimiter } from './middleware/rateLimiter.js';
import errorHandler from './middleware/errorHandler.js';
import logger from './utils/logger.js';

// Route modules
import authRoutes from './routes/auth.js';
import uploadRoutes from './routes/upload.js';
import analyzeRoutes from './routes/analyze.js';
import consultRoutes from './routes/consult.js';
import historyRoutes from './routes/history.js';
import doctorRoutes from './routes/doctors.js';

// ─────────────────────────────────────────────────────
// Bootstrap
// ─────────────────────────────────────────────────────
const app = express();
const PORT = process.env.PORT || 5002;

// ─── Security headers ───
app.use(helmet());

// ─── CORS ───
app.use(
  cors({
    origin: process.env.CLIENT_URL || 'http://localhost:5173',
    credentials: true,
  })
);

// ─── Body parsing ───
app.use(express.json({ limit: '1mb' }));
app.use(express.urlencoded({ extended: false }));

// ─── Global rate limiter ───
app.use('/api', apiLimiter);

// ─── Passport (Google OAuth) ───
configurePassport();
app.use(passport.initialize());

// ─── Soft auth on every request (sets req.user if token valid) ───
app.use(authenticate);

// ─── Routes ───
app.use('/api/auth', authRoutes);
app.use('/api/upload', uploadRoutes);
app.use('/api/analyze', analyzeRoutes);
app.use('/api/analyze', consultRoutes);   // Phase 2: /classify, /consult/*
app.use('/api/history', historyRoutes);
app.use('/api/doctors', doctorRoutes);

// ─── Health check ───
app.get('/api/health', (_req, res) => {
  res.json({ status: 'ok', timestamp: new Date().toISOString() });
});

// ─── 404 fallback ───
app.use((_req, res) => {
  res.status(404).json({ success: false, error: 'Route not found.' });
});

// ─── Global error handler ───
app.use(errorHandler);

// ─── Start ───
const start = async () => {
  await connectDB();
  app.listen(PORT, () => {
    logger.info(`SkinGuard API running on port ${PORT} [${process.env.NODE_ENV || 'development'}]`);
  });
};

start();
