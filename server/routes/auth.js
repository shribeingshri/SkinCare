import { Router } from 'express';
import jwt from 'jsonwebtoken';
import passport from 'passport';
import { authLimiter } from '../middleware/rateLimiter.js';
import logger from '../utils/logger.js';

const router = Router();

/**
 * @route   GET /api/auth/google
 * @desc    Redirect to Google OAuth consent screen
 */
router.get(
  '/google',
  authLimiter,
  (req, res, next) => {
    if (!passport._strategies || !passport._strategies.google) {
      return res.status(501).json({
        success: false,
        error: 'Google authentication is not configured on this server.',
      });
    }
    passport.authenticate('google', { scope: ['profile', 'email'] })(req, res, next);
  }
);

/**
 * @route   GET /api/auth/google/callback
 * @desc    Handle Google OAuth callback, issue JWT
 */
router.get(
  '/google/callback',
  authLimiter,
  (req, res, next) => {
    if (!passport._strategies || !passport._strategies.google) {
      return res.redirect(`${process.env.CLIENT_URL}/auth?error=oauth_disabled`);
    }
    passport.authenticate('google', {
      session: false,
      failureRedirect: `${process.env.CLIENT_URL}/auth?error=oauth_failed`,
    })(req, res, next);
  },
  (req, res) => {
    const token = jwt.sign({ id: req.user._id }, process.env.JWT_SECRET, {
      expiresIn: process.env.JWT_EXPIRES_IN || '7d',
    });

    logger.info(`User ${req.user._id} authenticated via Google`);

    // Redirect to frontend with the token
    res.redirect(`${process.env.CLIENT_URL}/auth/callback?token=${token}`);
  }
);

/**
 * @route   GET /api/auth/me
 * @desc    Return current user profile (requires valid JWT)
 */
router.get('/me', (req, res) => {
  if (!req.user) {
    return res.status(401).json({ success: false, error: 'Not authenticated.' });
  }

  res.json({
    success: true,
    data: {
      id: req.user._id,
      email: req.user.email,
      displayName: req.user.displayName,
      avatar: req.user.avatar,
    },
  });
});

export default router;
