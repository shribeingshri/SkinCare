import passport from 'passport';
import { Strategy as GoogleStrategy } from 'passport-google-oauth20';
import User from '../models/User.js';
import logger from '../utils/logger.js';

const configurePassport = () => {
  const clientID = process.env.GOOGLE_CLIENT_ID;
  const clientSecret = process.env.GOOGLE_CLIENT_SECRET;
  const callbackURL = process.env.GOOGLE_CALLBACK_URL;

  // Guard: skip Google Strategy registration if credentials are missing or placeholder
  const isPlaceholder = (val) => !val || val.startsWith('your_');
  if (isPlaceholder(clientID) || isPlaceholder(clientSecret)) {
    logger.warn(
      'Google OAuth credentials are missing or still placeholders. ' +
      'Google sign-in will be disabled. Set GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET in .env.'
    );
    return;
  }

  passport.use(
    new GoogleStrategy(
      {
        clientID,
        clientSecret,
        callbackURL,
      },
      async (_accessToken, _refreshToken, profile, done) => {
        try {
          let user = await User.findOne({ googleId: profile.id });

          if (!user) {
            user = await User.create({
              googleId: profile.id,
              email: profile.emails?.[0]?.value,
              displayName: profile.displayName,
              avatar: profile.photos?.[0]?.value,
            });
            logger.info(`New user created via Google OAuth: ${user._id}`);
          }

          return done(null, user);
        } catch (err) {
          logger.error(`Passport Google OAuth error: ${err.message}`);
          return done(err, null);
        }
      }
    )
  );

  passport.serializeUser((user, done) => done(null, user._id));
  passport.deserializeUser(async (id, done) => {
    try {
      const user = await User.findById(id);
      done(null, user);
    } catch (err) {
      done(err, null);
    }
  });
};

export default configurePassport;
