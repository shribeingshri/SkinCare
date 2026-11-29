import mongoose from 'mongoose';
import logger from '../utils/logger.js';

const connectDB = async () => {
  // 1) Try the configured MONGODB_URI (Atlas or local)
  const uri = process.env.MONGODB_URI;
  if (uri) {
    try {
      const conn = await mongoose.connect(uri, {
        serverSelectionTimeoutMS: 5000, // fail fast if unreachable
      });
      logger.info(`MongoDB connected: ${conn.connection.host}`);
      return;
    } catch (err) {
      logger.warn(`Could not connect to MONGODB_URI: ${err.message}`);
      logger.warn('Falling back to in-memory MongoDB…');
    }
  }

  // 2) Fallback: spin up an in-memory MongoDB instance
  try {
    const { MongoMemoryServer } = await import('mongodb-memory-server');
    const mongod = await MongoMemoryServer.create();
    const memUri = mongod.getUri();
    const conn = await mongoose.connect(memUri);
    logger.info(`In-memory MongoDB running: ${conn.connection.host} (data will not persist across restarts)`);
  } catch (err) {
    logger.error(`Failed to start in-memory MongoDB: ${err.message}`);
    process.exit(1);
  }
};

export default connectDB;
