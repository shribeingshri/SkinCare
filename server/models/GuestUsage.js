import mongoose from 'mongoose';

/**
 * Tracks guest usage by session ID to enforce upload limits.
 */
const guestUsageSchema = new mongoose.Schema(
  {
    sessionId: {
      type: String,
      required: true,
      unique: true,
      index: true,
    },
    ipAddress: {
      type: String,
    },
    uploadCount: {
      type: Number,
      default: 0,
    },
    lastUploadAt: {
      type: Date,
    },
  },
  { timestamps: true }
);

// Auto-expire guest records after 30 days of inactivity
guestUsageSchema.index({ updatedAt: 1 }, { expireAfterSeconds: 30 * 24 * 60 * 60 });

const GuestUsage = mongoose.model('GuestUsage', guestUsageSchema);
export default GuestUsage;
