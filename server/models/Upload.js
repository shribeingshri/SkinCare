import mongoose from 'mongoose';

const uploadSchema = new mongoose.Schema(
  {
    // Nullable — guest uploads have no userId
    userId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'User',
      default: null,
      index: true,
    },
    guestSessionId: {
      type: String,
      default: null,
      index: true,
    },
    imageUrl: {
      type: String,
      required: true,
    },
    localFilePath: {
      type: String,
      default: null,
    },
    cloudinaryPublicId: {
      type: String,
      required: true,
    },
    originalFilename: {
      type: String,
      maxlength: 255,
    },
    mimeType: {
      type: String,
      enum: ['image/jpeg', 'image/png', 'image/webp'],
      required: true,
    },
    fileSizeBytes: {
      type: Number,
      required: true,
    },
    status: {
      type: String,
      enum: ['pending', 'processing', 'completed', 'failed'],
      default: 'pending',
    },
  },
  { timestamps: true }
);

// Compound index for efficient history queries
uploadSchema.index({ userId: 1, createdAt: -1 });
uploadSchema.index({ guestSessionId: 1, createdAt: -1 });

const Upload = mongoose.model('Upload', uploadSchema);
export default Upload;
