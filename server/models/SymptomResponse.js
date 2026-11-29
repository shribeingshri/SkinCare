import mongoose from 'mongoose';

const symptomResponseSchema = new mongoose.Schema(
  {
    uploadId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'Upload',
      required: true,
      index: true,
    },
    userId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'User',
      default: null,
    },
    guestSessionId: {
      type: String,
      default: null,
    },
    responses: [
      {
        questionId: { type: String, required: true },
        questionText: { type: String, required: true },
        answer: { type: mongoose.Schema.Types.Mixed, required: true },
        // answer can be a string or an array of strings (multi-select)
      },
    ],
  },
  { timestamps: true }
);

const SymptomResponse = mongoose.model('SymptomResponse', symptomResponseSchema);
export default SymptomResponse;
