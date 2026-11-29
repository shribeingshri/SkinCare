import mongoose from 'mongoose';

/**
 * Each condition returned by the AI is stored as a sub-document.
 */
const conditionSchema = new mongoose.Schema(
  {
    name: { type: String, required: true },
    confidence: { type: Number, required: true, min: 0, max: 100 },
    severity: {
      type: String,
      enum: ['Mild', 'Moderate', 'Serious'],
      required: true,
    },
    explanation: { type: String, required: true },
    precautions: [String],
    homeCare: [String],
    otcMedications: [String],
  },
  { _id: false }
);

const diagnosisSchema = new mongoose.Schema(
  {
    uploadId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'Upload',
      required: true,
      index: true,
    },
    symptomResponseId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'SymptomResponse',
      default: null,
    },
    userId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'User',
      default: null,
      index: true,
    },
    guestSessionId: {
      type: String,
      default: null,
    },

    conditions: {
      type: [conditionSchema],
      validate: [
        (arr) => arr.length <= 5,
        'Cannot return more than 5 conditions',
      ],
    },

    overallSeverity: {
      type: String,
      enum: ['Mild', 'Moderate', 'Serious'],
    },

    consultDoctorFlag: {
      type: Boolean,
      default: false,
    },

    lowConfidence: {
      type: Boolean,
      default: false,
    },

    disclaimer: {
      type: String,
      required: true,
    },

    otcNote: {
      type: String,
    },

    rawAiResponse: {
      // Stored for debugging / auditing, never sent to client
      type: String,
      select: false,
    },
    isSimulated: {
      type: Boolean,
      default: false,
    },
    aiError: {
      type: String,
      default: null,
    },
  },
  { timestamps: true }
);

diagnosisSchema.index({ userId: 1, createdAt: -1 });

const Diagnosis = mongoose.model('Diagnosis', diagnosisSchema);
export default Diagnosis;
