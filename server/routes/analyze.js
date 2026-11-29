import { Router } from 'express';
import { heavyLimiter } from '../middleware/rateLimiter.js';
import Upload from '../models/Upload.js';
import SymptomResponse from '../models/SymptomResponse.js';
import Diagnosis from '../models/Diagnosis.js';
import { runAnalysisPipeline } from '../services/aiService.js';
import { buildSymptomProfile, computeSymptomWeight } from '../services/symptomService.js';
import { sanitize } from '../utils/sanitizer.js';
import logger from '../utils/logger.js';

const router = Router();

/**
 * @route   POST /api/analyze
 * @desc    Run AI analysis on an uploaded image + optional symptoms
 * @body    { uploadId: string, responses?: Array<{ questionId, questionText, answer }> }
 */
router.post('/', heavyLimiter, async (req, res, next) => {
  try {
    const { uploadId, responses } = req.body;

    // ─── Validate uploadId ───
    if (!uploadId) {
      return res.status(400).json({
        success: false,
        error: 'uploadId is required.',
      });
    }

    // ─── Fetch the upload record ───
    const uploadDoc = await Upload.findById(uploadId);
    if (!uploadDoc) {
      return res.status(404).json({
        success: false,
        error: 'Upload not found. Please upload an image first.',
      });
    }

    // ─── Ownership check ───
    const userId = req.user?._id?.toString() || null;
    const guestSession = req.headers['x-guest-session'] || null;
    const isOwner =
      (userId && uploadDoc.userId?.toString() === userId) ||
      (!userId && uploadDoc.guestSessionId === guestSession);

    if (!isOwner) {
      return res.status(403).json({
        success: false,
        error: 'You do not have permission to analyze this upload.',
      });
    }

    // ─── Prevent re-analysis of already processed uploads ───
    if (uploadDoc.status === 'completed') {
      const existingDiag = await Diagnosis.findOne({ uploadId: uploadDoc._id });
      if (existingDiag) {
        return res.json({
          success: true,
          data: formatDiagnosisResponse(existingDiag),
          cached: true,
        });
      }
    }

    // ─── Mark as processing ───
    uploadDoc.status = 'processing';
    await uploadDoc.save();

    // ─── Save symptom responses (if provided) ───
    let symptomDoc = null;
    let symptomSummary = null;

    if (responses && Array.isArray(responses) && responses.length > 0) {
      const sanitizedResponses = sanitize(responses);

      symptomDoc = await SymptomResponse.create({
        uploadId: uploadDoc._id,
        userId: uploadDoc.userId,
        guestSessionId: uploadDoc.guestSessionId,
        responses: sanitizedResponses,
      });

      const profile = buildSymptomProfile(sanitizedResponses);
      symptomSummary = profile.summary;
      logger.info(
        `Symptom data saved (${sanitizedResponses.length} answers, weight: ${computeSymptomWeight(sanitizedResponses).toFixed(2)})`
      );
    }

    // ─── Run the AI pipeline ───
    logger.info(`Starting AI analysis for upload ${uploadDoc._id}`);
    const result = await runAnalysisPipeline(uploadDoc.imageUrl, symptomSummary);

    // ─── Persist diagnosis ───
    const diagnosis = await Diagnosis.create({
      uploadId: uploadDoc._id,
      symptomResponseId: symptomDoc?._id || null,
      userId: uploadDoc.userId,
      guestSessionId: uploadDoc.guestSessionId,
      conditions: result.conditions,
      overallSeverity: result.overallSeverity,
      consultDoctorFlag: result.consultDoctorFlag,
      lowConfidence: result.lowConfidence,
      disclaimer: result.disclaimer,
      otcNote: result.otcNote,
      rawAiResponse: result.rawAiResponse,
      isSimulated: result.isSimulated || false,
      aiError: result.aiError || null,
    });

    // ─── Mark upload as completed ───
    uploadDoc.status = result.conditions.length > 0 ? 'completed' : 'failed';
    await uploadDoc.save();

    logger.info(
      `Diagnosis ${diagnosis._id} created — ${result.conditions.length} conditions, severity: ${result.overallSeverity}`
    );

    res.json({
      success: true,
      data: formatDiagnosisResponse(diagnosis, result),
    });
  } catch (err) {
    next(err);
  }
});

/**
 * Format a diagnosis document for client consumption.
 * Strips internal fields like rawAiResponse.
 */
function formatDiagnosisResponse(diagnosis, extra = {}) {
  return {
    diagnosisId: diagnosis._id,
    conditions: diagnosis.conditions,
    overallSeverity: diagnosis.overallSeverity,
    consultDoctorFlag: diagnosis.consultDoctorFlag,
    lowConfidence: diagnosis.lowConfidence,
    disclaimer: diagnosis.disclaimer,
    otcNote: diagnosis.otcNote,
    isSimulated: diagnosis.isSimulated || false,
    aiError: diagnosis.aiError || null,
    lowConfidenceMessage: extra.lowConfidenceMessage || undefined,
    createdAt: diagnosis.createdAt,
  };
}

export default router;
