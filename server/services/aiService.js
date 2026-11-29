/**
 * aiService.js — Local PyTorch ML Inference Bridge
 * =================================================
 * Executes `server/ml/predict.py` via child_process.execFile and maps
 * verified local ML predictions to clinical knowledge from diseaseKnowledge.json.
 * Never fabricates fake fallback diagnoses when ML inference fails.
 */

import { execFile } from 'child_process';
import { createRequire } from 'module';
import path from 'path';
import { fileURLToPath } from 'url';
import logger from '../utils/logger.js';
import { MEDICAL_DISCLAIMER, LOW_CONFIDENCE_MESSAGE, OTC_ONLY_NOTE } from '../utils/constants.js';
import { initializeProbabilities, buildFinalDiagnosis, assessSafetyFlags } from './evidenceFusion.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const require = createRequire(import.meta.url);
const DISEASE_KB = require('../data/diseaseKnowledge.json');

export class ImageQualityError extends Error {
  constructor(issue, message) {
    super(message);
    this.name = 'ImageQualityError';
    this.issue = issue;
    this.userMessage = message;
  }
}

export const runInference = (imagePathOrUrl) => {
  return new Promise((resolve, reject) => {
    const scriptPath = path.join(__dirname, '../ml/predict.py');
    const pythonExecutable = process.env.PYTHON_BIN || 'python3';
    const timeoutMs = parseInt(process.env.ML_TIMEOUT_MS || '60000', 10);

    logger.info(`Invoking local PyTorch inference (${pythonExecutable}) for: ${imagePathOrUrl}`);
    execFile(
      pythonExecutable,
      [scriptPath, '--image', imagePathOrUrl],
      { maxBuffer: 15 * 1024 * 1024, timeout: timeoutMs },
      (error, stdout, stderr) => {
        if (stderr && stderr.trim()) {
          logger.debug(`[predict.py STDERR]\n${stderr.trim()}`);
        }
        if (error) {
          logger.error(`[Inference Process Error] ${error.message}\nSTDERR: ${stderr?.trim() || ''}`);
          const detail = stderr?.trim() || stdout?.trim() || error.message;
          return reject(new Error(`Local ML inference failed: ${detail}`));
        }

        let result;
        try {
          const jsonStartIndex = stdout.indexOf('{');
          const jsonEndIndex = stdout.lastIndexOf('}');
          if (jsonStartIndex === -1 || jsonEndIndex === -1) {
            throw new Error('No valid JSON structure found in stdout');
          }
          result = JSON.parse(stdout.substring(jsonStartIndex, jsonEndIndex + 1));
        } catch (parseErr) {
          logger.error(`Failed to parse prediction output: ${parseErr.message}`);
          return reject(new Error('Invalid JSON output from ML inference script.'));
        }

        if (!result.success && result.quality_rejection) {
          logger.info(`Image rejected (${result.image_quality}): ${result.quality_message}`);
          return reject(new ImageQualityError(result.image_quality, result.quality_message));
        }

        if (!result.success) {
          return reject(new Error(result.error || 'Unknown ML classification error'));
        }

        if (Array.isArray(result.predictions)) {
          result.predictions = result.predictions.map((p, idx) => {
            const prob = typeof p.probability === 'number'
              ? p.probability
              : (typeof p.confidence === 'number' ? p.confidence : 0);
            const kb = DISEASE_KB[p.class];
            return {
              ...p,
              probability: prob,
              confidence: prob,
              disease: kb?.display_name || p.disease || p.class?.replace(/_/g, ' '),
              rank: p.rank ?? idx + 1,
            };
          });
        }

        resolve(result);
      }
    );
  });
};

export const runAnalysisPipeline = async (imageUrl) => {
  const inferenceResult = await runInference(imageUrl);
  const { predictions, confidence_tier: confidenceTier, image_quality_score: qualityScore, uncertainty } = inferenceResult;

  const { probs } = initializeProbabilities(predictions);
  const safety = assessSafetyFlags([]);
  const diag = buildFinalDiagnosis(probs, predictions, safety.redFlagsTriggered, qualityScore ?? 1.0);

  const isLowConf = confidenceTier === 'low' || Boolean(uncertainty?.is_uncertain);

  return {
    conditions: diag.conditions,
    overallSeverity: diag.overallSeverity,
    consultDoctorFlag: diag.consultDoctorFlag || isLowConf,
    lowConfidence: isLowConf,
    confidenceTier,
    uncertainty,
    disclaimer: MEDICAL_DISCLAIMER,
    lowConfidenceMessage: isLowConf ? LOW_CONFIDENCE_MESSAGE : undefined,
    otcNote: OTC_ONLY_NOTE,
    rawAiResponse: JSON.stringify(predictions),
    isSimulated: false,
    aiError: null,
  };
};
