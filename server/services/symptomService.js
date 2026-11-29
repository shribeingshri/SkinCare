/**
 * Symptom processing service.
 *
 * Converts raw questionnaire responses into a structured symptom profile
 * that the AI service can reason about.
 */

/**
 * Build a plain-language symptom summary from questionnaire answers.
 * The summary is fed into the AI prompt alongside the image.
 */
export const buildSymptomProfile = (responses) => {
  if (!responses || !Array.isArray(responses) || responses.length === 0) {
    return {
      summary: 'No additional symptom information was provided by the user.',
      structuredData: {},
    };
  }

  const structuredData = {};
  const sentences = [];

  for (const r of responses) {
    const qId = r.questionId;
    const answer = Array.isArray(r.answer) ? r.answer.join(', ') : r.answer;

    structuredData[qId] = answer;

    // Build human-readable sentences
    switch (qId) {
      case 'duration':
        sentences.push(`The patient reports the condition has been present for: ${answer}.`);
        break;
      case 'symptoms':
        sentences.push(`Reported symptoms include: ${answer}.`);
        break;
      case 'treatments':
        sentences.push(`Previous treatments tried: ${answer}.`);
        break;
      case 'location':
        sentences.push(`Affected body area: ${answer}.`);
        break;
      case 'medical_history':
        sentences.push(`Relevant medical history: ${answer}.`);
        break;
      default:
        sentences.push(`${r.questionText}: ${answer}.`);
    }
  }

  return {
    summary: sentences.join(' '),
    structuredData,
  };
};

/**
 * Score how much additional context the symptoms provide.
 * Returns a value between 0 and 1.
 * Used by the AI service to weight symptom data in the combined analysis.
 */
export const computeSymptomWeight = (responses) => {
  if (!responses || responses.length === 0) return 0;
  // Each answered question adds weight up to 1.0
  const maxQuestions = 5;
  return Math.min(responses.length / maxQuestions, 1.0);
};
