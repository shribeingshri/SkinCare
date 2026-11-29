/**
 * consultService.js — Local Patient-Facing Clinical Explanation & Narrative Builder
 * ===================================================================================
 * Generates clear, empathetic explanations for why each adaptive question is asked
 * and summarizes how symptom responses refined the visual ML differential.
 * Runs 100% locally with zero mandatory external LLM API dependency.
 */

export const generateQuestionExplanation = async (_questionId, questionData, _currentProbs, topDiseases = []) => {
  const competing = topDiseases.slice(0, 2).filter(Boolean);
  const template = questionData?.reason_template
    || 'This symptom question helps refine the differential assessment.';

  if (competing.length >= 2) {
    return `Helps distinguish between ${competing[0]} and ${competing[1]}: ${template}`;
  }
  return template;
};

export const generateFinalNarrative = async (conditions = [], rounds = [], _auditTrail = [], uncertainty = null) => {
  const topCondition = conditions[0]?.name ?? 'the leading condition';
  const topConf = conditions[0]?.confidence;
  const answeredRounds = rounds.filter((r) => r.answer && !r.is_skipped);

  if (answeredRounds.length === 0) {
    const confStr = topConf !== undefined ? ` (${topConf}% calibrated score)` : '';
    return (
      `Based on local visual analysis alone, ${topCondition}${confStr} ranked highest among the supported conditions. ` +
      `Answering follow-up symptom questions can help refine this differential further. ` +
      `Always review skin concerns with a qualified dermatologist.`
    );
  }

  const informativeAnswers = answeredRounds
    .filter((r) => !r.is_uncertain)
    .slice(0, 3)
    .map((r) => `"${r.answer}"`);

  const answerSnippet = informativeAnswers.length > 0
    ? `informed by responses such as ${informativeAnswers.join(', ')}`
    : 'after reviewing your symptom responses';

  const secondCondition = conditions[1]?.name
    ? ` ahead of ${conditions[1].name} (${conditions[1].confidence}%)`
    : '';

  const uncertaintyNote = uncertainty && (uncertainty.tier === 'Low' || uncertainty.tier === 'Very Low')
    ? ' Because overall visual/symptom certainty remains low, an in-person clinical exam is especially important.'
    : ' This informational assessment should be confirmed by a licensed dermatologist.';

  return (
    `Combining the local deep learning image classifier with your ${answeredRounds.length}-question adaptive consultation ` +
    `(${answerSnippet}) placed ${topCondition} (${topConf ?? '?'}%) at the top of the differential${secondCondition}.${uncertaintyNote}`
  );
};

export const buildSymptomSummaryFromRounds = (rounds) => {
  if (!rounds || rounds.length === 0) return null;
  return rounds
    .filter((r) => r.answer && !r.is_skipped)
    .map((r) => `${r.question}: ${r.answer}`)
    .join('. ');
};
