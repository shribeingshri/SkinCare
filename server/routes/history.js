import { Router } from 'express';
import { requireAuth } from '../middleware/auth.js';
import Diagnosis from '../models/Diagnosis.js';
import Upload from '../models/Upload.js';

const router = Router();

/**
 * @route   GET /api/history
 * @desc    Return scan history for the authenticated user
 * @query   page (default 1), limit (default 20)
 */
router.get('/', requireAuth, async (req, res, next) => {
  try {
    const userId = req.user._id;
    const page = Math.max(parseInt(req.query.page) || 1, 1);
    const limit = Math.min(Math.max(parseInt(req.query.limit) || 20, 1), 50);
    const skip = (page - 1) * limit;

    const [diagnoses, total] = await Promise.all([
      Diagnosis.find({ userId })
        .sort({ createdAt: -1 })
        .skip(skip)
        .limit(limit)
        .lean(),
      Diagnosis.countDocuments({ userId }),
    ]);

    // Fetch associated uploads for thumbnail URLs
    const uploadIds = diagnoses.map((d) => d.uploadId);
    const uploads = await Upload.find({ _id: { $in: uploadIds } }).lean();
    const uploadMap = Object.fromEntries(uploads.map((u) => [u._id.toString(), u]));

    const items = diagnoses.map((d) => {
      const upload = uploadMap[d.uploadId?.toString()] || {};
      return {
        diagnosisId: d._id,
        imageUrl: upload.imageUrl || null,
        topCondition: d.conditions?.[0]?.name || 'Unknown',
        overallSeverity: d.overallSeverity,
        consultDoctorFlag: d.consultDoctorFlag,
        lowConfidence: d.lowConfidence,
        createdAt: d.createdAt,
      };
    });

    res.json({
      success: true,
      data: {
        items,
        pagination: {
          page,
          limit,
          total,
          totalPages: Math.ceil(total / limit),
        },
      },
    });
  } catch (err) {
    next(err);
  }
});

/**
 * @route   GET /api/history/:id
 * @desc    Return a single diagnosis detail
 */
router.get('/:id', requireAuth, async (req, res, next) => {
  try {
    const diagnosis = await Diagnosis.findOne({
      _id: req.params.id,
      userId: req.user._id,
    }).lean();

    if (!diagnosis) {
      return res.status(404).json({
        success: false,
        error: 'Diagnosis not found.',
      });
    }

    const upload = await Upload.findById(diagnosis.uploadId).lean();

    res.json({
      success: true,
      data: {
        diagnosisId: diagnosis._id,
        imageUrl: upload?.imageUrl || null,
        conditions: diagnosis.conditions,
        overallSeverity: diagnosis.overallSeverity,
        consultDoctorFlag: diagnosis.consultDoctorFlag,
        lowConfidence: diagnosis.lowConfidence,
        disclaimer: diagnosis.disclaimer,
        otcNote: diagnosis.otcNote,
        createdAt: diagnosis.createdAt,
      },
    });
  } catch (err) {
    next(err);
  }
});

export default router;
