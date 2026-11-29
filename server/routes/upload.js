import { Router } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import upload from '../middleware/validation.js';
import { heavyLimiter } from '../middleware/rateLimiter.js';
import { uploadToCloudinary } from '../services/imageService.js';
import Upload from '../models/Upload.js';
import GuestUsage from '../models/GuestUsage.js';
import { GUEST_MAX_UPLOADS } from '../utils/constants.js';
import logger from '../utils/logger.js';
import { v4 as uuidv4 } from 'uuid';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const UPLOADS_DIR = path.join(__dirname, '../public/uploads');

const router = Router();

/**
 * @route   GET /api/upload/file/:filename
 * @desc    Serve an uploaded skin image safely from local storage
 */
router.get('/file/:filename', (req, res) => {
  const safeName = path.basename(req.params.filename || '');
  if (!safeName || !/^[a-zA-Z0-9_-]+\.(jpg|jpeg|png|webp)$/i.test(safeName)) {
    return res.status(400).json({ success: false, error: 'Invalid filename.' });
  }
  const fullPath = path.join(UPLOADS_DIR, safeName);
  if (!fs.existsSync(fullPath)) {
    return res.status(404).json({ success: false, error: 'Image not found.' });
  }
  return res.sendFile(fullPath);
});

/**
 * @route   POST /api/upload
 * @desc    Upload a skin image (authenticated users or guests)
 */
router.post(
  '/',
  heavyLimiter,
  upload.single('image'),
  async (req, res, next) => {
    try {
      if (!req.file) {
        return res.status(400).json({
          success: false,
          error: 'No image file provided. Please upload a JPG, PNG, or WebP image.',
        });
      }

      const userId = req.user?._id || null;
      let guestSessionId = null;

      if (!userId) {
        guestSessionId = req.headers['x-guest-session'] || uuidv4();
        const clientIp = req.ip;

        let guestRecord = await GuestUsage.findOne({ sessionId: guestSessionId });
        if (!guestRecord) {
          guestRecord = await GuestUsage.create({
            sessionId: guestSessionId,
            ipAddress: clientIp,
            uploadCount: 0,
          });
        }

        if (guestRecord.uploadCount >= GUEST_MAX_UPLOADS) {
          return res.status(403).json({
            success: false,
            error: `Guest upload limit reached (${GUEST_MAX_UPLOADS}). Please sign in to continue.`,
            guestSessionId,
          });
        }

        guestRecord.uploadCount += 1;
        guestRecord.lastUploadAt = new Date();
        await guestRecord.save();
      }

      if (!fs.existsSync(UPLOADS_DIR)) {
        fs.mkdirSync(UPLOADS_DIR, { recursive: true });
      }

      const ext = (path.extname(req.file.originalname) || '.jpg').toLowerCase();
      const safeExt = ['.jpg', '.jpeg', '.png', '.webp'].includes(ext) ? ext : '.jpg';
      const localFilename = `${uuidv4()}${safeExt}`;
      const localFilePath = path.join(UPLOADS_DIR, localFilename);
      fs.writeFileSync(localFilePath, req.file.buffer);

      let url = `/api/upload/file/${localFilename}`;
      let publicId = `local_${localFilename}`;

      if (process.env.CLOUDINARY_CLOUD_NAME && process.env.CLOUDINARY_API_KEY && process.env.CLOUDINARY_API_SECRET) {
        try {
          const cloudRes = await uploadToCloudinary(req.file.buffer, req.file.originalname);
          url = cloudRes.url;
          publicId = cloudRes.publicId;
        } catch (cloudErr) {
          logger.warn(`Cloudinary upload warning (using local URL): ${cloudErr.message}`);
        }
      }

      const uploadDoc = await Upload.create({
        userId,
        guestSessionId,
        imageUrl: url,
        localFilePath,
        cloudinaryPublicId: publicId,
        originalFilename: req.file.originalname,
        mimeType: req.file.mimetype,
        fileSizeBytes: req.file.size,
        status: 'pending',
      });

      logger.info(`Upload ${uploadDoc._id} created (user: ${userId || 'guest'}, file: ${localFilePath})`);

      res.status(201).json({
        success: true,
        data: {
          uploadId: uploadDoc._id,
          imageUrl: url,
          guestSessionId,
          status: uploadDoc.status,
        },
      });
    } catch (err) {
      next(err);
    }
  }
);

export default router;
