import cloudinary from '../config/cloudinary.js';
import streamifier from 'streamifier';
import logger from '../utils/logger.js';

/**
 * Upload an image buffer to Cloudinary.
 * Returns { url, publicId }.
 */
export const uploadToCloudinary = (fileBuffer, originalFilename) => {
  return new Promise((resolve, reject) => {
    const uploadStream = cloudinary.uploader.upload_stream(
      {
        folder: 'skinguard/uploads',
        resource_type: 'image',
        // Use a random public_id so filenames are not predictable
        use_filename: false,
        unique_filename: true,
        // Moderate image quality to save storage
        transformation: [
          { quality: 'auto:good', fetch_format: 'auto' },
          { width: 1024, crop: 'limit' }, // cap at 1024px wide
        ],
      },
      (error, result) => {
        if (error) {
          logger.error(`Cloudinary upload failed: ${error.message}`);
          return reject(new Error('Image upload failed. Please try again.'));
        }
        logger.info(`Image uploaded to Cloudinary: ${result.public_id}`);
        resolve({
          url: result.secure_url,
          publicId: result.public_id,
        });
      }
    );

    streamifier.createReadStream(fileBuffer).pipe(uploadStream);
  });
};

/**
 * Delete an image from Cloudinary by public_id.
 */
export const deleteFromCloudinary = async (publicId) => {
  try {
    await cloudinary.uploader.destroy(publicId);
    logger.info(`Cloudinary image deleted: ${publicId}`);
  } catch (err) {
    logger.error(`Cloudinary deletion failed for ${publicId}: ${err.message}`);
  }
};
