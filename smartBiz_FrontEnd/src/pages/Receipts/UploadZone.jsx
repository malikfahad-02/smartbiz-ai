import { useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { HiOutlineCloudArrowUp, HiOutlinePhoto, HiOutlineXMark } from 'react-icons/hi2';
import { Zap } from 'lucide-react';
import usePipelineStore from '@/stores/pipelineStore';
import Button from '@/components/UI/Button';
import './UploadZone.css';

export default function UploadZone() {
  const { image, imagePreview, command, error, setImage, setCommand, startPipeline } = usePipelineStore();

  const onDrop = useCallback((acceptedFiles) => {
    if (acceptedFiles.length > 0) {
      setImage(acceptedFiles[0]);
    }
  }, [setImage]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/jpeg': ['.jpg', '.jpeg'],
      'image/png': ['.png'],
      'image/bmp': ['.bmp'],
      'image/webp': ['.webp'],
    },
    maxFiles: 1,
    multiple: false,
  });

  const removeImage = (e) => {
    e.stopPropagation();
    setImage(null);
  };

  return (
    <div className="upload-zone-container fade-in">
      <div className="upload-area-wrapper">
        {/* Dropzone */}
        <div
          {...getRootProps()}
          className={`upload-dropzone ${isDragActive ? 'dragging' : ''} ${imagePreview ? 'has-image' : ''}`}
        >
          <input {...getInputProps()} />

          {imagePreview ? (
            <div className="upload-preview">
              <img src={imagePreview} alt="Receipt preview" className="upload-preview-img" />
              <button className="upload-remove-btn" onClick={removeImage}>
                <HiOutlineXMark />
              </button>
              <div className="upload-preview-overlay">
                <HiOutlinePhoto />
                <span>Click or drag to replace</span>
              </div>
            </div>
          ) : (
            <div className="upload-placeholder">
              <div className="upload-icon-wrap">
                <HiOutlineCloudArrowUp />
              </div>
              <h3>Upload Receipt Image</h3>
              <p>Drag & drop your receipt here, or click to browse</p>
              <span className="upload-formats">JPG, PNG, BMP, WEBP accepted</span>
            </div>
          )}
        </div>

        {/* Command Input */}
        <div className="upload-command-section">
          <label className="input-label" htmlFor="receipt-command">
            Optional: Describe what this receipt is for
          </label>
          <input
            id="receipt-command"
            type="text"
            className="input"
            placeholder='e.g., "Monthly coffee supply purchase"'
            value={command}
            onChange={(e) => setCommand(e.target.value)}
          />
        </div>

        {/* Error */}
        {error && (
          <div className="upload-error">
            <span>⚠️ {error}</span>
          </div>
        )}

        {/* Submit */}
        <Button
          variant="primary"
          size="lg"
          fullWidth
          onClick={startPipeline}
          disabled={!image}
        >
          <Zap className="w-4 h-4" style={{ display: 'inline', marginRight: '6px', verticalAlign: 'middle' }} /> Process Receipt
        </Button>
      </div>
    </div>
  );
}
