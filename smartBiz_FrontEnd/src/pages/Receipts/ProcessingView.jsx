import { motion } from 'framer-motion';
import usePipelineStore, { PIPELINE_STATES } from '@/stores/pipelineStore';
import './ProcessingView.css';

export default function ProcessingView() {
  const status = usePipelineStore((s) => s.status);
  const ocrResult = usePipelineStore((s) => s.ocrResult);

  const isOCR = status === PIPELINE_STATES.OCR_RUNNING;

  return (
    <div className="processing-view fade-in">
      <div className="processing-card card-static">
        {/* Animated indicator */}
        <div className="processing-animation">
          <div className="processing-rings">
            <div className="ring ring-1" />
            <div className="ring ring-2" />
            <div className="ring ring-3" />
            <div className="processing-center-icon">
              {isOCR ? '🔍' : '🤖'}
            </div>
          </div>
        </div>

        {/* Status text */}
        <motion.div
          className="processing-info"
          key={status}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.3 }}
        >
          <h2 className="processing-title">
            {isOCR ? 'Running OCR Extraction' : 'AI Mapping to Database'}
          </h2>
          <p className="processing-desc">
            {isOCR
              ? 'Analyzing receipt image with EasyOCR + LayoutLMv3 for structured data extraction...'
              : 'Qwen 2.5 is mapping extracted data to ERP database schema...'}
          </p>
        </motion.div>

        {/* Progress bar */}
        <div className="processing-progress-track">
          <motion.div
            className="processing-progress-bar"
            initial={{ width: '0%' }}
            animate={{ width: isOCR ? '60%' : '100%' }}
            transition={{ duration: isOCR ? 3 : 2, ease: 'easeInOut' }}
          />
        </div>

        {/* Step indicator */}
        <div className="processing-steps">
          <div className={`proc-step ${isOCR ? 'active' : 'done'}`}>
            <span className="proc-step-dot" />
            <span>Image Preprocessing</span>
          </div>
          <div className={`proc-step ${isOCR ? 'active' : 'done'}`}>
            <span className="proc-step-dot" />
            <span>Text Recognition (OCR)</span>
          </div>
          <div className={`proc-step ${isOCR ? 'pending' : 'active'}`}>
            <span className="proc-step-dot" />
            <span>NER Label Prediction</span>
          </div>
          <div className={`proc-step ${isOCR ? 'pending' : 'active'}`}>
            <span className="proc-step-dot" />
            <span>Schema Mapping</span>
          </div>
        </div>

        {/* OCR Preview */}
        {!isOCR && ocrResult && (
          <motion.div
            className="processing-preview"
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            transition={{ duration: 0.3 }}
          >
            <h4>📄 OCR Extraction Complete</h4>
            <div className="preview-meta">
              <span>Store: <strong>{ocrResult.store_name}</strong></span>
              <span>Date: <strong>{ocrResult.date}</strong></span>
              <span>Items: <strong>{ocrResult.line_items?.length || 0}</strong></span>
              <span>Total: <strong>Rp {ocrResult.grand_total?.toLocaleString()}</strong></span>
            </div>
          </motion.div>
        )}
      </div>
    </div>
  );
}
